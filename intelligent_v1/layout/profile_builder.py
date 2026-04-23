"""
profile_builder.py — Map fields to schema + build profiles from approved reviews.

map_to_schema()             — First-pass algorithmic mapping (key + value-type)
build_profile_from_review() — Builds a profile with 3 lookup strategies per field:
  1. Transform + anchor: find label, extract value, apply transform
  2. Anchor only: find label, extract raw value
  3. Bounding box: grab token at stored coordinates
"""

import re
from collections import defaultdict
from datetime import datetime
from typing import Optional

from ..general_pipeline.models import (
    LayoutProfile, AnchorMapping, AnchorContext, FallbackChain, Transform,
    FieldMapping, MappingOrigin,
)
from ..schema.schema import CanonicalSchema
from ..logger.trace import trace


# ═══════════════════════════════════════════════════════════════════════════════
#  First-pass schema mapping (for Screen 1 display, before human correction)
# ═══════════════════════════════════════════════════════════════════════════════

@trace
def _guess_transform(raw_value, canonical_type):
    if canonical_type == "date":
        if re.match(r'^\d{1,2}/\d{1,2}/\d{4}$', str(raw_value)):
            return "date_parse", {"input_format": "%m/%d/%Y", "output_format": "%Y-%m-%d"}
    if canonical_type == "currency":
        if '$' in str(raw_value) or ',' in str(raw_value):
            return "regex_capture", {"pattern": r"[\d,]+\.?\d*", "group": 0}
    return None, {}

@trace
def _key_score(source_key, canonical_key):
    """Score how well a source column label matches a canonical key using
    only generic string operations — no domain dictionary. Punctuation is
    normalised so 'P.O.' and 'Bill-To' tokenise cleanly; any further
    semantic resolution (abbreviations, synonyms) is handled by the LLM
    matcher in _llm_match_unmatched.

    Overlap is weighted by CHARACTER length of the shared tokens so that
    'Description' → item_description wins over 'Item' → item_description
    (overlap 'description' is 11 chars, 'item' is 4). Without this
    weighting, single-token source labels tie on token-count overlap and
    the wrong one can beat the correct one based on dict iteration order.

    No substring fallback — it caused 'total' to falsely match 'subtotal'
    and 'grand total'. If a raw label doesn't share a whole token with
    the canonical key it falls through to the LLM pass.
    """
    import re as _re
    sk_flat = _re.sub(r"[^a-z0-9]+", "", source_key.lower())
    ck_flat = _re.sub(r"[^a-z0-9]+", "", canonical_key.lower())
    if sk_flat and sk_flat == ck_flat:
        return 1.0
    sk_parts = {t for t in _re.split(r"[^a-z0-9]+", source_key.lower()) if t}
    ck_parts = {t for t in _re.split(r"[^a-z0-9]+", canonical_key.lower()) if t}
    if not sk_parts or not ck_parts:
        return 0.0
    overlap = sk_parts & ck_parts
    if not overlap:
        return 0.0
    ck_total_chars = sum(len(t) for t in ck_parts)
    overlap_chars = sum(len(t) for t in overlap)
    if ck_total_chars == 0:
        return 0.0
    return 0.6 * overlap_chars / ck_total_chars

@trace
def _value_type_score(raw_value, canonical_type):
    v = str(raw_value).strip()
    if canonical_type == "currency" and re.match(r'^[\$\s]*[\d,]+\.?\d*$', v): return 0.3
    if canonical_type == "date" and re.match(r'^\d{1,4}[/\-\.]\d{1,2}[/\-\.]\d{1,4}$', v): return 0.3
    if canonical_type == "integer" and v.isdigit(): return 0.3
    return 0.0

@trace
def _llm_match_unmatched(unmatched_keys, available_fields, extracted_fields):
    """Small LLM call to match unmatched canonical fields to extracted fields.
    Token-minimal: sends only field keys + abbreviated values."""
    try:
        from ..general_pipeline.llm_phases import make_client, llm_call, parse_json, Tokens
        client, model = make_client()
        if not client:
            return {}
    except Exception:
        return {}

    tk = Tokens()
    ext_lines = []
    for k in available_fields:
        v = str(extracted_fields.get(k, ""))[:40]
        ext_lines.append(f'"{k}": "{v}"')
    ext_block = "\n".join(ext_lines[:30])
    canon_block = ", ".join(f'"{k}"' for k in unmatched_keys)

    prompt = (
        "You are mapping raw column labels to canonical field keys.\n"
        "\n"
        "How to decide each mapping:\n"
        "1. Compare the column label to the canonical key by meaning. Column "
        "labels are often abbreviations, synonyms, or informal phrasings of "
        "the canonical concept. Expand any abbreviation you recognise "
        "before comparing.\n"
        "2. Inspect the VALUE in the extracted field. Its shape (numeric, "
        "date, alphanumeric identifier, plain text) must be consistent "
        "with what the canonical key would hold. A canonical key naming a "
        "monetary amount cannot map to a column whose value is a date; an "
        "identifier canonical key cannot map to a column of dollar amounts.\n"
        "3. A canonical key maps to at most one extracted column. Pick the "
        "best one.\n"
        "4. If no column is a reasonable match, OMIT that canonical key "
        "from the result. Never guess.\n"
        "\n"
        f"EXTRACTED COLUMNS (label : value):\n{ext_block}\n\n"
        f"CANONICAL KEYS TO FIND: [{canon_block}]\n\n"
        'Return ONLY a JSON object: {"canonical_key": "extracted_label", ...}'
    )
    try:
        raw = llm_call(client, model, prompt, tk, max_tok=200)
        result = parse_json(raw)
        if isinstance(result, dict):
            return {ck: sk for ck, sk in result.items()
                    if sk in extracted_fields}
    except Exception:
        pass
    return {}


@trace
def map_to_schema(schema, extracted_fields, fields_schema, skip_llm_matching=False):
    """Map extracted fields → canonical schema fields.

    Passes:
      Pass 1: Algo key+type scoring with validation filtering
      Pass 2: LLM matching for unmatched fields (skipped if skip_llm_matching=True)
      Pass 3: Fill remaining as None
    """
    from ..validation.rule_generator import filter_candidates

    used = set()
    result = {}
    unmatched = []

    # ── Pass 1: Algo matching with validation filter ──────────────────────
    for cf in schema.fields:
        candidates = []
        for src_key in extracted_fields:
            if src_key in used:
                continue
            ks = _key_score(src_key, cf.field_key)
            raw = str(extracted_fields[src_key])
            vs = _value_type_score(raw, cf.type)
            total = min(1.0, ks + vs)
            if total > 0.1:
                candidates.append((src_key, total, raw))

        # Filter by type validation — reject candidates that fail type checks
        candidates = filter_candidates(candidates, cf.type, cf.validation_rules)
        candidates.sort(key=lambda x: -x[1])

        if candidates and candidates[0][1] >= 0.3:
            src_key, _, raw = candidates[0]
            used.add(src_key)
            result[cf.field_key] = _build_result_entry(cf, src_key, raw, fields_schema)
        else:
            unmatched.append(cf)

    # ── Pass 2: LLM matching for unmatched fields ────────────────────────
    if unmatched and not skip_llm_matching:
        available = [k for k in extracted_fields if k not in used]
        llm_map = _llm_match_unmatched(
            [cf.field_key for cf in unmatched], available, extracted_fields)

        for cf in unmatched:
            src_key = llm_map.get(cf.field_key)
            if src_key and src_key not in used:
                raw = str(extracted_fields[src_key])
                from ..validation.rule_generator import value_passes_type
                if value_passes_type(raw, cf.type):
                    used.add(src_key)
                    result[cf.field_key] = _build_result_entry(cf, src_key, raw, fields_schema)
                    continue
            result[cf.field_key] = {
                "value": None, "raw_value": None, "raw_source": None,
                "confidence": 0.0, "bounding_box": None,
                "transform_type": None, "transform_config": {},
                "required": cf.required_for_delivery, "canonical_type": cf.type,
            }

    # ── Fill unmatched as None when LLM skipped ──────────────────────────
    if unmatched and skip_llm_matching:
        for cf in unmatched:
            result[cf.field_key] = {
                "value": None, "raw_value": None, "raw_source": None,
                "confidence": 0.0, "bounding_box": None,
                "transform_type": None, "transform_config": {},
                "required": cf.required_for_delivery, "canonical_type": cf.type,
            }

    # ── Post-process: recompute confidence with multi-signal scorer ─────
    from .confidence_scorer import compute_confidence
    matched_count = sum(1 for v in result.values() if v.get("value"))
    total_fields = len(schema.fields)

    for ck, info in result.items():
        if not info.get("value"):
            continue
        cf = next((f for f in schema.fields if f.field_key == ck), None)
        if not cf:
            continue
        scored = compute_confidence(
            value=info["value"],
            canonical_key=ck,
            canonical_type=cf.type,
            base_confidence=info.get("confidence", 0.5),
            source_key=info.get("raw_source", ""),
            validation_rules=cf.validation_rules,
            party_id=None,  # unknown party during first-pass mapping
            all_mapped=result,
            total_schema_fields=total_fields,
            matched_count=matched_count,
        )
        info["confidence"] = scored["score"]
        info["confidence_signals"] = scored["signals"]

    return result


@trace
def _build_result_entry(cf, src_key, raw, fields_schema):
    """Build a result dict entry for a matched field (pre-scoring)."""
    info = fields_schema.get(src_key, {})
    tfm_type, tfm_config = _guess_transform(raw, cf.type)
    clean = raw
    if tfm_type == "regex_capture":
        m = re.search(tfm_config.get("pattern", ""), raw)
        if m: clean = m.group(tfm_config.get("group", 0))
    elif tfm_type == "date_parse":
        try:
            from datetime import datetime as _dt
            clean = _dt.strptime(raw, tfm_config.get("input_format", "")).strftime(
                tfm_config.get("output_format", "%Y-%m-%d"))
        except Exception: pass
    return {
        "value": clean.strip(), "raw_value": raw, "raw_source": src_key,
        "confidence": info.get("confidence", 0.5),
        "bounding_box": info.get("bounding_box"),
        "transform_type": tfm_type, "transform_config": tfm_config or {},
        "required": cf.required_for_delivery, "canonical_type": cf.type,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Anchor context inference — find WHERE a value lives using text
# ═══════════════════════════════════════════════════════════════════════════════

@trace
def _build_page_rows(page_dict):
    rows = defaultdict(list)
    for w, b in zip(page_dict.get("words", []), page_dict.get("boxes", [])):
        rows[(b[1] // 10) * 10].append((b[0], w, b))
    return sorted([(y, sorted(toks, key=lambda t: t[0])) for y, toks in rows.items()])


@trace
def _infer_anchor_context(value, tokens_data):
    """Find a value in the document and return (bbox, AnchorContext).
    The context describes the label text, position, row, region, and
    which token index after the label holds the value."""
    if not value or not tokens_data:
        return None, None
    target = value.strip()
    target_clean = target.replace(",", "").replace("$", "").strip()

    for pi, pg in enumerate(tokens_data.get("pages", [])):
        page_rows = _build_page_rows(pg)
        page_h = pg.get("image_h", 1000)

        for ri, (y, toks) in enumerate(page_rows):
            # Single-token match
            match_idx = None
            for ti, (x, w, b) in enumerate(toks):
                w_clean = w.replace(",", "").replace("$", "").strip()
                if w == target or w_clean == target_clean or target_clean in w_clean:
                    match_idx = ti
                    break

            # Multi-token match: check if consecutive tokens form the value
            if match_idx is None:
                row_words = [w for _, w, _ in toks]
                row_joined = " ".join(row_words)
                if target in row_joined or target_clean in row_joined.replace(",", "").replace("$", ""):
                    # Find which token starts the match
                    for ti in range(len(row_words)):
                        partial = " ".join(row_words[ti:ti + len(target.split())])
                        if target in partial or target_clean in partial.replace(",", ""):
                            match_idx = ti
                            break

            if match_idx is None:
                continue

            _, _, bbox = toks[match_idx]
            region = "header" if y < page_h * 0.25 else ("footer" if y > page_h * 0.75 else "body")
            nearby = [toks[j][1] for j in range(max(0, match_idx - 2), min(len(toks), match_idx + 3))
                      if j != match_idx]

            # Label: tokens to the LEFT of the value on the same row
            label_text = None
            label_position = None
            value_index = 0  # how many tokens after the label end is the value

            left_tokens = [w for _, w, _ in toks[:match_idx]]
            if left_tokens:
                label_text = " ".join(left_tokens).strip()
                label_position = "left"
                value_index = 0  # value is immediately after the label tokens

            # If no left label, check row above
            if not label_text and ri > 0:
                _, above_toks = page_rows[ri - 1]
                label_text = " ".join(w for _, w, _ in above_toks).strip()[:80]
                label_position = "above"
                value_index = match_idx  # index within the current row

            if not label_text:
                label_text = " ".join(w for _, w, _ in toks).strip()[:80]
                label_position = "same_row"
                value_index = match_idx

            ctx = AnchorContext(
                label_text=label_text,
                label_position=label_position,
                row_text=" ".join(w for _, w, _ in toks)[:120],
                page_number=pi + 1,
                region=region,
                nearby_tokens=nearby[:5],
                value_index=value_index,
            )
            return bbox, ctx
    return None, None


@trace
def _infer_transform(raw_value, approved_value):
    """Infer what transform converts raw_value → approved_value."""
    if not raw_value or not approved_value:
        return None, {}
    raw = str(raw_value).strip()
    approved = str(approved_value).strip()

    # Strip currency symbols and commas
    raw_stripped = raw.replace("$", "").replace(",", "").strip()
    if raw_stripped == approved:
        return "strip_currency", {}

    # Date format conversion
    if re.match(r'^\d{1,2}/\d{1,2}/\d{4}$', raw):
        try:
            from datetime import datetime as _dt
            parsed = _dt.strptime(raw, "%m/%d/%Y")
            if parsed.strftime("%Y-%m-%d") == approved:
                return "date_parse", {"input_format": "%m/%d/%Y", "output_format": "%Y-%m-%d"}
        except Exception:
            pass

    # Regex extraction (digits from mixed text)
    digits_in_raw = re.findall(r'[\d,]+\.?\d*', raw)
    for d in digits_in_raw:
        if d.replace(",", "") == approved.replace(",", ""):
            return "regex_capture", {"pattern": r"[\d,]+\.?\d*", "group": 0}

    # Value is already clean
    if raw == approved:
        return None, {}

    return None, {}


# ═══════════════════════════════════════════════════════════════════════════════
#  Build profile from approved review — stores 3 strategies per field
# ═══════════════════════════════════════════════════════════════════════════════

@trace
def build_profile_from_review(session, tokens_data=None):
    """Build a LayoutProfile from an approved review session.

    For each accepted/edited field, stores three lookup strategies:
      1. Transform + anchor: find label_text, extract adjacent token, apply transform
      2. Anchor only: find label_text, extract adjacent token raw
      3. Bounding box: grab token at stored [x0, y0, x1, y1]
    """
    doc = session.get("document", {})
    party = session.get("party", {})
    party_id = party.get("party_id") or doc.get("filename", "unknown").split(".")[0]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = party_id.replace(" ", "_").lower()
    dit = doc.get("doc_info_type", "")
    ft = doc.get("file_type", "pdf")
    profile_id = f"{slug}_{dit.lower()}_{ts}"

    anchor_mappings = []
    flat_mappings: list[FieldMapping] = []
    min_confidences = {}
    transforms = []

    for field in session.get("fields", []):
        if field.get("status") not in ("accepted", "edited"):
            continue

        ck = field["field_key"]
        raw_source = field.get("raw_source") or ck
        conf = field.get("confidence", 0.5)

        # The approved value is what the human said is correct
        if field.get("status") == "edited":
            approved_value = field.get("edited_value", "")
        else:
            approved_value = field.get("raw_value", "")

        # Infer anchor context + bbox from the APPROVED value in the source doc
        bbox = None
        anchor_ctx = None
        if tokens_data and approved_value:
            bbox, anchor_ctx = _infer_anchor_context(approved_value, tokens_data)
            # If approved value not found, try the raw value — but ONLY if
            # the raw value is related to the approved value (not a mis-mapped field).
            # If neither is found, leave anchor_ctx=None so the applier falls back
            # to using the static approved_value directly.
            if not anchor_ctx and field.get("raw_value"):
                raw = field["raw_value"]
                # Only use raw fallback if raw value is similar to approved
                # (e.g. "$30,707.60" → "30707.60" after strip) not a totally different value
                raw_clean = raw.replace("$", "").replace(",", "").strip()
                app_clean = approved_value.replace("$", "").replace(",", "").strip()
                if raw_clean == app_clean or app_clean in raw_clean or raw_clean in app_clean:
                    bbox_raw, ctx_raw = _infer_anchor_context(raw, tokens_data)
                    if ctx_raw:
                        bbox = bbox_raw
                        anchor_ctx = ctx_raw

        # Infer transform from raw → approved difference
        tfm_type, tfm_config = _infer_transform(field.get("raw_value"), approved_value)

        anchor_mappings.append(AnchorMapping(
            source_key=raw_source,
            canonical_key=ck,
            approved_value=approved_value,
            confidence=conf,
            anchor_context=anchor_ctx,
            transform_type=tfm_type,
            transform_config=tfm_config,
            bounding_box=bbox,
        ))
        min_confidences[ck] = round(conf * 0.8, 2)

        # Also keep a flat FieldMapping list so downstream summary endpoints
        # (GET /api/profiles) can count mappings / ai vs human origin.
        # origin=HUMAN when the reviewer edited the value, AI otherwise.
        origin = (MappingOrigin.HUMAN
                  if field.get("status") == "edited"
                  else MappingOrigin.AI)
        flat_mappings.append(FieldMapping(
            source_key=raw_source,
            canonical_key=ck,
            transform=tfm_type,
            confidence_threshold=round(conf, 2),
            origin=origin,
            ai_reasoning=field.get("ai_reasoning"),
        ))

        if tfm_type:
            transforms.append(Transform(
                type=tfm_type, source_key=raw_source, config=tfm_config,
            ))

    return LayoutProfile(
        party_id=party_id,
        profile_id=profile_id,
        doc_info_type=dit,
        file_type=ft,
        schema_id=session.get("schema_id") or "",
        anchor_mappings=anchor_mappings,
        mappings=flat_mappings,
        min_confidences=min_confidences,
        transforms=transforms,
    )
