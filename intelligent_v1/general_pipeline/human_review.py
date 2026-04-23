"""
human_review.py — Stage 8: Human-in-the-loop field review.

Review sessions show ONLY canonical schema fields (not all raw extractions).
When approved, bounding boxes and anchors for the corrected values are
inferred from the source document and saved in a LayoutProfile.
"""

import json, os, uuid
from datetime import datetime
from pathlib import Path
from ..logger.trace import trace

SESSIONS_DIR = Path(__file__).parent.parent / "review_sessions"

# ── AI reasoning — contextual, human-readable ────────────────────────────────


_TRANSFORM_LABELS = {
    "strip_currency": "stripped the currency symbol",
    "regex_capture":  "extracted via pattern match",
    "date_parse":     "reformatted as an ISO date",
    "lookup_table":   "translated via a lookup table",
    "arithmetic":     "computed from other fields",
    "slice":          "sliced to the relevant portion",
}

_POSITION_PHRASES = {
    "left":     "next to",
    "right":    "next to",
    "above":    "just below",
    "below":    "just above",
    "same_row": "on the same row as",
}


@trace
def _humanize_label(text: str) -> str:
    """Convert 'NET_INVOICE_AMOUNT' / 'invoice_date' → 'Net Invoice Amount'."""
    if not text:
        return ""
    cleaned = str(text).replace("_", " ").strip()
    return " ".join(w.capitalize() if w.islower() or w.isupper() else w
                    for w in cleaned.split())


@trace
def _location_phrase(info: dict) -> str:
    """Short phrase saying *where on the page* the value was found, or ''
    if we have no spatial context. Prefers a named anchor label; falls
    back to a broad band (top/body/bottom)."""
    anchor = info.get("_anchor_label")
    if anchor:
        pos = info.get("_anchor_position") or "left"
        prep = _POSITION_PHRASES.get(pos, "next to")
        return f'{prep} the "{_humanize_label(anchor)}" label'

    region = info.get("_region")
    if region:
        return f"in the {region.lower()} of the page"

    bbox = info.get("bounding_box")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        y_mid = (bbox[1] + bbox[3]) / 2
        if y_mid < 500:
            return "near the top of the page"
        if y_mid > 1800:
            return "near the bottom of the page"
    return ""


@trace
def _transform_phrase(info: dict) -> str:
    """Phrase describing what transform was applied, e.g.
    'reformatted as an ISO date (01/15/2026 → 2026-01-15)'. Empty string
    if no transform ran or the raw and final values are identical."""
    transform = info.get("transform_type") or ""
    if not transform:
        return ""
    raw_value = str(info.get("raw_value") or "").strip()
    value = str(info.get("value") or "").strip()
    label = _TRANSFORM_LABELS.get(transform, transform.replace("_", " "))
    if raw_value and raw_value != value:
        return f"{label} ({raw_value} → {value})"
    return label


@trace
def _build_reasoning(info: dict) -> str:
    """One-sentence, plain-English explanation of how a value was found.

    Structure is always:  <source>[, <location>][ — <transform>][. <warning>]

    Examples:
        'Read from the "Invoice Date" field, next to the "Invoice #" label — reformatted as an ISO date (01/15/2026 → 2026-01-15)'
        'Found next to the "Net Invoice Amount" label'
        'Filled in by the LLM after re-reading the document'
        'Value is empty — not present in the document'
    """
    value = str(info.get("value") or "").strip()
    if not value:
        return "Value is empty — not present in the document"

    source    = info.get("raw_source") or ""
    strategy  = info.get("_strategy") or ""
    src_tag   = info.get("_source_tag") or ""
    signals   = info.get("confidence_signals") or {}
    location  = _location_phrase(info)
    transform = _transform_phrase(info)

    # ── 1. Where the value came from (source clause) ───────────────────
    if src_tag == "llm_refine":
        source_clause = "Filled in by the LLM after re-reading the document"
    elif strategy == "bounding_box":
        source_clause = "Re-read from the same spot as the trained example"
    elif strategy == "static_approved":
        source_clause = "Re-using the previously approved value"
    elif strategy in ("transform_anchor", "anchor_only") and location:
        source_clause = f"Found {location}"
    elif source:
        source_clause = f'Read from the "{_humanize_label(source)}" field'
        if location:
            source_clause = f"{source_clause}, {location}"
    elif location:
        source_clause = f"Found {location}"
    else:
        source_clause = f'Read directly as "{value}" from the document'

    # ── 2. Transform clause (optional) ─────────────────────────────────
    sentence = source_clause
    if transform:
        sentence = f"{sentence} — {transform}"

    # ── 3. Validation warning (optional) ───────────────────────────────
    warnings: list[str] = []
    rules = signals.get("rules_passed", "")
    if rules and rules != "0/0":
        n, total = rules.split("/")
        if n != total:
            warnings.append(f"only {n} of {total} validation rules passed")
    if signals.get("cross_field") == "inconsistent":
        warnings.append("totals do not add up — please verify")

    if warnings:
        sentence = f"{sentence}. {'; '.join(warnings)}"

    return sentence


# ── Schema-mapped field synthesis ─────────────────────────────────────────────


@trace
def _resolve_schema(schema_id: str, doc_info_type: str):
    """Find the right CanonicalSchema. Tries explicit schema_id first,
    then falls back to any schema whose doc_info_type matches."""
    try:
        from ..schema.schema import schema_store
    except Exception:
        return None
    if schema_id:
        s = schema_store.get(schema_id)
        if s:
            return s
    if doc_info_type:
        for s in schema_store.list_all():
            if s.doc_info_type == doc_info_type:
                return s
    return None


@trace
def _entry_from_profile_mapping(am, raw_value, fields_schema, canonical_field):
    """Build a mapped-field entry from a stored profile AnchorMapping.
    Applies the saved transform to the raw value so the user sees the
    canonical-shaped value (e.g. '01/15/2026' → '2026-01-15')."""
    import re as _re
    info = fields_schema.get(am.source_key, {})
    raw = str(raw_value)
    clean = raw

    tt = am.transform_type
    cfg = am.transform_config or {}
    try:
        if tt == "strip_currency":
            clean = raw.replace("$", "").replace(",", "").strip()
        elif tt == "regex_capture":
            m = _re.search(cfg.get("pattern", ""), raw)
            if m:
                clean = m.group(cfg.get("group", 0))
        elif tt == "date_parse":
            from datetime import datetime as _dt
            parsed = _dt.strptime(raw, cfg.get("input_format", ""))
            clean = parsed.strftime(cfg.get("output_format", "%Y-%m-%d"))
    except Exception:
        clean = raw

    ctx = getattr(am, "anchor_context", None)
    return {
        "value": clean.strip() if isinstance(clean, str) else clean,
        "raw_value": raw,
        "raw_source": am.source_key,
        "confidence": info.get("confidence", am.confidence or 0.7),
        "bounding_box": info.get("bounding_box") or am.bounding_box,
        "transform_type": tt,
        "transform_config": cfg,
        "required": getattr(canonical_field, "required_for_delivery", False),
        "canonical_type": getattr(canonical_field, "type", "string"),
        "_anchor_label": getattr(ctx, "label_text", None) if ctx else None,
        "_anchor_position": getattr(ctx, "label_position", None) if ctx else None,
        "_region": getattr(ctx, "region", None) if ctx else None,
    }


@trace
def _build_mapped_fields(pipeline_result: dict, phase0: dict, schema_id: str) -> dict:
    """Reduce raw extraction → canonical schema fields.

    Resolution order:
      1. If a saved LayoutProfile exists for the party, use its
         anchor_mappings to translate source_key → canonical_key directly.
         This bypasses the brittle key-similarity matcher and is exactly
         the mapping that was approved in a prior review.
      2. For canonical fields not covered by the profile, fall back to
         map_to_schema (algo + LLM if available).
      3. Restrict the result to canonical keys defined by the schema.
    """
    schema = _resolve_schema(schema_id, phase0.get("doc_info_type", ""))
    if schema is None:
        return {}

    extraction = pipeline_result.get("extraction", {})
    raw_fields = extraction.get("fields", {}) if isinstance(extraction, dict) else {}
    if not isinstance(raw_fields, dict):
        raw_fields = {}
    fields_schema = pipeline_result.get("fields_schema", {})
    canonical_fields = {f.field_key: f for f in schema.fields}
    canonical_keys = set(canonical_fields)

    # Prefer caller-forced party (when the user clicks "Apply to new
    # document" on a profile, they explicitly pin which profile to use).
    # Fall back to the auto-detected party from phase 1.
    forced = pipeline_result.get("forced_party_id") or ""
    party = pipeline_result.get("phase1_party") or {}
    party_id = forced or (party.get("party_id") if isinstance(party, dict) else None)

    result: dict = {}

    # ── Step 1: profile-driven mapping (uses what we learned previously) ──
    if party_id:
        try:
            from ..general_pipeline.store import profile_store
            from ..general_pipeline.models import LayoutProfile
            prof = profile_store.get(party_id)
        except Exception:
            prof = None
        if prof and isinstance(prof, LayoutProfile):
            # Run the dedicated profile applier ONCE per document. It tries
            # anchor-label + transform → anchor-label only → bounding-box
            # per field. Critical for values whose raw source_key doesn't
            # survive into the new document's raw extraction (e.g. vendor
            # / customer names that the auto-classifier renames each run).
            tokens_data = pipeline_result.get("_tokens_data") or {}
            applier_results: dict = {}
            if tokens_data:
                try:
                    from ..layout.profile_applier import apply_profile
                    # Pass the resolved schema so the applier's confidence
                    # scorer can enforce per-field validation rules (e.g.
                    # format_numeric, range_positive) from the schema.
                    applier_results = apply_profile(
                        prof, tokens_data, schema=schema
                    )
                except Exception:
                    applier_results = {}

            for am in prof.anchor_mappings:
                if am.canonical_key not in canonical_keys:
                    continue
                if am.canonical_key in result:
                    continue
                cf = canonical_fields[am.canonical_key]

                # 1a) Preferred: if the pipeline emitted the same source_key
                #     in its raw extraction, use that value directly (it's
                #     already been classified and scored).
                raw_value = raw_fields.get(am.source_key)
                if raw_value is not None and str(raw_value).strip():
                    entry = _entry_from_profile_mapping(
                        am, raw_value, fields_schema, cf
                    )
                    entry["_strategy"] = "raw_field"
                    result[am.canonical_key] = entry
                    continue

                # 1b) Anchor / bbox lookup via the applier. We explicitly
                #     REJECT the "static_approved" strategy — that just
                #     reuses the training value and is exactly what caused
                #     every BUTABOMA invoice to show "Microchip Direct" as
                #     its vendor. If the strategies can't find the value
                #     in the actual document, leave the field empty.
                ar = applier_results.get(am.canonical_key) or {}
                ar_strategy = ar.get("strategy")
                ar_value = ar.get("value")
                if ar_value and ar_strategy in (
                    "transform_anchor", "anchor_only", "bounding_box"
                ):
                    entry = _entry_from_profile_mapping(
                        am, ar_value, fields_schema, cf
                    )
                    # Report the real source (canonical anchor strategy)
                    entry["raw_source"] = am.source_key
                    entry["confidence"] = float(
                        ar.get("confidence", am.confidence or 0.5)
                    )
                    entry["_strategy"] = ar_strategy
                    result[am.canonical_key] = entry
                    continue

                # 1c) Nothing matched. Do NOT leak approved_value here —
                #     Step 3 below will fill an empty slot so the canonical
                #     key is still present in the output.

    # ── Step 2: fill remaining canonical fields via algo matcher ──
    # Only run when some canonical fields are still unfilled AND the
    # pipeline's own LLM audit/repair phases didn't already run on this
    # document (they produce `mapped_fields` when invoked — we trust
    # their output over a second LLM pass). Setting skip_llm_matching
    # eliminates a redundant LLM round trip per extraction.
    if len(result) < len(canonical_keys):
        # For PDFs / images the holistic refine pass in llm_phases handles
        # canonical mapping via LLM, so skipping the mapper's own LLM call
        # is just a duplication-avoidance optimisation. For tabular docs
        # (CSV / Excel) the refine pass has no page text to operate on, so
        # the mapper's LLM call is the *only* path that can match a
        # source column like "Inv #" to the canonical "invoice_number".
        tokens_pages = pipeline_result.get("_tokens_data") or {}
        is_tabular = not bool(tokens_pages.get("pages") if isinstance(tokens_pages, dict) else False)
        try:
            from ..layout.profile_builder import map_to_schema
            algo_mapped = map_to_schema(
                schema, raw_fields, fields_schema,
                skip_llm_matching=not is_tabular,
            )
        except Exception:
            algo_mapped = {}
        for k, v in algo_mapped.items():
            if k in canonical_keys and k not in result and v.get("value"):
                result[k] = v

    # ── Step 3: ensure every canonical key is present (even if empty) ──
    for k, cf in canonical_fields.items():
        if k not in result:
            result[k] = {
                "value": "",
                "raw_value": "",
                "raw_source": None,
                "confidence": 0.0,
                "bounding_box": None,
                "transform_type": None,
                "transform_config": {},
                "required": getattr(cf, "required_for_delivery", False),
                "canonical_type": getattr(cf, "type", "string"),
            }

    # ── Step 4: uniform rescoring ────────────────────────────────────────
    # Every canonical field in the result is rescored with the same
    # penalty-from-1.0 model, regardless of which upstream path produced
    # the value (raw_fields lookup, profile anchor/bbox, algo matcher).
    # Guarantees the scoring rules in confidence_scorer apply across the
    # board — no legacy confidence numbers from the pipeline stages leak
    # through to the review UI.
    try:
        from ..layout.confidence_scorer import compute_confidence
        for ck, info in result.items():
            cf = canonical_fields.get(ck)
            val = info.get("value")
            if not val:
                info["confidence"] = 0.0
                continue
            scored = compute_confidence(
                value=str(val),
                canonical_key=ck,
                canonical_type=(cf.type if cf else info.get(
                    "canonical_type", "string")),
                validation_rules=(cf.validation_rules if cf else []),
                source_key=info.get("raw_source", ""),
                party_id=party_id,
                all_mapped=result,
            )
            info["confidence"] = scored["score"]
            info["confidence_signals"] = scored["signals"]
    except Exception:
        pass  # scoring failure must never break mapping

    return result


# ── Session management ────────────────────────────────────────────────────────

@trace
def create_session(pipeline_result: dict) -> dict:
    """Create a review session from pipeline results.

    The review screen shows ONLY canonical schema fields — never raw
    extractions. If the pipeline already produced `mapped_fields`, use
    them as-is. Otherwise derive them by running map_to_schema against
    the schema_id embedded in the result (or inferred from doc_info_type).
    """
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    session_id = str(uuid.uuid4())[:12]
    phase0 = pipeline_result.get("phase0", {})
    mapped = pipeline_result.get("mapped_fields", {})
    extraction = pipeline_result.get("extraction", {})
    schema_id = pipeline_result.get("schema_id", "")

    # If no mapped_fields were supplied, run the mapper ourselves so the
    # reviewer sees only canonical fields (not 80+ raw extraction keys).
    if not mapped:
        mapped = _build_mapped_fields(pipeline_result, phase0, schema_id)
        if not schema_id:
            # Update schema_id from whatever the mapper resolved
            schema_id = pipeline_result.get("schema_id", "") or schema_id

    review_fields = []

    # ALWAYS canonical-only — if mapping yielded nothing, we still render an
    # empty review (better than dumping all 80+ raw extractions on the user).
    for ck, info in (mapped or {}).items():
        review_fields.append({
            "field_key": ck,
            "raw_value": info.get("value") or "",
            "raw_source": info.get("raw_source"),
            "confidence": info.get("confidence", 0.0),
            "bounding_box": info.get("bounding_box"),
            "transform_type": info.get("transform_type"),
            "transform_config": info.get("transform_config", {}),
            "required": info.get("required", False),
            "canonical_type": info.get("canonical_type", "string"),
            "ai_reasoning": _build_reasoning(info),
            "status": "pending",
            "edited_value": None,
        })

    # The orchestrator sets `_needs_human_review=False` when the refinement
    # loop resolved every canonical field inside N passes. Such sessions
    # are born already approved — the reviewer doesn't need to touch them.
    # Anything that still has a null or below-threshold field lands as
    # pending_review and shows up on the Exception Review tab.
    needs_review = bool(pipeline_result.get("_needs_human_review", True))
    status = "pending_review" if needs_review else "approved"

    # If auto-approving, mark every field as accepted too so the review
    # UI shows an all-green state when someone opens it.
    if not needs_review:
        for f in review_fields:
            if f.get("raw_value"):
                f["status"] = "accepted"

    session = {
        "session_id": session_id,
        "created_at": datetime.now().isoformat(),
        "status": status,
        "auto_approved": (not needs_review),
        "refine_passes": pipeline_result.get("phase3_5_refine", {}).get("passes", 0),
        "schema_id": schema_id,
        "document": {
            "filename": phase0.get("filename", "unknown"),
            "file_type": phase0.get("file_type", "unknown"),
            "doc_type": phase0.get("doc_type", "unknown"),
            "doc_info_type": phase0.get("doc_info_type", ""),
        },
        "source_filepath": pipeline_result.get("source_filepath", ""),
        "party": pipeline_result.get("phase1_party", {}),
        "fields": review_fields,
        "records_count": pipeline_result.get("phase4", {}).get("records_count", 0),
        "extraction": extraction,
        "tokens_used": pipeline_result.get("tokens", {}),
    }

    path = SESSIONS_DIR / f"{session_id}.json"
    path.write_text(json.dumps(session, indent=2, default=str), encoding="utf-8")
    _session_cache[session_id] = session
    _cache_trim()

    # Bug fix: when the refinement loop auto-approves a session, also build
    # and save the LayoutProfile immediately. Previously only the manual
    # approve_session() path did this, so auto-approved sessions never got
    # a profile — meaning "Apply profile to new document" had nothing to use.
    if not needs_review:
        try:
            tokens_data = pipeline_result.get("_tokens_data")
            src = pipeline_result.get("source_filepath", "")
            if not tokens_data and src and Path(src).exists() and src.lower().endswith(".pdf"):
                from .tokenizer import pdf_to_tokens
                tokens_data = pdf_to_tokens(src)

            from ..layout.profile_builder import build_profile_from_review
            profile = build_profile_from_review(session, tokens_data)

            from .store import profile_store
            profile_store.put(profile)
        except Exception:
            pass  # profile creation is best-effort on auto-approve

    return session


# ── In-memory LRU cache ───────────────────────────────────────────────────────
# Review sessions can be 5–20 MB (full extraction + records). A single field
# accept/reject round trip used to be: disk read → JSON parse → mutate →
# JSON serialise → disk write — ~30–100 ms per click. Caching the parsed
# dict collapses that to microseconds on repeated access. Disk remains the
# authoritative store; the cache is a hot-path accelerator.

from collections import OrderedDict

_SESSION_CACHE_MAX = 64
_session_cache: "OrderedDict[str, dict]" = OrderedDict()


@trace
def _cache_trim():
    while len(_session_cache) > _SESSION_CACHE_MAX:
        _session_cache.popitem(last=False)  # evict oldest


@trace
def get_session(session_id: str) -> dict | None:
    # Fast path
    cached = _session_cache.get(session_id)
    if cached is not None:
        _session_cache.move_to_end(session_id)  # refresh LRU position
        return cached

    # Slow path: read from disk, populate cache
    path = SESSIONS_DIR / f"{session_id}.json"
    if not path.exists():
        return None
    try:
        session = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    _session_cache[session_id] = session
    _cache_trim()
    return session


@trace
def _save_session(session: dict):
    path = SESSIONS_DIR / f"{session['session_id']}.json"
    path.write_text(json.dumps(session, indent=2, default=str), encoding="utf-8")
    # Keep the cache coherent — subsequent reads must see the update.
    _session_cache[session["session_id"]] = session
    _session_cache.move_to_end(session["session_id"])
    _cache_trim()


@trace
def _dot_state_for_field(field: dict) -> str:
    """One-word state for the per-field dot next to each document card.

    Legend (matches the CSS):
      null  → no value extracted           (purple)
      low   → value but confidence < 0.6   (red)
      mid   → value and 0.6 ≤ conf < 0.85  (amber)
      high  → value and confidence ≥ 0.85  (green)

    Accepted/edited fields that have a value collapse to 'high'; a
    rejected field collapses to 'low' so the reviewer sees that their
    rejection still represents a problem.
    """
    value = (field.get("edited_value") or field.get("raw_value") or "").strip() \
        if isinstance(field.get("edited_value") or field.get("raw_value"), str) \
        else str(field.get("edited_value") or field.get("raw_value") or "")
    if not value:
        return "null"
    status = field.get("status", "pending")
    if status == "rejected":
        return "low"
    if status in ("accepted", "edited"):
        return "high"
    conf = float(field.get("confidence", 0.0) or 0.0)
    if conf >= 0.85:
        return "high"
    if conf >= 0.6:
        return "mid"
    return "low"


@trace
def list_sessions() -> list[dict]:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sessions = []
    for f in sorted(SESSIONS_DIR.glob("*.json"), reverse=True):
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
            fields = s.get("fields", [])
            doc = s.get("document", {}) or {}
            party = s.get("party", {}) or {}

            field_summary = [
                {"key": f.get("field_key", ""), "state": _dot_state_for_field(f)}
                for f in fields
            ]
            null_count = sum(1 for d in field_summary if d["state"] == "null")
            low_count = sum(1 for d in field_summary if d["state"] == "low")

            sessions.append({
                "session_id": s["session_id"],
                "status": s["status"],
                "filename": doc.get("filename", "unknown"),
                "doc_info_type": doc.get("doc_info_type", ""),
                "file_type": doc.get("file_type", ""),
                "party_id": party.get("party_id"),
                "party_name": party.get("party_name") or party.get("party_id"),
                "schema_id": s.get("schema_id", ""),
                "created_at": s["created_at"],
                "field_count": len(fields),
                "pending": sum(1 for f in fields if f.get("status") == "pending"),
                "accepted": sum(1 for f in fields if f.get("status") == "accepted"),
                "rejected": sum(1 for f in fields if f.get("status") == "rejected"),
                "edited": sum(1 for f in fields if f.get("status") == "edited"),
                "null_count": null_count,
                "low_count": low_count,
                "field_summary": field_summary,
                "auto_approved": bool(s.get("auto_approved")),
            })
        except (json.JSONDecodeError, KeyError):
            continue
    return sessions


# ── Field-level operations ────────────────────────────────────────────────────

@trace
def update_field(session_id, field_key, action, new_value=None):
    session = get_session(session_id)
    if not session:
        return None
    for field in session["fields"]:
        if field["field_key"] == field_key:
            if action == "accept":
                field["status"] = "accepted"
            elif action == "reject":
                field["status"] = "rejected"
            elif action == "edit":
                field["status"] = "edited"
                field["edited_value"] = new_value
            else:
                return None
            _save_session(session)
            return field
    return None


@trace
def bulk_accept(session_id, min_confidence=0.90):
    session = get_session(session_id)
    if not session:
        return 0
    count = 0
    for field in session["fields"]:
        if field["status"] == "pending" and field["confidence"] >= min_confidence:
            field["status"] = "accepted"
            count += 1
    _save_session(session)
    return count


# ── Approval → LayoutProfile with inferred bounding boxes ─────────────────────

@trace
def approve_session(session_id):
    """Approve session and save a LayoutProfile with bounding boxes inferred
    from the source document for each accepted/edited field."""
    session = get_session(session_id)
    if not session:
        return None

    # Bug fix: auto-accept all pending fields that have a value before
    # building the profile. Without this, build_profile_from_review sees
    # fields with status="pending" and skips them (it only processes
    # "accepted" or "edited"), producing a profile with 0 mappings.
    for field in session.get("fields", []):
        if field.get("status") == "pending":
            val = field.get("edited_value") or field.get("raw_value") or ""
            if str(val).strip():
                field["status"] = "accepted"

    session["status"] = "approved"
    session["approved_at"] = datetime.now().isoformat()
    _save_session(session)

    # Load source tokens for bounding box inference
    tokens_data = None
    src = session.get("source_filepath", "")
    if src and Path(src).exists() and src.lower().endswith(".pdf"):
        try:
            from .tokenizer import pdf_to_tokens
            tokens_data = pdf_to_tokens(src)
        except Exception:
            pass

    # Build a proper LayoutProfile via profile_builder
    from ..layout.profile_builder import build_profile_from_review
    profile = build_profile_from_review(session, tokens_data)

    # Save to profile_store (which persists to disk)
    from .store import profile_store
    profile_store.put(profile)

    return {
        "profile_id": profile.profile_id,
        "party_id": profile.party_id,
        "anchor_mappings": len(profile.anchor_mappings),
        "min_confidences": profile.min_confidences,
    }


@trace
def reject_session(session_id):
    session = get_session(session_id)
    if not session:
        return False
    session["status"] = "rejected"
    session["rejected_at"] = datetime.now().isoformat()
    _save_session(session)
    return True


@trace
def get_final_extraction(session_id):
    """Return the complete session data: raw extraction, canonical fields,
    party info, document metadata, and token usage. This gives downstream
    consumers every field the pipeline produced, not just the canonical
    subset shown in the review UI."""
    session = get_session(session_id)
    if not session:
        return None
    return {
        "session_id": session.get("session_id"),
        "status": session.get("status"),
        "document": session.get("document", {}),
        "party": session.get("party", {}),
        "schema_id": session.get("schema_id", ""),
        "extraction": session.get("extraction", {}),
        "canonical_fields": {
            f["field_key"]: (f.get("edited_value") if f.get("status") == "edited"
                             and f.get("edited_value") is not None
                             else f.get("raw_value", ""))
            for f in session.get("fields", [])
            if f.get("status") != "rejected"
        },
        "fields_detail": session.get("fields", []),
        "records_count": session.get("records_count", 0),
        "tokens_used": session.get("tokens_used", {}),
        "created_at": session.get("created_at"),
    }
