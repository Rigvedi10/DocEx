"""
profile_applier.py — Apply a saved LayoutProfile to a new document.

For each canonical field in the profile, tries three strategies in order:
  1. Transform + anchor: find the label text, extract adjacent token, apply transform
  2. Anchor only: find the label text, extract adjacent token (raw)
  3. Bounding box: grab the token at the stored coordinates

Returns: { canonical_key: { value, strategy_used, confidence } }
"""

import re
from collections import defaultdict
from typing import Optional

from ..general_pipeline.models import LayoutProfile, AnchorMapping, AnchorContext
from ..logger.trace import trace


@trace
def _build_page_rows(page_dict):
    rows = defaultdict(list)
    for w, b in zip(page_dict.get("words", []), page_dict.get("boxes", [])):
        rows[(b[1] // 10) * 10].append((b[0], w, b))
    return sorted([(y, sorted(toks, key=lambda t: t[0])) for y, toks in rows.items()])


@trace
def _apply_transform(raw_value, tfm_type, tfm_config):
    """Apply a transform to a raw value string."""
    if not tfm_type or not raw_value:
        return raw_value

    if tfm_type == "strip_currency":
        return raw_value.replace("$", "").replace(",", "").strip()

    if tfm_type == "regex_capture":
        m = re.search(tfm_config.get("pattern", ""), raw_value)
        if m:
            return m.group(tfm_config.get("group", 0))

    if tfm_type == "date_parse":
        try:
            from datetime import datetime
            parsed = datetime.strptime(raw_value, tfm_config.get("input_format", ""))
            return parsed.strftime(tfm_config.get("output_format", "%Y-%m-%d"))
        except Exception:
            pass

    return raw_value


@trace
def _find_label_end(toks, label_words):
    """Locate the token index immediately after the last label word on a row.
    Returns None if the label isn't a contiguous prefix of the row."""
    for ti in range(len(toks)):
        ok = True
        for li, lw in enumerate(label_words):
            if ti + li >= len(toks) or toks[ti + li][1] != lw:
                ok = False
                break
        if ok:
            return ti + len(label_words)
    return None


@trace
def _harvest_row_value(toks, start_idx):
    """Take every remaining token on the row from start_idx onward, joined.

    This handles variable-width values like "Advanced Robotics Corp" (3
    words) when training captured "NanoFab Technologies" (2 words) — the
    label row's logical value is everything after the label on the same
    row, regardless of length."""
    if start_idx is None or start_idx >= len(toks):
        return None
    parts = [toks[j][1] for j in range(start_idx, len(toks))]
    return " ".join(parts).strip() or None


@trace
def _strategy_1_transform_anchor(am: AnchorMapping, tokens_data: dict) -> Optional[str]:
    """Strategy 1: Find the anchor label text, extract the adjacent value,
    then apply the transform.

    For `position=left` the value is every token remaining on the label's
    row after the label itself (variable length — see _harvest_row_value).
    For `position=above` the value is the row below, read from `value_index`
    to end of row. For `position=same_row` it's from `value_index` to end."""
    ctx = am.anchor_context
    if not ctx or not ctx.label_text:
        return None

    label = ctx.label_text.strip()
    position = ctx.label_position or "left"
    label_words = label.split()

    for pg in tokens_data.get("pages", []):
        page_rows = _build_page_rows(pg)

        for ri, (y, toks) in enumerate(page_rows):
            row_text = " ".join(w for _, w, _ in toks)
            if label not in row_text:
                continue

            raw = None
            if position == "left":
                end = _find_label_end(toks, label_words)
                raw = _harvest_row_value(toks, end) if end is not None else None
            elif position == "above" and ri + 1 < len(page_rows):
                _, below_toks = page_rows[ri + 1]
                idx = ctx.value_index if ctx.value_index >= 0 else 0
                raw = _harvest_row_value(below_toks, idx)
            elif position == "same_row":
                idx = ctx.value_index if ctx.value_index >= 0 else 0
                raw = _harvest_row_value(toks, idx)

            if raw:
                if am.transform_type:
                    return _apply_transform(
                        raw, am.transform_type, am.transform_config
                    )
                return raw

    return None


@trace
def _strategy_2_anchor_only(am: AnchorMapping, tokens_data: dict) -> Optional[str]:
    """Strategy 2: Same positional logic as strategy 1, no transform."""
    ctx = am.anchor_context
    if not ctx or not ctx.label_text:
        return None

    label = ctx.label_text.strip()
    position = ctx.label_position or "left"
    label_words = label.split()

    for pg in tokens_data.get("pages", []):
        page_rows = _build_page_rows(pg)

        for ri, (y, toks) in enumerate(page_rows):
            row_text = " ".join(w for _, w, _ in toks)
            if label not in row_text:
                continue

            if position == "left":
                end = _find_label_end(toks, label_words)
                v = _harvest_row_value(toks, end) if end is not None else None
                if v:
                    return v
            elif position == "above" and ri + 1 < len(page_rows):
                _, below_toks = page_rows[ri + 1]
                idx = ctx.value_index if ctx.value_index >= 0 else 0
                v = _harvest_row_value(below_toks, idx)
                if v:
                    return v
            elif position == "same_row":
                idx = ctx.value_index if ctx.value_index >= 0 else 0
                v = _harvest_row_value(toks, idx)
                if v:
                    return v

    return None


@trace
def _strategy_3_bounding_box(am: AnchorMapping, tokens_data: dict) -> Optional[str]:
    """Strategy 3: Collect every token whose own bounding box overlaps the
    stored bbox region (with generous horizontal tolerance to catch the
    whole value, e.g. a two-word vendor name "Future Electronics" even
    though the training bbox only spanned the first word).

    Tokens are joined left-to-right in reading order. Returns None when
    no overlap is found."""
    bbox = am.bounding_box
    if not bbox or len(bbox) < 4:
        return None

    tx0, ty0, tx1, ty1 = bbox[0], bbox[1], bbox[2], bbox[3]
    # Train-time bbox was measured on a single token; widen it so we
    # harvest the full value on documents where the value happens to be
    # longer. Height stays near the original to avoid bleeding into
    # rows above/below.
    height = max(ty1 - ty0, 20)
    pad_y = max(int(height * 0.3), 6)
    min_y, max_y = ty0 - pad_y, ty1 + pad_y

    for pg in tokens_data.get("pages", []):
        page_w = pg.get("image_w", 1000)
        # Horizontal tolerance: the training bbox was measured on a
        # single-token value, so widen in both directions. Generous to
        # the right (value might be longer than what trained) and a
        # modest pad left to absorb small layout drift (e.g. a vendor
        # name that starts ~20px earlier than the trained logo position).
        pad_x_left = max(int(page_w * 0.05), 30)
        pad_x_right = int(page_w * 0.25)

        hits: list[tuple[int, int, str]] = []
        for w, b in zip(pg.get("words", []), pg.get("boxes", [])):
            wx0, wy0, wx1, wy1 = b[0], b[1], b[2], b[3]
            # Vertical overlap must be tight
            if wy1 < min_y or wy0 > max_y:
                continue
            # Horizontal: allow a left pad for drift, generous right pad
            # so multi-word values fit.
            if wx0 < tx0 - pad_x_left or wx0 > tx1 + pad_x_right:
                continue
            hits.append((wy0, wx0, w))

        if hits:
            hits.sort(key=lambda t: (t[0] // 10, t[1]))  # row-major order
            return " ".join(w for _, _, w in hits).strip() or None

    return None


@trace
def apply_profile(
    profile: LayoutProfile,
    tokens_data: dict,
    schema=None,
) -> dict:
    """Apply a saved profile to a new document's token data.

    For each anchor mapping, tries strategies in order:
      1. Transform + anchor → clean value
      2. Anchor only → raw value
      3. Bounding box → raw token at location

    If `schema` (a CanonicalSchema) is provided, each field's
    `validation_rules` and `type` are forwarded to the confidence
    scorer so rule-based penalties can actually fire. Without a schema
    the scorer only applies the type gate and cross-field math check.

    Returns: { canonical_key: { value, strategy, confidence, signals } }
    """
    results = {}

    for am in profile.anchor_mappings:
        value = None
        strategy_used = None

        # Strategy 1: transform + anchor
        value = _strategy_1_transform_anchor(am, tokens_data)
        if value:
            strategy_used = "transform_anchor"
        else:
            # Strategy 2: anchor only
            value = _strategy_2_anchor_only(am, tokens_data)
            if value:
                strategy_used = "anchor_only"
            else:
                # Strategy 3: bounding box
                value = _strategy_3_bounding_box(am, tokens_data)
                if value:
                    strategy_used = "bounding_box"
                elif am.approved_value:
                    # Strategy 4: static fallback — use the approved value directly
                    # For values not present as tokens (brand names, inferred data)
                    value = am.approved_value
                    strategy_used = "static_approved"

        results[am.canonical_key] = {
            "value": value,
            "strategy": strategy_used or "not_found",
            "confidence": 0.0,  # will be overwritten below
            "source_key": am.source_key,
        }

    # Build field lookup from the schema so we can pass type + rules per field
    canon_fields = {}
    if schema is not None:
        canon_fields = {f.field_key: f for f in getattr(schema, "fields", [])}

    from .confidence_scorer import compute_confidence
    for am in profile.anchor_mappings:
        info = results.get(am.canonical_key, {})
        if not info.get("value"):
            continue
        cf = canon_fields.get(am.canonical_key)
        ctx = am.anchor_context
        scored = compute_confidence(
            value=info["value"],
            canonical_key=am.canonical_key,
            canonical_type=(cf.type if cf else "string"),
            validation_rules=(cf.validation_rules if cf else []),
            base_confidence=am.confidence,
            source_key=am.source_key,
            party_id=profile.party_id,
            region=ctx.region if ctx else None,
            page_number=ctx.page_number if ctx else 1,
            all_mapped=results,
        )
        info["confidence"] = scored["score"]
        info["confidence_signals"] = scored["signals"]

    return results
