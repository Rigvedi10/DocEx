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


def _build_page_rows(page_dict):
    rows = defaultdict(list)
    for w, b in zip(page_dict.get("words", []), page_dict.get("boxes", [])):
        rows[(b[1] // 10) * 10].append((b[0], w, b))
    return sorted([(y, sorted(toks, key=lambda t: t[0])) for y, toks in rows.items()])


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


def _strategy_1_transform_anchor(am: AnchorMapping, tokens_data: dict) -> Optional[str]:
    """Strategy 1: Find the anchor label text, extract the adjacent value token,
    then apply the transform.

    Returns the transformed value or None if anchor not found."""
    ctx = am.anchor_context
    if not ctx or not ctx.label_text:
        return None

    label = ctx.label_text.strip()
    position = ctx.label_position or "left"

    for pg in tokens_data.get("pages", []):
        page_rows = _build_page_rows(pg)

        for ri, (y, toks) in enumerate(page_rows):
            row_text = " ".join(w for _, w, _ in toks)

            # Check if this row contains the label text
            if label not in row_text:
                continue

            if position == "left":
                # Value is to the RIGHT of the label.
                # Find where the label ends, take the next token(s)
                label_words = label.split()
                label_end_idx = None
                for ti in range(len(toks)):
                    # Check if tokens starting at ti match the label words
                    match = True
                    for li, lw in enumerate(label_words):
                        if ti + li >= len(toks):
                            match = False
                            break
                        if toks[ti + li][1] != lw:
                            match = False
                            break
                    if match:
                        label_end_idx = ti + len(label_words)
                        break

                if label_end_idx is not None and label_end_idx < len(toks):
                    # Grab remaining tokens after the label.
                    # If the approved value had N words, take N tokens.
                    n_words = len(am.approved_value.split()) if am.approved_value else 1
                    value_toks = [toks[j][1] for j in range(label_end_idx,
                                  min(len(toks), label_end_idx + max(n_words, 1)))]
                    raw = " ".join(value_toks)
                    if am.transform_type:
                        return _apply_transform(raw, am.transform_type, am.transform_config)
                    return raw

            elif position == "above":
                # Value is in the row BELOW. Use value_index to pick the right token.
                if ri + 1 < len(page_rows):
                    _, below_toks = page_rows[ri + 1]
                    idx = ctx.value_index if ctx.value_index >= 0 else 0
                    if idx < len(below_toks):
                        raw = below_toks[idx][1]
                        if am.transform_type:
                            return _apply_transform(raw, am.transform_type, am.transform_config)
                        return raw

            elif position == "same_row":
                idx = ctx.value_index if ctx.value_index >= 0 else 0
                if idx < len(toks):
                    raw = toks[idx][1]
                    if am.transform_type:
                        return _apply_transform(raw, am.transform_type, am.transform_config)
                    return raw

    return None


def _strategy_2_anchor_only(am: AnchorMapping, tokens_data: dict) -> Optional[str]:
    """Strategy 2: Find the anchor label, extract raw adjacent value (no transform).

    Same logic as strategy 1 but skips the transform step."""
    ctx = am.anchor_context
    if not ctx or not ctx.label_text:
        return None

    label = ctx.label_text.strip()
    position = ctx.label_position or "left"

    for pg in tokens_data.get("pages", []):
        page_rows = _build_page_rows(pg)

        for ri, (y, toks) in enumerate(page_rows):
            row_text = " ".join(w for _, w, _ in toks)
            if label not in row_text:
                continue

            if position == "left":
                label_words = label.split()
                for ti in range(len(toks)):
                    match = all(ti + li < len(toks) and toks[ti + li][1] == lw
                                for li, lw in enumerate(label_words))
                    if match:
                        end = ti + len(label_words)
                        if end < len(toks):
                            n_words = len(am.approved_value.split()) if am.approved_value else 1
                            parts = [toks[j][1] for j in range(end, min(len(toks), end + max(n_words, 1)))]
                            return " ".join(parts)

            elif position == "above" and ri + 1 < len(page_rows):
                _, below_toks = page_rows[ri + 1]
                idx = ctx.value_index if ctx.value_index >= 0 else 0
                if idx < len(below_toks):
                    return below_toks[idx][1]

            elif position == "same_row":
                idx = ctx.value_index if ctx.value_index >= 0 else 0
                if idx < len(toks):
                    return toks[idx][1]

    return None


def _strategy_3_bounding_box(am: AnchorMapping, tokens_data: dict) -> Optional[str]:
    """Strategy 3: Grab the token closest to the stored bounding box coordinates.

    Uses a tolerance of 20% of page width to handle minor layout shifts."""
    bbox = am.bounding_box
    if not bbox or len(bbox) < 4:
        return None

    target_x, target_y = bbox[0], bbox[1]

    for pg in tokens_data.get("pages", []):
        page_w = pg.get("image_w", 1000)
        tol_x = page_w * 0.10  # 10% horizontal tolerance
        tol_y = 20             # 20px vertical tolerance

        best_word = None
        best_dist = float("inf")
        for w, b in zip(pg.get("words", []), pg.get("boxes", [])):
            dx = abs(b[0] - target_x)
            dy = abs(b[1] - target_y)
            if dx < tol_x and dy < tol_y:
                dist = dx + dy
                if dist < best_dist:
                    best_dist = dist
                    best_word = w

        if best_word:
            return best_word

    return None


def apply_profile(profile: LayoutProfile, tokens_data: dict) -> dict:
    """Apply a saved profile to a new document's token data.

    For each anchor mapping, tries strategies in order:
      1. Transform + anchor → clean value
      2. Anchor only → raw value
      3. Bounding box → raw token at location

    Returns: { canonical_key: { value, strategy, confidence } }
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
            "confidence": am.confidence if value else 0.0,
            "source_key": am.source_key,
        }

    # Recompute confidence using multi-signal scorer
    from .confidence_scorer import compute_confidence
    matched_count = sum(1 for v in results.values() if v.get("value"))

    for am in profile.anchor_mappings:
        info = results.get(am.canonical_key, {})
        if not info.get("value"):
            continue
        ctx = am.anchor_context
        scored = compute_confidence(
            value=info["value"],
            canonical_key=am.canonical_key,
            canonical_type="string",  # profile doesn't store type — use neutral
            base_confidence=am.confidence,
            source_key=am.source_key,
            party_id=profile.party_id,
            region=ctx.region if ctx else None,
            page_number=ctx.page_number if ctx else 1,
            all_mapped=results,
            total_schema_fields=len(profile.anchor_mappings),
            matched_count=matched_count,
        )
        info["confidence"] = scored["score"]
        info["confidence_signals"] = scored["signals"]

    return results
