"""
confidence_scorer.py — Multi-signal confidence scoring.

Computes a weighted confidence score from 7 signals:
  1. Extraction strategy  (how was the value found)
  2. Validation agreement (does the value pass type/format/range checks)
  3. Anchor consistency   (has this label been seen in past approved profiles)
  4. Value pattern match  (does the value match the schema's expected format)
  5. Spatial consistency   (is the value in the expected page region)
  6. Cross-field coherence (do related fields add up correctly)
  7. Document completeness (how many schema fields got matched overall)

Each signal returns 0.0-1.0. The final score is a weighted sum, normalized.

Usage:
    score = compute_confidence(value, canonical_field, signals_context)
"""

import re
from typing import Optional
from pathlib import Path

# ── Weights (must sum to 1.0) ─────────────────────────────────────────────────
# Tunable. Higher weight = more influence on final score.

WEIGHTS = {
    "extraction_strategy":   0.25,  # base: how reliable was the extraction method
    "validation_agreement":  0.20,  # does the value pass all validators for this field
    "anchor_consistency":    0.15,  # has this label→field mapping been approved before
    "value_pattern":         0.15,  # does the value format match the canonical type
    "spatial_consistency":   0.05,  # is the value in the expected page region
    "cross_field_coherence": 0.10,  # do related numeric fields add up
    "doc_completeness":      0.10,  # what fraction of schema fields got matched
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal 1: Extraction strategy (already exists — just normalize)
# ═══════════════════════════════════════════════════════════════════════════════

def _signal_extraction_strategy(base_confidence: float) -> float:
    """Pass through the extraction-strategy confidence as-is (already 0.0-1.0)."""
    return max(0.0, min(1.0, base_confidence))


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal 2: Validation agreement
# ═══════════════════════════════════════════════════════════════════════════════

def _signal_validation(value: str, canonical_type: str,
                       validation_rules: list[str] = None) -> float:
    """1.0 if value passes all type+rule checks, 0.0 if it fails type check,
    partial score if it passes type but fails some rules."""
    from ..validation.rule_generator import value_passes_type
    if not value or not value.strip():
        return 0.0
    if not value_passes_type(value, canonical_type):
        return 0.0
    # Passed type check — now check explicit rules
    rules = validation_rules or []
    if not rules:
        return 1.0
    passed = 0
    for rule in rules:
        if rule == "presence" and value.strip():
            passed += 1
        elif rule == "format_numeric":
            v = value.replace(",", "").replace("$", "").strip()
            try:
                float(v); passed += 1
            except ValueError:
                pass
        elif rule == "range_positive":
            v = value.replace(",", "").replace("$", "").strip()
            try:
                if float(v) > 0: passed += 1
            except ValueError:
                pass
        elif rule == "range_non_negative":
            v = value.replace(",", "").replace("$", "").strip()
            try:
                if float(v) >= 0: passed += 1
            except ValueError:
                pass
        elif rule.startswith("regex:"):
            if re.search(rule[6:], value):
                passed += 1
        elif rule == "format_iso8601":
            if re.match(r'^\d{4}-\d{2}-\d{2}', value) or re.match(r'^\d{1,2}/\d{1,2}/\d{4}$', value):
                passed += 1
        else:
            passed += 1  # unknown rule = assume pass
    return passed / max(len(rules), 1)


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal 3: Anchor consistency (has this label been approved before?)
# ═══════════════════════════════════════════════════════════════════════════════

def _signal_anchor_consistency(source_key: str, canonical_key: str,
                                party_id: str = None) -> float:
    """1.0 if this source_key→canonical_key mapping was approved in a past profile.
    0.5 if the canonical_key exists in any past profile. 0.0 if never seen."""
    try:
        from ..general_pipeline.store import profile_store
        from ..general_pipeline.models import LayoutProfile
    except ImportError:
        return 0.5  # can't check — neutral score

    profiles = [p for p in profile_store.list() if isinstance(p, LayoutProfile)]

    # Check party-specific profiles first, then any profile
    for p in profiles:
        if party_id and p.party_id.lower() != party_id.lower():
            continue
        for am in p.anchor_mappings:
            if am.source_key == source_key and am.canonical_key == canonical_key:
                return 1.0
            if am.canonical_key == canonical_key:
                return 0.7  # right canonical field but different source

    # Check across all profiles
    for p in profiles:
        for am in p.anchor_mappings:
            if am.source_key == source_key and am.canonical_key == canonical_key:
                return 0.8  # seen in another party's profile
    return 0.3  # never seen


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal 4: Value pattern match (does the format fit the canonical type?)
# ═══════════════════════════════════════════════════════════════════════════════

def _signal_value_pattern(value: str, canonical_type: str) -> float:
    """How well does the value's format match the expected type?"""
    v = str(value).strip()
    if not v:
        return 0.0

    if canonical_type == "currency":
        # Strong match: has $ and digits with decimals
        if re.match(r'^[\$\s]*[\d,]+\.\d{2}$', v):
            return 1.0
        if re.match(r'^[\$\s]*[\d,]+\.?\d*$', v):
            return 0.7
        return 0.1

    if canonical_type == "date":
        if re.match(r'^\d{4}-\d{2}-\d{2}$', v):
            return 1.0  # ISO format
        if re.match(r'^\d{1,2}/\d{1,2}/\d{4}$', v):
            return 0.9  # US format
        if re.match(r'^\d{1,4}[/\-\.]\d{1,2}[/\-\.]\d{1,4}$', v):
            return 0.7
        return 0.1

    if canonical_type == "integer":
        if v.replace(",", "").isdigit():
            return 1.0
        return 0.1

    if canonical_type == "string":
        # Strings are lenient — but penalize if it looks like a number/amount
        # when the field name suggests it shouldn't be (e.g. vendor_name)
        if len(v) > 2:
            return 0.8
        return 0.5

    return 0.5  # unknown type


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal 5: Spatial consistency (is the value where we expect it?)
# ═══════════════════════════════════════════════════════════════════════════════

def _signal_spatial(region: str = None, page_number: int = 1,
                    canonical_key: str = "") -> float:
    """Score based on whether the value is in a sensible page region.
    Header fields (dates, numbers) should be in header/body.
    Summary fields (totals) should be in body/footer."""
    if not region:
        return 0.5  # no spatial info — neutral

    # General heuristic: most invoice fields are on page 1
    page_score = 1.0 if page_number == 1 else 0.6

    region_score = 0.5
    if region == "header":
        region_score = 0.8  # most key fields are in the header
    elif region == "body":
        region_score = 0.7
    elif region == "footer":
        region_score = 0.6  # totals sometimes in footer

    return (page_score + region_score) / 2


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal 6: Cross-field coherence
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_num(value: str) -> Optional[float]:
    try:
        return float(str(value).replace(",", "").replace("$", "").strip())
    except (ValueError, TypeError):
        return None


def _signal_cross_field(canonical_key: str, value: str,
                         all_mapped: dict) -> float:
    """Check if this field's value is coherent with related fields.
    E.g. total ≈ subtotal + tax + shipping."""
    v = _extract_num(value)
    if v is None:
        return 0.5  # can't check — neutral

    # Only check numeric/currency fields
    subtotal = _extract_num(str(all_mapped.get("subtotal", {}).get("value", "")))
    tax = _extract_num(str(all_mapped.get("tax", {}).get("value", "")))
    shipping = _extract_num(str(all_mapped.get("shipping", {}).get("value", "")))
    total = _extract_num(str(all_mapped.get("total", {}).get("value", "")))

    if canonical_key == "total" and subtotal is not None:
        expected = subtotal + (tax or 0) + (shipping or 0)
        if expected > 0 and abs(v - expected) / expected < 0.02:
            return 1.0
        elif expected > 0 and abs(v - expected) / expected < 0.10:
            return 0.7
        elif expected > 0:
            return 0.3  # doesn't add up

    if canonical_key == "subtotal" and total is not None:
        # Subtotal should be less than total
        if v <= total:
            return 0.9
        else:
            return 0.3  # subtotal > total is suspicious

    if canonical_key == "tax" and total is not None and subtotal is not None:
        if v <= total and v <= subtotal:
            return 0.9
        else:
            return 0.4

    if canonical_key == "shipping" and total is not None:
        if v <= total:
            return 0.9
        else:
            return 0.4

    return 0.5  # no cross-field check applicable


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal 7 (8 in original list): Document completeness
# ═══════════════════════════════════════════════════════════════════════════════

def _signal_completeness(total_schema_fields: int,
                          matched_count: int) -> float:
    """How many schema fields got matched. Higher = more trustworthy doc."""
    if total_schema_fields == 0:
        return 0.5
    ratio = matched_count / total_schema_fields
    # Scale: 90%+ matched → 1.0, 50% → 0.5, 0% → 0.1
    return max(0.1, min(1.0, ratio))


# ═══════════════════════════════════════════════════════════════════════════════
#  Main scorer: weighted combination of all signals
# ═══════════════════════════════════════════════════════════════════════════════

def compute_confidence(
    value: str,
    canonical_key: str,
    canonical_type: str,
    base_confidence: float = 0.5,
    source_key: str = "",
    validation_rules: list[str] = None,
    party_id: str = None,
    region: str = None,
    page_number: int = 1,
    all_mapped: dict = None,
    total_schema_fields: int = 10,
    matched_count: int = 5,
) -> dict:
    """Compute a weighted multi-signal confidence score.

    Returns: {
        "score": float (0.0-1.0),
        "signals": {signal_name: float} for transparency
    }
    """
    signals = {
        "extraction_strategy": _signal_extraction_strategy(base_confidence),
        "validation_agreement": _signal_validation(
            value, canonical_type, validation_rules),
        "anchor_consistency": _signal_anchor_consistency(
            source_key, canonical_key, party_id),
        "value_pattern": _signal_value_pattern(value, canonical_type),
        "spatial_consistency": _signal_spatial(
            region, page_number, canonical_key),
        "cross_field_coherence": _signal_cross_field(
            canonical_key, value, all_mapped or {}),
        "doc_completeness": _signal_completeness(
            total_schema_fields, matched_count),
    }

    # Weighted sum
    score = sum(WEIGHTS[k] * signals[k] for k in WEIGHTS)
    # Clamp to 0.0-1.0
    score = max(0.0, min(1.0, score))

    return {"score": round(score, 4), "signals": {k: round(v, 3) for k, v in signals.items()}}
