"""
confidence_scorer.py — Penalty-from-1.0 confidence scoring.

Philosophy
----------
A well-extracted value *starts at 1.0* and only loses points when it
fails a test we can actually run. This gives high one-shot confidence
to clean extractions and ensures fields without validation rules
aren't artificially held back by a fixed per-rule bonus budget.

Scoring pipeline
----------------

    empty value      → 0.00
    type check fails → TYPE_FAIL_FLOOR (0.05)
    otherwise:
        score = 1.0
        score -= PER_RULE_PENALTY × (missed validation rules)
        score -= CROSS_FIELD_INCONSISTENT_PENALTY if invoice math doesn't add up
        score clamped to [0, 1]

Examples (PER_RULE_PENALTY = 0.08)
----------------------------------

    invoice_number (0 rules, type passes)                     → 1.00
    total (2 rules, both pass, math consistent)               → 1.00
    total (2 rules, 1 passes, math consistent)                → 0.92
    total (2 rules, 0 pass, math consistent)                  → 0.84
    total (2 rules, both pass, math OFF by >2%)               → 0.85
    any field (type fails outright)                           → 0.05
"""

import re
from typing import Optional
from ..logger.trace import trace


# ── Tunable constants ────────────────────────────────────────────────────────

TYPE_FAIL_FLOOR = 0.05
PER_RULE_PENALTY = 0.08
CROSS_FIELD_INCONSISTENT_PENALTY = 0.15


# ═══════════════════════════════════════════════════════════════════════════════
#  Validation-rule checker (unchanged semantics, used for the penalty count)
# ═══════════════════════════════════════════════════════════════════════════════


@trace
def _passes_rule(rule: str, value: str) -> bool:
    """True iff the value satisfies the named rule. Unknown rules pass."""
    if rule == "presence":
        return bool(value and value.strip())

    if rule == "format_numeric":
        v = value.replace(",", "").replace("$", "").strip()
        try:
            float(v)
            return True
        except ValueError:
            return False

    if rule == "range_positive":
        v = value.replace(",", "").replace("$", "").strip()
        try:
            return float(v) > 0
        except ValueError:
            return False

    if rule == "range_non_negative":
        v = value.replace(",", "").replace("$", "").strip()
        try:
            return float(v) >= 0
        except ValueError:
            return False

    if rule == "format_iso8601":
        return bool(
            re.match(r"^\d{4}-\d{2}-\d{2}", value)
            or re.match(r"^\d{1,2}/\d{1,2}/\d{4}$", value)
        )

    if rule.startswith("regex:"):
        try:
            return bool(re.search(rule[6:], value))
        except re.error:
            return False

    return True  # unknown rule ⇒ treat as passed so custom rules aren't punished


# ═══════════════════════════════════════════════════════════════════════════════
#  Cross-field consistency (turns into a penalty when math is off)
# ═══════════════════════════════════════════════════════════════════════════════


@trace
def _extract_num(value) -> Optional[float]:
    try:
        return float(str(value).replace(",", "").replace("$", "").strip())
    except (ValueError, TypeError):
        return None


@trace
def _cross_field_inconsistent(
    canonical_key: str, value: str, all_mapped: dict
) -> bool:
    """Return True when this field's value contradicts related fields.

    - total ≠ subtotal+tax+shipping within 2% tolerance → inconsistent
    - subtotal > total                                   → inconsistent
    - tax or shipping > total                            → inconsistent
    Anything else → consistent (we don't know enough to call it wrong)."""
    v = _extract_num(value)
    if v is None or not all_mapped:
        return False

    subtotal = _extract_num(
        (all_mapped.get("subtotal") or {}).get("value", "")
    )
    tax = _extract_num((all_mapped.get("tax") or {}).get("value", ""))
    shipping = _extract_num(
        (all_mapped.get("shipping") or {}).get("value", "")
    )
    total = _extract_num((all_mapped.get("total") or {}).get("value", ""))

    if canonical_key == "total" and subtotal is not None:
        expected = subtotal + (tax or 0) + (shipping or 0)
        if expected > 0 and abs(v - expected) / expected >= 0.02:
            return True

    if canonical_key == "subtotal" and total is not None:
        if v > total:
            return True

    if canonical_key in ("tax", "shipping") and total is not None:
        if v > total:
            return True

    return False


# ═══════════════════════════════════════════════════════════════════════════════
#  Main scorer
# ═══════════════════════════════════════════════════════════════════════════════


@trace
def compute_confidence(
    value: str,
    canonical_key: str,
    canonical_type: str,
    base_confidence: float = 0.5,           # accepted for back-compat, unused
    source_key: str = "",                    # accepted for back-compat, unused
    validation_rules: list[str] = None,
    party_id: str = None,                    # accepted for back-compat, unused
    region: str = None,                      # accepted for back-compat, unused
    page_number: int = 1,                    # accepted for back-compat, unused
    all_mapped: dict = None,
    total_schema_fields: int = 10,           # accepted for back-compat, unused
    matched_count: int = 5,                  # accepted for back-compat, unused
) -> dict:
    """Penalty-from-1.0 confidence score.

    Returns: {"score": float, "signals": {...}}.
    Signals are informational (for tooltips / debugging); they do not
    modify the score beyond what the formula above captures.
    """
    # ── Empty value → no score ──────────────────────────────────────────
    if not value or not str(value).strip():
        return {
            "score": 0.0,
            "signals": {
                "type_pass": False,
                "rules_passed": "0/0",
                "cross_field": "n/a",
                "missing_value": True,
            },
        }

    # ── Type gate: hard floor if type check fails ───────────────────────
    from ..validation.rule_generator import value_passes_type
    type_pass = value_passes_type(value, canonical_type)
    if not type_pass:
        return {
            "score": TYPE_FAIL_FLOOR,
            "signals": {
                "type_pass": False,
                "rules_passed": f"0/{len(validation_rules or [])}",
                "cross_field": "n/a",
            },
        }

    # ── Start at full confidence, deduct penalties ──────────────────────
    score = 1.0

    rules = validation_rules or []
    rules_total = len(rules)
    rules_passed = sum(1 for r in rules if _passes_rule(r, value))
    missed = rules_total - rules_passed
    rule_penalty = missed * PER_RULE_PENALTY
    score -= rule_penalty

    inconsistent = _cross_field_inconsistent(
        canonical_key, value, all_mapped or {}
    )
    cross_penalty = CROSS_FIELD_INCONSISTENT_PENALTY if inconsistent else 0.0
    score -= cross_penalty

    score = max(0.0, min(1.0, score))

    return {
        "score": round(score, 4),
        "signals": {
            "type_pass": True,
            "rules_passed": f"{rules_passed}/{rules_total}",
            "rule_penalty": round(rule_penalty, 3),
            "cross_field": "inconsistent" if inconsistent else "consistent",
            "cross_penalty": round(cross_penalty, 3),
        },
    }
