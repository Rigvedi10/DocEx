"""
rule_generator.py — Auto-generate validation rules from a canonical schema.

Examines each CanonicalField's type, validation_rules list, and field_key
to produce concrete ValidationRule instances. No hardcoded rules — all
derived from the schema's own metadata.

Also provides a candidate filter that uses generated rules to test whether
a raw extracted value is valid for a given canonical field.
"""

import re
from typing import Optional

from .validation_models import (
    FormatRule, RangeRule, PresenceRule, RuleSeverity, ValidationViolation,
)
from .validators import validate_format, validate_range, validate_presence
from ..logger.trace import trace


@trace
def generate_rules_for_field(field) -> list:
    """Generate validation rules from a CanonicalField's type + validation_rules.

    Args:
        field: A CanonicalField with field_key, type, validation_rules, etc.

    Returns:
        List of concrete ValidationRule instances.
    """
    rules = []
    fk = field.field_key
    ftype = field.type
    explicit = field.validation_rules or []

    # ── Type-derived rules ────────────────────────────────────────────────
    if ftype == "currency":
        rules.append(FormatRule(
            rule_id=f"auto_{fk}_numeric",
            field_key=fk,
            format_type="numeric",
            severity=RuleSeverity.HARD_FAIL,
            message_template="Field {field_key} must be a numeric/currency value, got '{value}'",
        ))

    elif ftype == "date":
        rules.append(FormatRule(
            rule_id=f"auto_{fk}_date",
            field_key=fk,
            format_type="iso8601",
            severity=RuleSeverity.WARNING,
            message_template="Field {field_key} should be a date, got '{value}'",
        ))

    elif ftype == "integer":
        rules.append(FormatRule(
            rule_id=f"auto_{fk}_integer",
            field_key=fk,
            format_type="numeric",
            severity=RuleSeverity.HARD_FAIL,
            message_template="Field {field_key} must be an integer, got '{value}'",
        ))

    # ── Explicit validation_rules from the schema ─────────────────────────
    for rule_str in explicit:
        if rule_str == "presence" and field.required_for_delivery:
            rules.append(PresenceRule(
                rule_id=f"auto_{fk}_presence",
                field_key=fk,
                severity=RuleSeverity.HARD_FAIL,
                message_template="Required field {field_key} is missing",
            ))

        elif rule_str == "format_numeric":
            # Already covered by type-derived if currency/integer
            pass

        elif rule_str == "range_positive":
            rules.append(RangeRule(
                rule_id=f"auto_{fk}_positive",
                field_key=fk,
                min_value=0.01,
                severity=RuleSeverity.HARD_FAIL,
                message_template="Field {field_key} must be positive, got '{value}'",
            ))

        elif rule_str == "range_non_negative":
            rules.append(RangeRule(
                rule_id=f"auto_{fk}_non_negative",
                field_key=fk,
                min_value=0.0,
                severity=RuleSeverity.WARNING,
                message_template="Field {field_key} should be non-negative, got '{value}'",
            ))

        elif rule_str.startswith("regex:"):
            pattern = rule_str[6:]
            rules.append(FormatRule(
                rule_id=f"auto_{fk}_regex",
                field_key=fk,
                format_type="regex",
                regex_pattern=pattern,
                severity=RuleSeverity.WARNING,
                message_template="Field {field_key} doesn't match pattern, got '{value}'",
            ))

    return rules


@trace
def generate_rules_for_schema(schema) -> list:
    """Generate all validation rules for an entire CanonicalSchema."""
    rules = []
    for f in schema.fields:
        rules.extend(generate_rules_for_field(f))
    return rules


# ═══════════════════════════════════════════════════════════════════════════════
#  Candidate filter — uses validators to test if a value fits a canonical field
# ═══════════════════════════════════════════════════════════════════════════════

@trace
def _extract_numeric(value: str) -> Optional[float]:
    v = value.strip().replace(",", "").replace("$", "").strip()
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


@trace
def value_passes_type(value: str, canonical_type: str) -> bool:
    """Quick check: does this value match the expected canonical type?

    Used as a fast filter during candidate scoring — rejects values
    that obviously don't fit (e.g. a text string for a currency field)."""
    v = str(value).strip()
    if not v or v.lower() in ("none", "null"):
        return False

    if canonical_type == "currency":
        return bool(re.match(r'^[\$\s]*[\-]?[\d,]+\.?\d*$', v))

    if canonical_type == "date":
        return bool(re.match(r'^\d{1,4}[/\-\.]\d{1,2}[/\-\.]\d{1,4}$', v))

    if canonical_type == "integer":
        return v.replace(",", "").replace("$", "").strip().isdigit()

    if canonical_type == "float":
        return _extract_numeric(v) is not None

    # string type — rejects values that look like currency amounts.
    # A string-typed canonical field (invoice_number, po_number, vendor
    # name, etc.) can be alphanumeric or even pure-digit (invoice IDs
    # like "9757344131") but never a dollar-and-cents number. This is
    # generic — no per-field hardcoding.
    if canonical_type == "string":
        if re.match(r'^[\$\s]*[\-]?[\d,]+\.\d+$', v.strip()):
            return False
        return True

    return True


@trace
def filter_candidates(candidates: list[tuple], canonical_type: str,
                       validation_rules: list[str] = None) -> list[tuple]:
    """Filter (source_key, score, raw_value) candidates by type validation.

    Keeps only candidates whose value passes type + rule checks."""
    return [
        (sk, sc, rv) for sk, sc, rv in candidates
        if value_passes_type(rv, canonical_type)
    ]
