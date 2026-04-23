"""
validators.py — Pure-Python validation functions, one per rule category.

Each function takes a rule and a fields dict, returning an optional
ValidationViolation.  ZERO FastAPI imports — this module is usable
in any context (CLI, worker, tests).

The fields dict is expected to have the shape::

    { "field_key": {"value": "...", "confidence": 0.95, ...}, ... }
"""

from __future__ import annotations

import re
import logging
from datetime import datetime, date
from typing import Optional

from .validation_models import (
    BusinessRule,
    ConfidenceFloorRule,
    CrossFieldRule,
    FormatRule,
    PresenceRule,
    RangeRule,
    ReferentialRule,
    RuleSeverity,
    ValidationViolation,
)
from ..logger.trace import trace

logger = logging.getLogger(__name__)

# Whitelist for eval() in cross-field / business expressions.
SAFE_BUILTINS = {
    "sum": sum,
    "len": len,
    "abs": abs,
    "True": True,
    "False": False,
    "min": min,
    "max": max,
    "round": round,
}


@trace
def _render_message(
    template: str,
    field_key: str = "",
    value: str = "",
    threshold: str = "",
) -> str:
    """Render a rule's message_template, swallowing format errors."""
    try:
        return template.format(field_key=field_key, value=value, threshold=threshold)
    except Exception:
        return template


@trace
def _is_overridable(severity: RuleSeverity) -> bool:
    return severity != RuleSeverity.HARD_FAIL


# ── 1. Presence ──────────────────────────────────────────────────────────────


@trace
def validate_presence(
    rule: PresenceRule, fields: dict
) -> Optional[ValidationViolation]:
    """Check that field_key exists and has a non-empty value."""
    entry = fields.get(rule.field_key)
    value = entry.get("value", "") if isinstance(entry, dict) else None

    if not value or str(value).strip() == "":
        return ValidationViolation(
            rule_id=rule.rule_id,
            category=rule.category,
            severity=rule.severity,
            field_key=rule.field_key,
            raw_value=str(value) if value is not None else None,
            message=_render_message(rule.message_template, field_key=rule.field_key),
            is_overridable=_is_overridable(rule.severity),
        )
    return None


# ── 2. Format ────────────────────────────────────────────────────────────────


@trace
def _check_iso8601(value: str) -> bool:
    """Return True if value looks like an ISO-8601 date or datetime."""
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            datetime.strptime(value.strip(), fmt)
            return True
        except ValueError:
            continue
    return False


@trace
def _check_numeric(value: str) -> bool:
    try:
        float(value.replace(",", "").strip())
        return True
    except (ValueError, TypeError):
        return False


@trace
def _check_email(value: str) -> bool:
    return "@" in value and "." in value.split("@")[-1]


@trace
def validate_format(
    rule: FormatRule, fields: dict
) -> Optional[ValidationViolation]:
    """Validate the format of a field value (iso8601 / numeric / email / regex)."""
    entry = fields.get(rule.field_key)
    if entry is None:
        return None  # presence is checked separately
    value = str(entry.get("value", "")) if isinstance(entry, dict) else str(entry)

    valid = True
    if rule.format_type == "iso8601":
        valid = _check_iso8601(value)
    elif rule.format_type == "numeric":
        valid = _check_numeric(value)
    elif rule.format_type == "email":
        valid = _check_email(value)
    elif rule.format_type == "regex":
        if rule.regex_pattern:
            valid = re.fullmatch(rule.regex_pattern, value) is not None
        else:
            valid = True  # no pattern = pass
    else:
        valid = True  # unknown format_type = pass

    if not valid:
        return ValidationViolation(
            rule_id=rule.rule_id,
            category=rule.category,
            severity=rule.severity,
            field_key=rule.field_key,
            raw_value=value,
            message=_render_message(
                rule.message_template, field_key=rule.field_key, value=value
            ),
            is_overridable=_is_overridable(rule.severity),
        )
    return None


# ── 3. Range ─────────────────────────────────────────────────────────────────


@trace
def validate_range(
    rule: RangeRule, fields: dict
) -> Optional[ValidationViolation]:
    """Validate numeric range or future-date constraint."""
    entry = fields.get(rule.field_key)
    if entry is None:
        return None
    value = str(entry.get("value", "")) if isinstance(entry, dict) else str(entry)

    # Try numeric range first
    try:
        numeric = float(value.replace(",", "").strip())
        if rule.min_value is not None and numeric < rule.min_value:
            return ValidationViolation(
                rule_id=rule.rule_id,
                category=rule.category,
                severity=rule.severity,
                field_key=rule.field_key,
                raw_value=value,
                message=_render_message(
                    rule.message_template, field_key=rule.field_key, value=value
                ),
                is_overridable=_is_overridable(rule.severity),
            )
        if rule.max_value is not None and numeric > rule.max_value:
            return ValidationViolation(
                rule_id=rule.rule_id,
                category=rule.category,
                severity=rule.severity,
                field_key=rule.field_key,
                raw_value=value,
                message=_render_message(
                    rule.message_template, field_key=rule.field_key, value=value
                ),
                is_overridable=_is_overridable(rule.severity),
            )
    except (ValueError, TypeError):
        pass

    # Check allow_future_dates for date-like values
    if not rule.allow_future_dates:
        for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
            try:
                parsed = datetime.strptime(value.strip(), fmt).date()
                if parsed > date.today():
                    return ValidationViolation(
                        rule_id=rule.rule_id,
                        category=rule.category,
                        severity=rule.severity,
                        field_key=rule.field_key,
                        raw_value=value,
                        message=_render_message(
                            rule.message_template,
                            field_key=rule.field_key,
                            value=value,
                        ),
                        is_overridable=_is_overridable(rule.severity),
                    )
                break
            except ValueError:
                continue

    return None


# ── 4. Cross-field ───────────────────────────────────────────────────────────


@trace
def validate_cross_field(
    rule: CrossFieldRule, fields: dict
) -> Optional[ValidationViolation]:
    """Evaluate cross-field expression using restricted eval.

    Fields dict values are extracted and made available as local
    variables.  Only SAFE_BUILTINS are allowed — no __builtins__.
    """
    local_vars: dict = {}
    for key, entry in fields.items():
        raw = entry.get("value", "") if isinstance(entry, dict) else str(entry)
        try:
            local_vars[key] = float(str(raw).replace(",", "").strip())
        except (ValueError, TypeError):
            local_vars[key] = raw

    safe_globals = {"__builtins__": {}}
    safe_globals.update(SAFE_BUILTINS)

    try:
        result = eval(rule.expression, safe_globals, local_vars)  # noqa: S307
    except Exception as exc:
        return ValidationViolation(
            rule_id=rule.rule_id,
            category=rule.category,
            severity=rule.severity,
            message=_render_message(
                rule.message_template, value=f"expression error: {exc}"
            ),
            is_overridable=_is_overridable(rule.severity),
        )

    # If result is a bool, False means violation
    if isinstance(result, bool):
        if not result:
            return ValidationViolation(
                rule_id=rule.rule_id,
                category=rule.category,
                severity=rule.severity,
                message=_render_message(rule.message_template),
                is_overridable=_is_overridable(rule.severity),
            )
        return None

    # If result is numeric, check tolerance (e.g. abs(total - subtotal - tax))
    try:
        if abs(float(result)) > rule.tolerance:
            return ValidationViolation(
                rule_id=rule.rule_id,
                category=rule.category,
                severity=rule.severity,
                message=_render_message(
                    rule.message_template, value=str(result)
                ),
                is_overridable=_is_overridable(rule.severity),
            )
    except (ValueError, TypeError):
        pass

    return None


# ── 5. Referential ───────────────────────────────────────────────────────────


@trace
def validate_referential(
    rule: ReferentialRule,
    fields: dict,
    hook_registry: object,
) -> Optional[ValidationViolation]:
    """Call an integration hook to verify a field value exists externally."""
    entry = fields.get(rule.field_key)
    if entry is None:
        return None
    value = str(entry.get("value", "")) if isinstance(entry, dict) else str(entry)

    if not hook_registry.call_hook(rule.integration_hook, value):
        return ValidationViolation(
            rule_id=rule.rule_id,
            category=rule.category,
            severity=rule.severity,
            field_key=rule.field_key,
            raw_value=value,
            message=_render_message(
                rule.message_template, field_key=rule.field_key, value=value
            ),
            is_overridable=_is_overridable(rule.severity),
        )
    return None


# ── 6. Confidence floor ─────────────────────────────────────────────────────


@trace
def validate_confidence_floor(
    rule: ConfidenceFloorRule,
    fields: dict,
    schema: object,
) -> Optional[ValidationViolation]:
    """Compare field confidence against the schema-defined threshold."""
    entry = fields.get(rule.field_key)
    if entry is None:
        return None

    confidence = float(entry.get("confidence", 0.0)) if isinstance(entry, dict) else 0.0

    # Look up threshold from canonical schema
    fmap = schema.field_map()
    cf = fmap.get(rule.field_key)
    threshold = cf.confidence_threshold if cf else 0.75

    if confidence < threshold:
        return ValidationViolation(
            rule_id=rule.rule_id,
            category=rule.category,
            severity=rule.severity,
            field_key=rule.field_key,
            confidence=confidence,
            raw_value=str(entry.get("value", "")) if isinstance(entry, dict) else None,
            message=_render_message(
                rule.message_template,
                field_key=rule.field_key,
                value=str(confidence),
                threshold=str(threshold),
            ),
            is_overridable=_is_overridable(rule.severity),
        )
    return None


# ── 7. Business ──────────────────────────────────────────────────────────────


@trace
def validate_business(
    rule: BusinessRule, fields: dict
) -> Optional[ValidationViolation]:
    """Check allowed_values list or evaluate a custom business expression."""
    entry = fields.get(rule.field_key)
    if entry is None:
        return None
    value = str(entry.get("value", "")) if isinstance(entry, dict) else str(entry)

    # Allowed-values check
    if rule.allowed_values and value not in rule.allowed_values:
        return ValidationViolation(
            rule_id=rule.rule_id,
            category=rule.category,
            severity=rule.severity,
            field_key=rule.field_key,
            raw_value=value,
            message=_render_message(
                rule.message_template, field_key=rule.field_key, value=value
            ),
            is_overridable=_is_overridable(rule.severity),
        )

    # Custom expression (uses same safety sandbox as cross-field)
    if rule.custom_expression:
        local_vars: dict = {}
        for key, ent in fields.items():
            raw = ent.get("value", "") if isinstance(ent, dict) else str(ent)
            try:
                local_vars[key] = float(str(raw).replace(",", "").strip())
            except (ValueError, TypeError):
                local_vars[key] = raw

        safe_globals = {"__builtins__": {}}
        safe_globals.update(SAFE_BUILTINS)

        try:
            result = eval(rule.custom_expression, safe_globals, local_vars)  # noqa: S307
        except Exception as exc:
            return ValidationViolation(
                rule_id=rule.rule_id,
                category=rule.category,
                severity=rule.severity,
                field_key=rule.field_key,
                raw_value=value,
                message=_render_message(
                    rule.message_template,
                    field_key=rule.field_key,
                    value=f"expression error: {exc}",
                ),
                is_overridable=_is_overridable(rule.severity),
            )

        if isinstance(result, bool) and not result:
            return ValidationViolation(
                rule_id=rule.rule_id,
                category=rule.category,
                severity=rule.severity,
                field_key=rule.field_key,
                raw_value=value,
                message=_render_message(
                    rule.message_template, field_key=rule.field_key, value=value
                ),
                is_overridable=_is_overridable(rule.severity),
            )

    return None
