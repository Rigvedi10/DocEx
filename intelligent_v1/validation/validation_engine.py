"""
validation_engine.py — Core validation orchestrator.

Dispatches each rule to the appropriate validator function and
aggregates violations into a single ValidationResult.

ZERO FastAPI imports — this module is a pure logic layer.
"""

from __future__ import annotations

import logging
from typing import Any

from .validation_models import (
    RuleSeverity,
    ValidationResult,
    ValidationRule,
    ValidationViolation,
)
from .validators import (
    validate_business,
    validate_confidence_floor,
    validate_cross_field,
    validate_format,
    validate_presence,
    validate_range,
    validate_referential,
)
from ..logger.trace import trace

logger = logging.getLogger(__name__)

# Dispatcher table: category string -> validator function signature type.
# Some validators need extra args (hook_registry, schema); the engine
# passes them when available.

_CATEGORY_DISPATCHER = {
    "presence": "presence",
    "format": "format",
    "range": "range",
    "cross_field": "cross_field",
    "referential": "referential",
    "confidence_floor": "confidence_floor",
    "business": "business",
}


@trace
def validate_record(
    fields: dict[str, Any],
    schema: Any,
    rules: list[ValidationRule],
    hook_registry: Any,
) -> ValidationResult:
    """Run all *rules* against *fields* and return an aggregated result.

    Parameters
    ----------
    fields:
        Dict of ``{field_key: {"value": str, "confidence": float, ...}}``.
    schema:
        A CanonicalSchema instance (used by confidence_floor rules).
    rules:
        List of ValidationRule subclass instances to evaluate.
    hook_registry:
        An IntegrationHookRegistry for referential lookups.

    Returns
    -------
    ValidationResult with outcome "pass", "review", or "fail".
    """
    violations: list[ValidationViolation] = []

    for rule in rules:
        try:
            violation = _dispatch(rule, fields, schema, hook_registry)
            if violation is not None:
                violations.append(violation)
        except Exception as exc:
            logger.exception("Unexpected error evaluating rule %s", rule.rule_id)
            violations.append(
                ValidationViolation(
                    rule_id=rule.rule_id,
                    category="internal_error",
                    severity=RuleSeverity.WARNING,
                    message=f"Rule error: {exc}",
                    is_overridable=True,
                )
            )

    hard = sum(1 for v in violations if v.severity == RuleSeverity.HARD_FAIL)
    warn = sum(1 for v in violations if v.severity == RuleSeverity.WARNING)

    if hard > 0:
        outcome, blocked, review = "fail", True, False
    elif any(
        v.severity in (RuleSeverity.SOFT_FAIL, RuleSeverity.WARNING)
        for v in violations
    ):
        outcome, blocked, review = "review", False, True
    else:
        outcome, blocked, review = "pass", False, False

    return ValidationResult(
        outcome=outcome,
        violations=violations,
        hard_fail_count=hard,
        warning_count=warn,
        requires_review=review,
        delivery_blocked=blocked,
    )


@trace
def _dispatch(
    rule: ValidationRule,
    fields: dict,
    schema: Any,
    hook_registry: Any,
) -> ValidationViolation | None:
    """Route a single rule to the correct validator function."""
    category = rule.category

    if category == "presence":
        return validate_presence(rule, fields)
    elif category == "format":
        return validate_format(rule, fields)
    elif category == "range":
        return validate_range(rule, fields)
    elif category == "cross_field":
        return validate_cross_field(rule, fields)
    elif category == "referential":
        return validate_referential(rule, fields, hook_registry)
    elif category == "confidence_floor":
        return validate_confidence_floor(rule, fields, schema)
    elif category == "business":
        return validate_business(rule, fields)
    else:
        logger.warning("Unknown rule category %r for rule %s", category, rule.rule_id)
        return None
