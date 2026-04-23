"""
validation_models.py — Pydantic v2 models for the validation subsystem.

Defines rule types, violation records, and aggregated validation results.
All seven rule categories are represented as concrete subclasses of
ValidationRule (plain inheritance, not a discriminated union).
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field
from ..logger.trace import trace


# ── Enums ────────────────────────────────────────────────────────────────────


class RuleSeverity(str, Enum):
    HARD_FAIL = "hard_fail"
    WARNING = "warning"
    SOFT_FAIL = "soft_fail"


# ── Scope & base rule ────────────────────────────────────────────────────────


class RuleScope(BaseModel):
    """Controls which documents / parties / customers a rule applies to.

    An empty list means "match all" for that dimension.
    """

    document_types: list[str] = Field(default_factory=list)
    party_ids: list[str] = Field(default_factory=list)
    customer_ids: list[str] = Field(default_factory=list)


class ValidationRule(BaseModel):
    """Base validation rule.  Subclassed per category."""

    rule_id: str
    category: str  # "presence"|"format"|"range"|"cross_field"|"referential"|"confidence_floor"|"business"
    severity: RuleSeverity
    scope: RuleScope = Field(default_factory=RuleScope)
    message_template: str  # may reference {field_key}, {value}, {threshold}


# ── Concrete rule subclasses ─────────────────────────────────────────────────


class PresenceRule(ValidationRule):
    category: str = "presence"
    severity: RuleSeverity = RuleSeverity.HARD_FAIL
    field_key: str


class FormatRule(ValidationRule):
    category: str = "format"
    severity: RuleSeverity = RuleSeverity.HARD_FAIL
    field_key: str
    format_type: str  # "iso8601"|"numeric"|"email"|"regex"
    regex_pattern: Optional[str] = None


class RangeRule(ValidationRule):
    category: str = "range"
    severity: RuleSeverity = RuleSeverity.HARD_FAIL
    field_key: str
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allow_future_dates: bool = True


class CrossFieldRule(ValidationRule):
    category: str = "cross_field"
    severity: RuleSeverity = RuleSeverity.WARNING
    expression: str  # e.g. "total == subtotal + tax"
    tolerance: float = 0.0


class ReferentialRule(ValidationRule):
    category: str = "referential"
    severity: RuleSeverity = RuleSeverity.SOFT_FAIL
    field_key: str
    integration_hook: str  # name of hook in IntegrationHookRegistry


class ConfidenceFloorRule(ValidationRule):
    category: str = "confidence_floor"
    severity: RuleSeverity = RuleSeverity.SOFT_FAIL
    field_key: str  # threshold read from canonical schema at runtime


class BusinessRule(ValidationRule):
    category: str = "business"
    severity: RuleSeverity = RuleSeverity.HARD_FAIL
    field_key: str
    allowed_values: list[str] = Field(default_factory=list)
    custom_expression: Optional[str] = None


# ── Results ──────────────────────────────────────────────────────────────────


class ValidationViolation(BaseModel):
    """A single rule violation detected during validation."""

    rule_id: str
    category: str
    severity: RuleSeverity
    field_key: Optional[str] = None
    raw_value: Optional[str] = None
    confidence: Optional[float] = None
    message: str
    is_overridable: bool  # False for HARD_FAIL, True otherwise


class ValidationResult(BaseModel):
    """Aggregated outcome of running all applicable rules on a record."""

    outcome: str  # "pass"|"review"|"fail"
    violations: list[ValidationViolation] = Field(default_factory=list)
    hard_fail_count: int = 0
    warning_count: int = 0
    requires_review: bool = False
    delivery_blocked: bool = False


class FailedRecord(BaseModel):
    """Snapshot of a record that failed validation, stored for audit/retry."""

    document_id: str
    party_id: Optional[str] = None
    violations: list[ValidationViolation] = Field(default_factory=list)
    extracted_fields: dict = Field(default_factory=dict)
    timestamp: str = ""  # ISO format
    override: Optional[dict] = None  # set when overridden
