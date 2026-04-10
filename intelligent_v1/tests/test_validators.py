"""
test_validators.py — Unit tests for individual validator functions.

Tests each of the seven rule categories with passing and failing inputs.
"""

import pytest

from intelligent_v1.validation.validation_models import (
    BusinessRule,
    ConfidenceFloorRule,
    CrossFieldRule,
    FormatRule,
    PresenceRule,
    RangeRule,
    ReferentialRule,
    RuleSeverity,
)
from intelligent_v1.validation.validators import (
    validate_business,
    validate_confidence_floor,
    validate_cross_field,
    validate_format,
    validate_presence,
    validate_range,
    validate_referential,
)
from intelligent_v1.validation.rule_registry import IntegrationHookRegistry
from intelligent_v1.schema import CanonicalSchema, CanonicalField


# ── Presence ─────────────────────────────────────────────────────────────────


class TestPresence:
    def _rule(self):
        return PresenceRule(
            rule_id="pres-1",
            field_key="invoice_number",
            message_template="'{field_key}' is required.",
        )

    def test_present_field_passes(self, sample_fields):
        result = validate_presence(self._rule(), sample_fields)
        assert result is None

    def test_missing_field_fails(self):
        result = validate_presence(self._rule(), {})
        assert result is not None
        assert result.rule_id == "pres-1"
        assert result.severity == RuleSeverity.HARD_FAIL
        assert not result.is_overridable

    def test_empty_string_fails(self):
        fields = {"invoice_number": {"value": "", "confidence": 0.9}}
        result = validate_presence(self._rule(), fields)
        assert result is not None

    def test_whitespace_only_fails(self):
        fields = {"invoice_number": {"value": "   ", "confidence": 0.9}}
        result = validate_presence(self._rule(), fields)
        assert result is not None


# ── Format ───────────────────────────────────────────────────────────────────


class TestFormat:
    def test_iso8601_valid(self):
        rule = FormatRule(
            rule_id="fmt-1", field_key="issue_date", format_type="iso8601",
            message_template="Bad date: {value}",
        )
        fields = {"issue_date": {"value": "2025-03-15", "confidence": 0.9}}
        assert validate_format(rule, fields) is None

    def test_iso8601_invalid(self):
        rule = FormatRule(
            rule_id="fmt-1", field_key="issue_date", format_type="iso8601",
            message_template="Bad date: {value}",
        )
        fields = {"issue_date": {"value": "March 15, 2025", "confidence": 0.9}}
        result = validate_format(rule, fields)
        assert result is not None
        assert "March 15" in result.message

    def test_numeric_valid(self):
        rule = FormatRule(
            rule_id="fmt-2", field_key="total_amount", format_type="numeric",
            message_template="{value} not numeric",
        )
        fields = {"total_amount": {"value": "1,500.00", "confidence": 0.9}}
        assert validate_format(rule, fields) is None

    def test_numeric_invalid(self):
        rule = FormatRule(
            rule_id="fmt-2", field_key="total_amount", format_type="numeric",
            message_template="{value} not numeric",
        )
        fields = {"total_amount": {"value": "fifteen hundred", "confidence": 0.9}}
        assert validate_format(rule, fields) is not None

    def test_email_valid(self):
        rule = FormatRule(
            rule_id="fmt-3", field_key="email", format_type="email",
            message_template="Bad email",
        )
        fields = {"email": {"value": "user@example.com", "confidence": 0.9}}
        assert validate_format(rule, fields) is None

    def test_email_invalid(self):
        rule = FormatRule(
            rule_id="fmt-3", field_key="email", format_type="email",
            message_template="Bad email",
        )
        fields = {"email": {"value": "not-an-email", "confidence": 0.9}}
        assert validate_format(rule, fields) is not None

    def test_regex_valid(self):
        rule = FormatRule(
            rule_id="fmt-4", field_key="invoice_number", format_type="regex",
            regex_pattern=r"^INV-\d+.*$", message_template="Bad format",
        )
        fields = {"invoice_number": {"value": "INV-2024-001", "confidence": 0.9}}
        assert validate_format(rule, fields) is None

    def test_regex_invalid(self):
        rule = FormatRule(
            rule_id="fmt-4", field_key="invoice_number", format_type="regex",
            regex_pattern=r"^INV-\d+$", message_template="Bad format",
        )
        fields = {"invoice_number": {"value": "WRONG", "confidence": 0.9}}
        assert validate_format(rule, fields) is not None

    def test_missing_field_passes(self):
        rule = FormatRule(
            rule_id="fmt-5", field_key="nonexistent", format_type="numeric",
            message_template="msg",
        )
        assert validate_format(rule, {}) is None


# ── Range ────────────────────────────────────────────────────────────────────


class TestRange:
    def test_in_range(self):
        rule = RangeRule(
            rule_id="rng-1", field_key="total_amount",
            min_value=0, max_value=100000,
            message_template="Out of range: {value}",
        )
        fields = {"total_amount": {"value": "1500.00", "confidence": 0.9}}
        assert validate_range(rule, fields) is None

    def test_below_min(self):
        rule = RangeRule(
            rule_id="rng-1", field_key="total_amount",
            min_value=0, max_value=100000,
            message_template="Out of range: {value}",
        )
        fields = {"total_amount": {"value": "-50", "confidence": 0.9}}
        result = validate_range(rule, fields)
        assert result is not None

    def test_above_max(self):
        rule = RangeRule(
            rule_id="rng-1", field_key="total_amount",
            min_value=0, max_value=1000,
            message_template="Out of range: {value}",
        )
        fields = {"total_amount": {"value": "5000", "confidence": 0.9}}
        assert validate_range(rule, fields) is not None

    def test_future_date_blocked(self):
        rule = RangeRule(
            rule_id="rng-2", field_key="issue_date",
            allow_future_dates=False, severity=RuleSeverity.WARNING,
            message_template="Future date: {value}",
        )
        fields = {"issue_date": {"value": "2099-12-31", "confidence": 0.9}}
        result = validate_range(rule, fields)
        assert result is not None

    def test_past_date_allowed(self):
        rule = RangeRule(
            rule_id="rng-2", field_key="issue_date",
            allow_future_dates=False, severity=RuleSeverity.WARNING,
            message_template="Future date: {value}",
        )
        fields = {"issue_date": {"value": "2020-01-01", "confidence": 0.9}}
        assert validate_range(rule, fields) is None


# ── Cross-field ──────────────────────────────────────────────────────────────


class TestCrossField:
    def test_matching_totals(self):
        rule = CrossFieldRule(
            rule_id="xf-1",
            expression="abs(total_amount - line_item_total) <= 0.01",
            message_template="Totals mismatch",
        )
        fields = {
            "total_amount": {"value": "1500.00", "confidence": 0.9},
            "line_item_total": {"value": "1500.00", "confidence": 0.9},
        }
        assert validate_cross_field(rule, fields) is None

    def test_mismatched_totals(self):
        rule = CrossFieldRule(
            rule_id="xf-1",
            expression="abs(total_amount - line_item_total) <= 0.01",
            message_template="Totals mismatch",
        )
        fields = {
            "total_amount": {"value": "1500.00", "confidence": 0.9},
            "line_item_total": {"value": "1400.00", "confidence": 0.9},
        }
        result = validate_cross_field(rule, fields)
        assert result is not None

    def test_expression_error_returns_violation(self):
        rule = CrossFieldRule(
            rule_id="xf-2",
            expression="nonexistent_field > 0",
            message_template="Expression failed: {value}",
        )
        result = validate_cross_field(rule, {})
        assert result is not None

    def test_safe_builtins_only(self):
        """Verify that dangerous builtins are not available."""
        rule = CrossFieldRule(
            rule_id="xf-3",
            expression="__import__('os').listdir('.')",
            message_template="Should fail safely",
        )
        result = validate_cross_field(rule, {})
        assert result is not None  # expression error


# ── Referential ──────────────────────────────────────────────────────────────


class TestReferential:
    def test_hook_passes(self, hook_reg):
        rule = ReferentialRule(
            rule_id="ref-1", field_key="po_number",
            integration_hook="po_lookup",
            message_template="PO '{value}' not found",
        )
        fields = {"po_number": {"value": "PO-123", "confidence": 0.9}}
        assert validate_referential(rule, fields, hook_reg) is None

    def test_hook_fails(self):
        reg = IntegrationHookRegistry()
        reg.register_hook("po_lookup", lambda v: False)
        rule = ReferentialRule(
            rule_id="ref-1", field_key="po_number",
            integration_hook="po_lookup",
            message_template="PO '{value}' not found",
        )
        fields = {"po_number": {"value": "BAD-PO", "confidence": 0.9}}
        result = validate_referential(rule, fields, reg)
        assert result is not None
        assert result.severity == RuleSeverity.SOFT_FAIL

    def test_unknown_hook_passes(self):
        reg = IntegrationHookRegistry()
        rule = ReferentialRule(
            rule_id="ref-2", field_key="po_number",
            integration_hook="nonexistent_hook",
            message_template="msg",
        )
        fields = {"po_number": {"value": "X", "confidence": 0.9}}
        assert validate_referential(rule, fields, reg) is None


# ── Confidence floor ─────────────────────────────────────────────────────────


class TestConfidenceFloor:
    def test_above_threshold(self, sample_schema):
        rule = ConfidenceFloorRule(
            rule_id="conf-1", field_key="invoice_number",
            message_template="Low confidence: {value} < {threshold}",
        )
        fields = {"invoice_number": {"value": "INV-001", "confidence": 0.95}}
        assert validate_confidence_floor(rule, fields, sample_schema) is None

    def test_below_threshold(self, sample_schema):
        rule = ConfidenceFloorRule(
            rule_id="conf-1", field_key="invoice_number",
            message_template="Low confidence: {value} < {threshold}",
        )
        fields = {"invoice_number": {"value": "INV-001", "confidence": 0.50}}
        result = validate_confidence_floor(rule, fields, sample_schema)
        assert result is not None
        assert result.confidence == 0.50
        assert result.is_overridable  # SOFT_FAIL

    def test_missing_field_passes(self, sample_schema):
        rule = ConfidenceFloorRule(
            rule_id="conf-2", field_key="nonexistent",
            message_template="msg",
        )
        assert validate_confidence_floor(rule, {}, sample_schema) is None


# ── Business ─────────────────────────────────────────────────────────────────


class TestBusiness:
    def test_allowed_value(self):
        rule = BusinessRule(
            rule_id="biz-1", field_key="currency",
            allowed_values=["USD", "EUR", "GBP"],
            message_template="'{value}' not allowed",
        )
        fields = {"currency": {"value": "USD", "confidence": 0.9}}
        assert validate_business(rule, fields) is None

    def test_disallowed_value(self):
        rule = BusinessRule(
            rule_id="biz-1", field_key="currency",
            allowed_values=["USD", "EUR", "GBP"],
            message_template="'{value}' not allowed",
        )
        fields = {"currency": {"value": "XYZ", "confidence": 0.9}}
        result = validate_business(rule, fields)
        assert result is not None
        assert not result.is_overridable  # HARD_FAIL

    def test_custom_expression_passes(self):
        rule = BusinessRule(
            rule_id="biz-2", field_key="total_amount",
            allowed_values=[], custom_expression="total_amount > 0",
            message_template="Must be positive",
        )
        fields = {"total_amount": {"value": "100", "confidence": 0.9}}
        assert validate_business(rule, fields) is None

    def test_custom_expression_fails(self):
        rule = BusinessRule(
            rule_id="biz-2", field_key="total_amount",
            allowed_values=[], custom_expression="total_amount > 0",
            message_template="Must be positive",
        )
        fields = {"total_amount": {"value": "-10", "confidence": 0.9}}
        result = validate_business(rule, fields)
        assert result is not None

    def test_missing_field_passes(self):
        rule = BusinessRule(
            rule_id="biz-3", field_key="missing",
            allowed_values=["A"], message_template="msg",
        )
        assert validate_business(rule, {}) is None
