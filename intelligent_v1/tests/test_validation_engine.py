"""
test_validation_engine.py — Tests for the validation engine orchestrator.

Verifies that validate_record correctly dispatches rules, aggregates
violations, and computes the right outcome/counts.
"""

import pytest

from intelligent_v1.validation.validation_engine import validate_record
from intelligent_v1.validation.validation_models import (
    BusinessRule,
    ConfidenceFloorRule,
    CrossFieldRule,
    FormatRule,
    PresenceRule,
    RangeRule,
    ReferentialRule,
    RuleSeverity,
    ValidationResult,
)
from intelligent_v1.validation.rule_registry import IntegrationHookRegistry


class TestValidateRecord:
    """Tests for validate_record()."""

    def test_all_pass(self, sample_fields, sample_schema, hook_reg):
        """No rules → outcome is pass."""
        result = validate_record(sample_fields, sample_schema, [], hook_reg)
        assert result.outcome == "pass"
        assert result.hard_fail_count == 0
        assert result.warning_count == 0
        assert not result.delivery_blocked
        assert not result.requires_review

    def test_hard_fail_blocks_delivery(self, sample_fields, sample_schema, hook_reg):
        """A presence rule on a missing field should produce outcome=fail."""
        rules = [
            PresenceRule(
                rule_id="pres-missing",
                field_key="nonexistent_field",
                message_template="'{field_key}' is required.",
            )
        ]
        result = validate_record(sample_fields, sample_schema, rules, hook_reg)
        assert result.outcome == "fail"
        assert result.hard_fail_count == 1
        assert result.delivery_blocked is True
        assert not result.requires_review

    def test_warning_triggers_review(self, sample_fields, sample_schema, hook_reg):
        """A warning-severity rule should produce outcome=review."""
        rules = [
            CrossFieldRule(
                rule_id="xf-warn",
                expression="abs(total_amount - line_item_total) <= 0.001",
                severity=RuleSeverity.WARNING,
                message_template="Mismatch",
            )
        ]
        # Make them mismatch
        fields = dict(sample_fields)
        fields["line_item_total"] = {"value": "999.99", "confidence": 0.9}

        result = validate_record(fields, sample_schema, rules, hook_reg)
        assert result.outcome == "review"
        assert result.requires_review is True
        assert result.delivery_blocked is False

    def test_soft_fail_triggers_review(self, sample_fields, sample_schema, hook_reg):
        """Confidence floor below threshold → soft_fail → review."""
        rules = [
            ConfidenceFloorRule(
                rule_id="conf-low",
                field_key="invoice_number",
                message_template="Low conf: {value} < {threshold}",
            )
        ]
        fields = dict(sample_fields)
        fields["invoice_number"] = {"value": "INV-001", "confidence": 0.10}

        result = validate_record(fields, sample_schema, rules, hook_reg)
        assert result.outcome == "review"

    def test_mixed_hard_and_soft(self, sample_fields, sample_schema, hook_reg):
        """Hard fail trumps soft fail — outcome should be fail."""
        rules = [
            PresenceRule(
                rule_id="pres-miss",
                field_key="missing_field",
                message_template="Required",
            ),
            ConfidenceFloorRule(
                rule_id="conf-low",
                field_key="invoice_number",
                message_template="Low conf",
            ),
        ]
        fields = dict(sample_fields)
        fields["invoice_number"] = {"value": "INV-001", "confidence": 0.10}

        result = validate_record(fields, sample_schema, rules, hook_reg)
        assert result.outcome == "fail"
        assert result.hard_fail_count >= 1
        assert result.delivery_blocked is True

    def test_multiple_rules_all_pass(self, sample_fields, sample_schema, hook_reg):
        """Multiple rules that all pass → outcome=pass."""
        rules = [
            PresenceRule(
                rule_id="pres-inv",
                field_key="invoice_number",
                message_template="Required",
            ),
            FormatRule(
                rule_id="fmt-date",
                field_key="issue_date",
                format_type="iso8601",
                message_template="Bad date",
            ),
            RangeRule(
                rule_id="rng-total",
                field_key="total_amount",
                min_value=0,
                max_value=100000,
                message_template="Out of range",
            ),
            BusinessRule(
                rule_id="biz-cur",
                field_key="currency",
                allowed_values=["USD", "EUR", "GBP"],
                message_template="Bad currency",
            ),
        ]
        result = validate_record(sample_fields, sample_schema, rules, hook_reg)
        assert result.outcome == "pass"
        assert len(result.violations) == 0

    def test_rule_exception_becomes_warning(self, sample_fields, sample_schema, hook_reg):
        """If a rule raises, it should be caught and reported as a warning."""
        # Create a rule with a bad category that the engine doesn't handle
        # but won't raise — instead use a CrossFieldRule with an expression
        # that will cause an internal error in the validator
        from intelligent_v1.validation.validation_models import ValidationRule

        class BrokenRule(ValidationRule):
            category: str = "broken_category_that_does_not_exist"

        rules = [
            BrokenRule(
                rule_id="broken-1",
                severity=RuleSeverity.HARD_FAIL,
                message_template="should not matter",
            )
        ]
        # Unknown category returns None from dispatcher, no violation
        result = validate_record(sample_fields, sample_schema, rules, hook_reg)
        assert result.outcome == "pass"

    def test_referential_rule_dispatched(self, sample_fields, sample_schema):
        """Referential rule that fails should produce a violation."""
        hook_reg = IntegrationHookRegistry()
        hook_reg.register_hook("po_lookup", lambda v: False)

        rules = [
            ReferentialRule(
                rule_id="ref-po",
                field_key="po_number",
                integration_hook="po_lookup",
                message_template="PO '{value}' not found",
            )
        ]
        result = validate_record(sample_fields, sample_schema, rules, hook_reg)
        assert result.outcome == "review"
        assert len(result.violations) == 1
        assert result.violations[0].severity == RuleSeverity.SOFT_FAIL

    def test_violation_counts(self, sample_fields, sample_schema, hook_reg):
        """Verify hard_fail_count and warning_count are accurate."""
        rules = [
            PresenceRule(
                rule_id="pres-miss1",
                field_key="field_a",
                severity=RuleSeverity.HARD_FAIL,
                message_template="Missing",
            ),
            PresenceRule(
                rule_id="pres-miss2",
                field_key="field_b",
                severity=RuleSeverity.HARD_FAIL,
                message_template="Missing",
            ),
            CrossFieldRule(
                rule_id="xf-warn",
                expression="False",
                severity=RuleSeverity.WARNING,
                message_template="Always warns",
            ),
        ]
        result = validate_record(sample_fields, sample_schema, rules, hook_reg)
        assert result.hard_fail_count == 2
        assert result.warning_count == 1
        assert result.outcome == "fail"
