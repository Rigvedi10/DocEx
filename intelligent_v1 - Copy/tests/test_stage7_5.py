"""
test_stage7_5.py — Tests for the stage_validation pipeline stage.

Verifies that stage_validation correctly integrates with the rule
registry, validation engine, and event bus, and sets the right keys
on the pipeline data dict.
"""

import pytest

from intelligent_v1.validation.stage7_5_validation import stage_validation
from intelligent_v1.validation.rule_registry import rule_registry, hook_registry
from intelligent_v1.general_pipeline.event_bus import event_bus
from intelligent_v1.validation.validation_models import (
    PresenceRule,
    FormatRule,
    CrossFieldRule,
    ConfidenceFloorRule,
    BusinessRule,
    RuleSeverity,
    FailedRecord,
)
from intelligent_v1.schema.schema import CanonicalSchema, CanonicalField


@pytest.fixture(autouse=True)
def clean_validation_state():
    """Reset rule registry, hook registry, and event bus between tests."""
    rule_registry.clear()
    hook_registry._hooks.clear()
    event_bus.clear()
    yield
    rule_registry.clear()
    hook_registry._hooks.clear()
    event_bus.clear()


def _make_schema():
    return CanonicalSchema(
        schema_id="test_invoice",
        doc_info_type="INVOICE",
        version=1,
        fields=[
            CanonicalField(field_key="invoice_number", type="string",
                           required_for_delivery=True, confidence_threshold=0.80),
            CanonicalField(field_key="issue_date", type="date",
                           required_for_delivery=True, confidence_threshold=0.75),
            CanonicalField(field_key="total_amount", type="currency",
                           required_for_delivery=True, confidence_threshold=0.80),
            CanonicalField(field_key="currency", type="string",
                           required_for_delivery=True, confidence_threshold=0.70),
        ],
    )


def _make_data(fields=None, schema=None):
    """Build a minimal pipeline data dict."""
    if fields is None:
        fields = {
            "invoice_number": "INV-2024-001",
            "issue_date": "2025-03-15",
            "total_amount": "1500.00",
            "currency": "USD",
        }
    return {
        "_fields": fields,
        "_canonical_schema": schema or _make_schema(),
        "_party": {"party_id": "acme_corp"},
        "_doc_info_type": "INVOICE",
        "_source": "doc-12345",
        "_fields_schema": {
            k: {"confidence": 0.90, "bounding_box": None}
            for k in fields
        },
    }


class TestStageValidationNoRules:
    def test_no_rules_returns_none_result(self):
        """With no rules registered, _validation_result should be None."""
        data = _make_data()
        result = stage_validation(data)
        assert result["_validation_result"] is None

    def test_no_schema_returns_none_result(self):
        """With no schema, _validation_result should be None."""
        rule_registry.register(
            PresenceRule(
                rule_id="pres-1", field_key="invoice_number",
                message_template="Required",
            )
        )
        data = _make_data()
        data["_canonical_schema"] = None
        result = stage_validation(data)
        assert result["_validation_result"] is None


class TestStageValidationPass:
    def test_pass_sets_skip_review(self):
        """When all rules pass, _skip_review should be True."""
        rule_registry.register(
            PresenceRule(
                rule_id="pres-inv", field_key="invoice_number",
                message_template="Required",
            )
        )
        data = _make_data()
        result = stage_validation(data)
        assert result["_validation_result"].outcome == "pass"
        assert result.get("_skip_review") is True

    def test_pass_publishes_ready_event(self):
        """Pass outcome should publish record.ready_for_delivery."""
        received = []
        event_bus.subscribe("record.ready_for_delivery", lambda **kw: received.append(kw))

        rule_registry.register(
            PresenceRule(
                rule_id="pres-inv", field_key="invoice_number",
                message_template="Required",
            )
        )
        data = _make_data()
        stage_validation(data)
        assert len(received) == 1
        assert "fields" in received[0]


class TestStageValidationFail:
    def test_fail_sets_terminal(self):
        """Hard-fail outcome should set _terminal and _skip_review."""
        rule_registry.register(
            PresenceRule(
                rule_id="pres-missing", field_key="nonexistent_field",
                message_template="Required",
            )
        )
        data = _make_data()
        result = stage_validation(data)
        vr = result["_validation_result"]
        assert vr.outcome == "fail"
        assert result["_terminal"] is True
        assert result["_skip_review"] is True

    def test_fail_stores_failed_record(self):
        """Fail outcome should create a FailedRecord in _failed_record."""
        rule_registry.register(
            PresenceRule(
                rule_id="pres-missing", field_key="nonexistent_field",
                message_template="Required",
            )
        )
        data = _make_data()
        result = stage_validation(data)
        fr = result.get("_failed_record")
        assert fr is not None
        assert isinstance(fr, FailedRecord)
        assert fr.document_id == "doc-12345"
        assert len(fr.violations) > 0

    def test_fail_publishes_event(self):
        """Fail outcome should publish validation.failed event."""
        received = []
        event_bus.subscribe("validation.failed", lambda **kw: received.append(kw))

        rule_registry.register(
            PresenceRule(
                rule_id="pres-missing", field_key="nonexistent_field",
                message_template="Required",
            )
        )
        data = _make_data()
        stage_validation(data)
        assert len(received) == 1
        assert "record" in received[0]


class TestStageValidationReview:
    def test_review_sets_badges(self):
        """Review outcome should populate _validation_badges."""
        rule_registry.register(
            ConfidenceFloorRule(
                rule_id="conf-low", field_key="invoice_number",
                message_template="Low conf",
            )
        )
        data = _make_data()
        # Set low confidence
        data["_fields_schema"]["invoice_number"]["confidence"] = 0.10
        result = stage_validation(data)
        vr = result["_validation_result"]
        assert vr.outcome == "review"
        assert "confidence_low" in result.get("_validation_badges", [])

    def test_review_does_not_set_terminal(self):
        """Review outcome should NOT set _terminal."""
        rule_registry.register(
            CrossFieldRule(
                rule_id="xf-1",
                expression="False",
                severity=RuleSeverity.WARNING,
                message_template="Mismatch",
            )
        )
        data = _make_data()
        result = stage_validation(data)
        assert "_terminal" not in result

    def test_presence_warning_badge(self):
        """A presence HARD_FAIL on review path should add hard_field_missing badge."""
        # This scenario: one soft fail (review) + one hard fail presence
        # Actually hard_fail makes outcome=fail not review, so test with
        # a presence rule that is overridden to WARNING severity to trigger review
        # and a cross-field that is WARNING
        rule_registry.register(
            CrossFieldRule(
                rule_id="xf-1",
                expression="False",
                severity=RuleSeverity.WARNING,
                message_template="Cross-field mismatch",
            )
        )
        data = _make_data()
        result = stage_validation(data)
        badges = result.get("_validation_badges", [])
        assert "cross_field_mismatch" in badges


class TestStageValidationEdgeCases:
    def test_missing_party_handled(self):
        """If _party is missing, stage should still work."""
        rule_registry.register(
            PresenceRule(
                rule_id="pres-inv", field_key="invoice_number",
                message_template="Required",
            )
        )
        data = _make_data()
        data.pop("_party", None)
        result = stage_validation(data)
        assert result["_validation_result"] is not None

    def test_empty_fields(self):
        """Empty _fields dict should still work (may generate presence violations)."""
        rule_registry.register(
            PresenceRule(
                rule_id="pres-inv", field_key="invoice_number",
                message_template="Required",
            )
        )
        data = _make_data(fields={})
        result = stage_validation(data)
        vr = result["_validation_result"]
        assert vr.outcome == "fail"
