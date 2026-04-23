"""
stage7_5_validation.py — Pipeline stage 7.5: Validation.

Runs between the LLM extraction stage (7) and the human review stage (8).
Reads from and writes to the orchestrator's data dict using underscore-
prefixed keys (_fields, _canonical_schema, etc.).

Outcome routing:
  - "fail"   → sets _terminal, _skip_review, stores FailedRecord, publishes event
  - "review" → annotates _validation_badges for the review UI
  - "pass"   → sets _skip_review, publishes record.ready_for_delivery
"""

from __future__ import annotations

from datetime import datetime

from ..general_pipeline.event_bus import event_bus
from .rule_registry import hook_registry, rule_registry
from .validation_engine import validate_record
from .validation_models import FailedRecord, RuleSeverity
from ..logger.trace import trace


@trace
def stage_validation(data: dict) -> dict:
    """Stage 7.5: Validation — runs between LLM (7) and review (8)."""
    fields = data.get("_fields", {})
    schema = data.get("_canonical_schema")
    party_id = data.get("_party", {}).get("party_id") if isinstance(data.get("_party"), dict) else None
    doc_type = data.get("_doc_info_type", "")

    rules = rule_registry.get_applicable_rules(
        document_type=doc_type, party_id=party_id
    )

    if not rules or not schema:
        data["_validation_result"] = None
        return data

    # Build fields dict with confidence for validators
    fields_with_conf: dict = {}
    fs = data.get("_fields_schema", {})
    for k, v in fields.items():
        info = fs.get(k, {})
        fields_with_conf[k] = {
            "value": str(v),
            "confidence": info.get("confidence", 0.5),
            "bounding_box": info.get("bounding_box"),
        }

    result = validate_record(fields_with_conf, schema, rules, hook_registry)
    data["_validation_result"] = result

    if result.outcome == "fail":
        data["_terminal"] = True
        data["_skip_review"] = True
        fr = FailedRecord(
            document_id=data.get("_source", "unknown"),
            party_id=party_id,
            violations=result.violations,
            extracted_fields=fields,
            timestamp=datetime.now().isoformat(),
        )
        data["_failed_record"] = fr
        event_bus.publish("validation.failed", record=fr)

    elif result.outcome == "review":
        badges: list[str] = []
        for v in result.violations:
            if v.category == "presence" and v.severity == RuleSeverity.HARD_FAIL:
                badges.append("hard_field_missing")
            if v.category == "confidence_floor":
                badges.append("confidence_low")
            if v.category == "cross_field":
                badges.append("cross_field_mismatch")
        data["_validation_badges"] = list(set(badges))

    elif result.outcome == "pass":
        data["_skip_review"] = True
        event_bus.publish("record.ready_for_delivery", fields=fields)

    return data
