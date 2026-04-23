"""
validation_api.py — FastAPI router for the validation subsystem.

Mounted at ``/api/validation``.  Provides CRUD for rules, a test
endpoint for ad-hoc validation, and access to failed-record storage.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from ..general_pipeline.event_bus import event_bus
from ..validation.rule_registry import hook_registry, rule_registry
from ..schema.schema import schema_store
from ..validation.validation_engine import validate_record
from ..validation.validation_models import (
    BusinessRule,
    ConfidenceFloorRule,
    CrossFieldRule,
    FailedRecord,
    FormatRule,
    PresenceRule,
    RangeRule,
    ReferentialRule,
    RuleSeverity,
    ValidationResult,
    ValidationRule,
)
from ..logger.trace import trace

router = APIRouter(prefix="/api/validation", tags=["validation"])

# ── In-memory failed-record store ────────────────────────────────────────────

_failed_records: list[FailedRecord] = []


@trace
def _on_validation_failed(record: FailedRecord, **_: object) -> None:
    """Event handler: append failed record to the module-level list."""
    _failed_records.append(record)


# Subscribe on module import so the handler is always active.
event_bus.subscribe("validation.failed", _on_validation_failed)


# ── Rule factory ─────────────────────────────────────────────────────────────

_CATEGORY_TO_CLASS: dict[str, type[ValidationRule]] = {
    "presence": PresenceRule,
    "format": FormatRule,
    "range": RangeRule,
    "cross_field": CrossFieldRule,
    "referential": ReferentialRule,
    "confidence_floor": ConfidenceFloorRule,
    "business": BusinessRule,
}


@trace
def _rule_from_dict(data: dict) -> ValidationRule:
    """Construct the correct ValidationRule subclass from a dict payload."""
    category = data.get("category", "")
    cls = _CATEGORY_TO_CLASS.get(category)
    if cls is None:
        raise ValueError(f"Unknown rule category: {category!r}")
    return cls(**data)


# ── Routes: rules ────────────────────────────────────────────────────────────


@router.get("/rules", response_model=list[dict])
@trace
def list_rules(
    document_type: Optional[str] = Query(None),
    party_id: Optional[str] = Query(None),
    customer_id: Optional[str] = Query(None),
) -> list[dict]:
    """Return rules matching optional scope filters."""
    rules = rule_registry.get_applicable_rules(
        document_type=document_type,
        party_id=party_id,
        customer_id=customer_id,
    )
    return [r.model_dump() for r in rules]


@router.post("/rules", response_model=dict, status_code=201)
@trace
def create_rule(body: dict) -> dict:
    """Register a new validation rule.

    The ``category`` field in the body determines which subclass is
    instantiated (presence, format, range, cross_field, referential,
    confidence_floor, business).
    """
    try:
        rule = _rule_from_dict(body)
    except (ValueError, Exception) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    rule_registry.register(rule)
    return rule.model_dump()


@router.delete("/rules/{rule_id}", status_code=200)
@trace
def delete_rule(rule_id: str) -> dict:
    """Remove a rule by id."""
    if not rule_registry.remove(rule_id):
        raise HTTPException(status_code=404, detail=f"Rule {rule_id!r} not found")
    return {"deleted": rule_id}


# ── Routes: test endpoint ────────────────────────────────────────────────────


@router.post("/test", response_model=ValidationResult)
@trace
def test_validation(body: dict) -> ValidationResult:
    """Run validation against provided fields without persisting anything.

    Body shape::

        {
            "fields": {"field_key": {"value": "...", "confidence": 0.9}},
            "document_type": "INVOICE",
            "party_id": "acme_corp"
        }
    """
    fields = body.get("fields", {})
    doc_type = body.get("document_type")
    party_id = body.get("party_id")

    rules = rule_registry.get_applicable_rules(
        document_type=doc_type, party_id=party_id
    )

    # Try to find a matching schema; fall back to a minimal one
    schema = None
    if doc_type:
        for s in schema_store.list_all():
            if s.doc_info_type == doc_type:
                schema = s
                break
    if schema is None:
        # Build a stub schema so confidence_floor rules can still run
        from ..schema.schema import CanonicalSchema

        schema = CanonicalSchema(schema_id="_test", doc_info_type=doc_type or "")

    return validate_record(fields, schema, rules, hook_registry)


# ── Routes: failed records ───────────────────────────────────────────────────


@router.get("/failed", response_model=list[dict])
@trace
def list_failed() -> list[dict]:
    """Return all failed validation records."""
    return [fr.model_dump() for fr in _failed_records]


@router.get("/failed/{document_id}", response_model=dict)
@trace
def get_failed(document_id: str) -> dict:
    """Return a single failed record by document_id."""
    for fr in _failed_records:
        if fr.document_id == document_id:
            return fr.model_dump()
    raise HTTPException(status_code=404, detail=f"No failed record for {document_id!r}")


@router.post("/failed/{document_id}/override", response_model=dict)
@trace
def override_failed(document_id: str, body: dict) -> dict:
    """Override a failed record if ALL its violations are overridable.

    Body shape::

        {"override_reason": "...", "reviewer_id": "..."}
    """
    target: Optional[FailedRecord] = None
    target_idx: Optional[int] = None
    for idx, fr in enumerate(_failed_records):
        if fr.document_id == document_id:
            target = fr
            target_idx = idx
            break

    if target is None:
        raise HTTPException(status_code=404, detail=f"No failed record for {document_id!r}")

    non_overridable = [v for v in target.violations if not v.is_overridable]
    if non_overridable:
        raise HTTPException(
            status_code=403,
            detail=(
                f"Cannot override: {len(non_overridable)} violation(s) are non-overridable "
                f"(HARD_FAIL). Rule IDs: {[v.rule_id for v in non_overridable]}"
            ),
        )

    # Apply override — create a new FailedRecord with override info
    override_info = {
        "override_reason": body.get("override_reason", ""),
        "reviewer_id": body.get("reviewer_id", ""),
        "overridden_at": datetime.now().isoformat(),
    }
    overridden = target.model_copy(update={"override": override_info})
    _failed_records[target_idx] = overridden

    return overridden.model_dump()
