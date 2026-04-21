"""
conftest.py — Shared pytest fixtures for queue, profile, and validation tests.

Provides:
  - client:        TestClient wired to the main app
  - clean_stores:  Auto-clears job_store and profile_store before each test
  - sample_job:    A ReviewJob with known values for testing
  - sample_profile: A PartyProfile with mixed AI/HUMAN mappings
  - rule_reg:      Fresh RuleRegistry for validation tests
  - hook_reg:      IntegrationHookRegistry with stub po_lookup
  - sample_fields: Dict with invoice fields (value + confidence)
  - sample_schema: CanonicalSchema matching sample_fields
"""

import pytest
from datetime import datetime, timedelta
from fastapi.testclient import TestClient

from intelligent_v1.main import app
from intelligent_v1.general_pipeline.store import job_store, profile_store
from intelligent_v1.general_pipeline.models import (
    ReviewJob, ReviewStatus, PartyProfile,
    FieldMapping, MappingOrigin,
)
from intelligent_v1.validation.rule_registry import RuleRegistry, IntegrationHookRegistry
from intelligent_v1.schema.schema import CanonicalSchema, CanonicalField


@pytest.fixture
def client():
    """FastAPI TestClient bound to the main app."""
    return TestClient(app)


@pytest.fixture(autouse=True)
def clean_stores():
    """Clear both stores before every test so tests are isolated."""
    job_store.clear()
    profile_store.clear()
    yield
    job_store.clear()
    profile_store.clear()


@pytest.fixture
def sample_job() -> ReviewJob:
    """A pending review job with 3 AI mappings at varying confidence."""
    job = ReviewJob(
        job_id="test-job-001",
        party_id="acme_corp",
        document_id="doc-fingerprint-abc",
        extracted_fields={"invoice_number": "INV-100", "total": "5000.00"},
        ai_mappings=[
            FieldMapping(source_key="inv_num", canonical_key="invoice_number",
                         confidence_threshold=0.95, origin=MappingOrigin.AI,
                         ai_reasoning="Colon-label match"),
            FieldMapping(source_key="amt", canonical_key="total",
                         confidence_threshold=0.90, origin=MappingOrigin.AI,
                         ai_reasoning="Dollar-value pattern"),
            FieldMapping(source_key="dt", canonical_key="date",
                         confidence_threshold=0.70, origin=MappingOrigin.AI,
                         ai_reasoning="Gap-split heuristic"),
        ],
        status=ReviewStatus.PENDING,
        sla_deadline=datetime.now() + timedelta(hours=4),
        received_at=datetime.now(),
    )
    job_store.put(job)
    return job


@pytest.fixture
def overdue_job() -> ReviewJob:
    """A job whose SLA has already passed."""
    job = ReviewJob(
        job_id="test-job-overdue",
        party_id="acme_corp",
        document_id="doc-xyz",
        ai_mappings=[
            FieldMapping(source_key="f1", canonical_key="field_1",
                         confidence_threshold=0.50, origin=MappingOrigin.AI),
        ],
        status=ReviewStatus.PENDING,
        sla_deadline=datetime.now() - timedelta(hours=1),
        received_at=datetime.now() - timedelta(hours=5),
    )
    job_store.put(job)
    return job


@pytest.fixture
def low_confidence_job() -> ReviewJob:
    """A job where avg confidence is below quick-approve threshold."""
    job = ReviewJob(
        job_id="test-job-low",
        party_id="acme_corp",
        document_id="doc-low",
        ai_mappings=[
            FieldMapping(source_key="x", canonical_key="y",
                         confidence_threshold=0.40, origin=MappingOrigin.AI),
        ],
        status=ReviewStatus.PENDING,
        sla_deadline=datetime.now() + timedelta(hours=2),
    )
    job_store.put(job)
    return job


@pytest.fixture
def sample_profile() -> PartyProfile:
    """A profile with one AI and one HUMAN mapping."""
    profile = PartyProfile(
        party_id="acme_corp",
        mappings=[
            FieldMapping(source_key="inv_num", canonical_key="invoice_number",
                         confidence_threshold=0.90, origin=MappingOrigin.AI),
            FieldMapping(source_key="vendor", canonical_key="vendor_name",
                         confidence_threshold=0.95, origin=MappingOrigin.HUMAN),
        ],
        document_fingerprints=["doc-fingerprint-abc"],
    )
    profile_store.put(profile)
    return profile


# ── Validation fixtures ──────────────────────────────────────────────────────


@pytest.fixture
def rule_reg() -> RuleRegistry:
    """A fresh, empty RuleRegistry."""
    reg = RuleRegistry()
    yield reg
    reg.clear()


@pytest.fixture
def hook_reg() -> IntegrationHookRegistry:
    """IntegrationHookRegistry with a stub po_lookup that always returns True."""
    reg = IntegrationHookRegistry()
    reg.register_hook("po_lookup", lambda value: True)
    return reg


@pytest.fixture
def sample_fields() -> dict:
    """Fields dict shaped for validators: each key maps to {value, confidence}."""
    return {
        "invoice_number": {"value": "INV-2024-001", "confidence": 0.95},
        "issue_date": {"value": "2025-03-15", "confidence": 0.90},
        "total_amount": {"value": "1500.00", "confidence": 0.88},
        "currency": {"value": "USD", "confidence": 0.99},
        "po_number": {"value": "PO-78910", "confidence": 0.85},
        "line_item_total": {"value": "1500.00", "confidence": 0.87},
    }


@pytest.fixture
def sample_schema() -> CanonicalSchema:
    """CanonicalSchema with fields matching sample_fields."""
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
            CanonicalField(field_key="po_number", type="string",
                           required_for_delivery=False, confidence_threshold=0.75),
            CanonicalField(field_key="line_item_total", type="currency",
                           required_for_delivery=False, confidence_threshold=0.75),
        ],
    )
