"""
models.py — Pydantic v2 models for the extraction pipeline.

Shared across all API routers (Screen 1, 2, 3).
"""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class MappingOrigin(str, Enum):
    AI = "ai"
    HUMAN = "human"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


# ── Field Mapping ─────────────────────────────────────────────────────────────

class FieldMapping(BaseModel):
    source_key: str
    canonical_key: str
    transform: Optional[str] = None
    confidence_threshold: float = 0.0
    origin: MappingOrigin = MappingOrigin.AI
    ai_reasoning: Optional[str] = None


class FieldMappingCreate(BaseModel):
    """Body for POST /profiles/{party_id}/mappings — origin forced to HUMAN."""
    source_key: str
    canonical_key: str
    transform: Optional[str] = None
    confidence_threshold: float = 0.0
    ai_reasoning: Optional[str] = None


class FieldMappingPatch(BaseModel):
    """Body for PATCH — partial update, origin is NOT patchable."""
    canonical_key: Optional[str] = None
    transform: Optional[str] = None
    confidence_threshold: Optional[float] = None


# ── Party Profile ─────────────────────────────────────────────────────────────

class PartyProfile(BaseModel):
    party_id: str
    mappings: list[FieldMapping] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    last_updated: datetime = Field(default_factory=datetime.now)
    document_fingerprints: list[str] = Field(default_factory=list)


class PartyProfileSummary(BaseModel):
    party_id: str
    mapping_count: int
    last_updated: datetime
    ai_count: int
    human_count: int


# ── Review Job ────────────────────────────────────────────────────────────────

class ReviewJob(BaseModel):
    job_id: str
    party_id: Optional[str] = None
    document_id: str
    extracted_fields: dict = Field(default_factory=dict)
    ai_mappings: list[FieldMapping] = Field(default_factory=list)
    status: ReviewStatus = ReviewStatus.PENDING
    sla_deadline: datetime = Field(default_factory=lambda: datetime.now())
    badges: list[str] = Field(default_factory=list)
    received_at: datetime = Field(default_factory=datetime.now)


class ReviewJobSummary(BaseModel):
    """Queue item with computed fields."""
    job_id: str
    party_id: Optional[str]
    document_id: str
    status: ReviewStatus
    badges: list[str]
    sla_deadline: datetime
    received_at: datetime
    time_remaining_seconds: int
    avg_confidence: float
    is_overdue: bool


class QueueStats(BaseModel):
    pending: int
    overdue: int
    avg_sla_remaining_seconds: float


# ── Request/Response helpers ──────────────────────────────────────────────────

class PromoteRequest(BaseModel):
    approved_mappings: list[FieldMapping]


class ErrorResponse(BaseModel):
    detail: str
    code: str
