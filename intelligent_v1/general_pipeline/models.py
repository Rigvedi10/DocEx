"""
models.py — Pydantic v2 models for the extraction pipeline.

Shared across all API routers (Screen 1, 2, 3).
"""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field
from ..logger.trace import trace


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


# ═══════════════════════════════════════════════════════════════════════════════
#  Layout Profile extensions (added for schema-aware pipeline)
# ═══════════════════════════════════════════════════════════════════════════════

class FallbackChain(BaseModel):
    """When a canonical field's source_key is missing, try these alternatives in order."""
    canonical_key: str
    source_keys: list[str]


class Transform(BaseModel):
    """A value transform applied during stage 6 (layout).
    Types: regex_capture, date_parse, lookup_table, arithmetic, slice."""
    type: str                   # "regex_capture" | "date_parse" | "lookup_table" | "arithmetic" | "slice"
    source_key: str             # which extracted field to transform
    config: dict = Field(default_factory=dict)
    # config examples:
    #   regex_capture: {"pattern": "INV-(\\d+)", "group": 1}
    #   date_parse:    {"input_format": "%m/%d/%Y", "output_format": "%Y-%m-%d"}
    #   lookup_table:  {"map": {"US": "United States", "CA": "Canada"}}
    #   arithmetic:    {"expression": "{qty} * {unit_price}"}
    #   slice:         {"start": 0, "end": 10}


class RowFilter(BaseModel):
    """Filter rules for CSV/tabular extraction in stage 5."""
    skip_rows: list[int] = Field(default_factory=list)     # 0-indexed row numbers to skip
    filter_expression: Optional[str] = None                 # e.g. "amount > 0"


class SectionAnchor(BaseModel):
    """Restrict PDF extraction to a named section in stage 5."""
    name: str                   # e.g. "line_items", "header", "footer"
    anchor_text: str            # text that marks the section start
    extract_after: bool = True  # extract below the anchor (True) or above (False)


class AnchorContext(BaseModel):
    """Text-based anchor for finding a value in any document from the same party.
    Used by strategy 1 (transform+anchor) and strategy 2 (anchor only)."""
    label_text: Optional[str] = None        # nearest label (e.g. "NET INVOICE AMOUNT $")
    label_position: Optional[str] = None    # "left" | "above" | "right" | "below" | "same_row"
    row_text: Optional[str] = None          # full text of the row containing the value
    page_number: int = 1
    region: Optional[str] = None            # "header" | "body" | "footer"
    nearby_tokens: list[str] = Field(default_factory=list)
    value_index: int = -1                   # which token after the label is the value (0=first)


class AnchorMapping(BaseModel):
    """Maps a canonical field to its location in a document.

    Stores three lookup strategies tried in order on future documents:
      1. transform + anchor: find label text, extract adjacent value, apply transform
      2. anchor only:        find label text, extract adjacent value (raw)
      3. bounding box:       grab token at the stored (x, y) coordinates

    Each canonical field has all three strategies saved from the approved extraction."""
    source_key: str                         # raw extracted key (for reference)
    canonical_key: str                      # target schema field
    approved_value: Optional[str] = None    # the human-approved correct value
    confidence: float = 0.0

    # Strategy 1 & 2: anchor-based lookup
    anchor_context: Optional[AnchorContext] = None

    # Strategy 1 only: transform applied AFTER anchor extraction
    transform_type: Optional[str] = None    # "regex_capture" | "date_parse" | "strip_currency" | etc.
    transform_config: dict = Field(default_factory=dict)

    # Strategy 3: spatial fallback
    bounding_box: Optional[list] = None     # [x0, y0, x1, y1]


class ProfileStatus(str, Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    DEPRECATED = "deprecated"


class LayoutProfile(BaseModel):
    """Party + document-type profile with schema-aware extraction rules.
    Resolution key: (party_id, doc_info_type, file_type)."""
    # Identity
    party_id: str
    profile_id: str
    version: int = 1
    status: ProfileStatus = ProfileStatus.DRAFT

    # Document classification (the 3-axis key)
    doc_info_type: Optional[str] = None  # "INVOICE" | "PO" | "PACKING_LIST" | etc.
    file_type: Optional[str] = None      # "pdf" | "csv" | "excel" | etc.

    # Schema binding (stage 4)
    schema_id: Optional[str] = None
    schema_version: Optional[int] = None

    # Anchor mappings: how raw fields map to canonical schema fields
    anchor_mappings: list[AnchorMapping] = Field(default_factory=list)

    # Stage 5: field resolution
    fallback_chains: list[FallbackChain] = Field(default_factory=list)
    section_anchors: list[SectionAnchor] = Field(default_factory=list)
    row_filters: list[RowFilter] = Field(default_factory=list)

    # Stage 6: value transforms + confidence tuning
    transforms: list[Transform] = Field(default_factory=list)
    confidence_overrides: dict[str, float] = Field(default_factory=dict)

    # Minimum confidence per field (set from first approved extraction)
    min_confidences: dict[str, float] = Field(default_factory=dict)

    # Per-field validation rules (e.g. {"total": ["range_positive", "format_numeric"]})
    validation_rules: dict[str, list[str]] = Field(default_factory=dict)

    # Metadata
    mappings: list[FieldMapping] = Field(default_factory=list)
    document_fingerprints: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    last_updated: datetime = Field(default_factory=datetime.now)
