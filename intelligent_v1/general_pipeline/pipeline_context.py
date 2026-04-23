"""
pipeline_context.py — Typed context object carrying state across all 8 stages.

Each stage reads what it needs and writes its outputs to well-defined fields.
This replaces the loose dict-based `data` object used in the orchestrator.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from .models import LayoutProfile
from ..schema.schema import CanonicalSchema
from ..logger.trace import trace


@dataclass
class PipelineContext:
    """Carries all state from stage 1 through stage 8."""

    # ── Stage 1: tokenizer ────────────────────────────────────────────────────
    filepath: str = ""
    file_type: str = ""              # "pdf" | "csv" | "tsv" | "excel" | "image" | "text"
    tokens: Optional[dict] = None    # raw token dict (pages, words, boxes) for PDF/image
    structured_result: Optional[dict] = None  # pre-built result for CSV/Excel/text

    # ── Stage 2: classifier ───────────────────────────────────────────────────
    doc_type: str = ""               # "flat" | "block_repeat"
    pages: list = field(default_factory=list)       # list[TokenPage]
    structure: Any = None            # DocStructure

    # ── Stage 3: party_identifier ─────────────────────────────────────────────
    party_id: Optional[str] = None
    party_info: dict = field(default_factory=dict)  # full party identification result
    submitter: Optional[str] = None                 # from HTTP header
    sender_email: Optional[str] = None              # from email bridge

    # ── Stage 4: profile_resolver ─────────────────────────────────────────────
    layout_profile: Optional[LayoutProfile] = None
    canonical_schema: Optional[CanonicalSchema] = None
    resolution_strategy: str = ""    # "exact_match" | "party_wildcard" | "doctype_default" | "ai_fallback"
    confidence_penalty: float = 0.0  # 0.0 for levels 1-3, 0.20 for AI_FALLBACK

    # ── Stage 5: field_extractor ──────────────────────────────────────────────
    raw_fields: dict = field(default_factory=dict)         # {key: value}
    fields_schema: dict = field(default_factory=dict)      # {key: {raw_value, confidence, bbox}}

    # ── Stage 6: layout_extractor ─────────────────────────────────────────────
    extraction_result: Optional[dict] = None  # full extraction (fields + records)

    # ── Stage 7: llm_phases ───────────────────────────────────────────────────
    blueprint: Optional[dict] = None
    audit: Optional[dict] = None
    repair: Optional[dict] = None
    tokens_used: dict = field(default_factory=lambda: {"calls": 0, "prompt": 0, "completion": 0, "total": 0})

    # ── Stage 8: review ───────────────────────────────────────────────────────
    review_session_id: Optional[str] = None
