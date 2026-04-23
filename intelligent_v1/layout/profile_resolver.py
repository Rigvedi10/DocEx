"""
profile_resolver.py — 4-level layout profile resolution.

Resolution key: (party_id, doc_info_type, file_type)

Priority:
  1. EXACT_MATCH      — all 3 match
  2. PARTY_DOCTYPE    — party_id + doc_info_type match (any file_type)
  3. DOCTYPE_DEFAULT  — doc_info_type matches a _default profile
  4. AI_FALLBACK      — no profile found; LLM zero-shot in stage 7

Confidence penalty: 0.0 for levels 1-3, 0.20 for AI_FALLBACK.
Pure logic — no FastAPI imports.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..general_pipeline.models import LayoutProfile
from ..logger.trace import trace


class ResolutionStrategy(str, Enum):
    EXACT_MATCH = "exact_match"
    PARTY_DOCTYPE = "party_doctype"
    DOCTYPE_DEFAULT = "doctype_default"
    AI_FALLBACK = "ai_fallback"


@dataclass
class ProfileResolutionResult:
    profile: Optional[LayoutProfile]
    strategy: ResolutionStrategy
    confidence_penalty: float


@trace
def resolve_profile(
    party_id: Optional[str],
    doc_info_type: Optional[str],
    profile_store,
    file_type: Optional[str] = None,
) -> ProfileResolutionResult:
    """Find the best LayoutProfile for a (party, doc_info_type, file_type) triple.

    Args:
        party_id:      Identified sender (None if unknown).
        doc_info_type: Document information type: "INVOICE", "PO", etc.
        profile_store: Object with .list() → list method.
        file_type:     File format: "pdf", "csv", "excel", etc.
    """
    all_profiles = profile_store.list()
    layouts = [p for p in all_profiles if isinstance(p, LayoutProfile)]

    # Level 1: EXACT_MATCH — party_id + doc_info_type + file_type
    if party_id and doc_info_type:
        for lp in layouts:
            if (lp.party_id == party_id
                    and (lp.doc_info_type or "").upper() == doc_info_type.upper()
                    and (not file_type or not lp.file_type
                         or lp.file_type == file_type)):
                return ProfileResolutionResult(lp, ResolutionStrategy.EXACT_MATCH, 0.0)

    # Level 2: PARTY_DOCTYPE — party_id + doc_info_type (any file_type)
    if party_id and doc_info_type:
        for lp in layouts:
            if (lp.party_id == party_id
                    and (lp.doc_info_type or "").upper() == doc_info_type.upper()):
                return ProfileResolutionResult(lp, ResolutionStrategy.PARTY_DOCTYPE, 0.0)

    # Level 2b: party_id match only (wildcard on doc type)
    if party_id:
        for lp in layouts:
            if lp.party_id == party_id:
                return ProfileResolutionResult(lp, ResolutionStrategy.PARTY_DOCTYPE, 0.0)

    # Level 3: DOCTYPE_DEFAULT — _default profile for this doc_info_type
    if doc_info_type:
        for lp in layouts:
            if (lp.party_id == "_default"
                    and (lp.doc_info_type or "").upper() == doc_info_type.upper()):
                return ProfileResolutionResult(lp, ResolutionStrategy.DOCTYPE_DEFAULT, 0.0)
        # Any _default profile
        for lp in layouts:
            if lp.party_id == "_default":
                return ProfileResolutionResult(lp, ResolutionStrategy.DOCTYPE_DEFAULT, 0.0)

    # Level 4: AI_FALLBACK
    return ProfileResolutionResult(None, ResolutionStrategy.AI_FALLBACK, 0.20)
