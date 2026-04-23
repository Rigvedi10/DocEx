"""
profile_api.py — Screen 3: Profile Builder API.

CRUD for PartyProfile mappings. Profiles define how a known party's
documents get field-mapped. Created automatically via review approval
(Screen 1/2) or manually by admins here.

Key invariant: origin=HUMAN mappings can never be downgraded to AI.

Mounted at /api/profiles in main.py.
"""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException

from ..general_pipeline.models import (
    PartyProfile, PartyProfileSummary, FieldMapping, FieldMappingCreate,
    FieldMappingPatch, MappingOrigin, PromoteRequest, ErrorResponse,
)
from ..general_pipeline.store import profile_store
from ..layout.promotion import promote_profile
from ..logger.trace import trace

router = APIRouter(prefix="/api/profiles", tags=["Screen 3 — Profile Builder"])


# ── List / Get ────────────────────────────────────────────────────────────────

@router.get("", response_model=list[PartyProfileSummary])
@trace
def list_profiles():
    """Screen 3 — List all party profiles with summary stats.

    Returns party_id, mapping count, last_updated, and counts of
    AI vs human-origin mappings for each profile.
    """
    return [
        PartyProfileSummary(
            party_id=p.party_id,
            mapping_count=len(p.mappings),
            last_updated=p.last_updated,
            ai_count=sum(1 for m in p.mappings if m.origin == MappingOrigin.AI),
            human_count=sum(1 for m in p.mappings if m.origin == MappingOrigin.HUMAN),
        )
        for p in profile_store.list()
    ]


@router.get("/{party_id}")
@trace
def get_profile(party_id: str):
    """Screen 3 — Get a full party profile with all field mappings.

    Returns the profile as-stored so callers see every field the model
    defines — for a LayoutProfile that includes `schema_id`,
    `doc_info_type`, `file_type`, `anchor_mappings`, etc. The previous
    `response_model=PartyProfile` silently stripped those extras, which
    broke the Party Setup tab: uploading from there would hand the
    pipeline an empty doc_type/schema_id because the frontend had
    nothing to forward.

    Response shape is a plain dict — the frontend's `ProfileDetail`
    type already accounts for the optional LayoutProfile fields.
    """
    profile = profile_store.get(party_id)
    if not profile:
        raise HTTPException(404, detail=f"Profile not found: {party_id}")
    return profile.model_dump(mode="json")


# ── Replace all mappings ──────────────────────────────────────────────────────

@router.put("/{party_id}/mappings", response_model=PartyProfile)
@trace
def replace_mappings(party_id: str, mappings: list[FieldMapping]):
    """Screen 3 — Replace all mappings for a party.

    Preserves origin badges: if a mapping already has origin=HUMAN, it
    cannot be downgraded to AI via this endpoint. Returns 409 if attempted.
    """
    profile = profile_store.get(party_id)
    if not profile:
        raise HTTPException(404, detail=f"Profile not found: {party_id}")

    # Check for human→AI downgrades
    existing = {m.source_key: m for m in profile.mappings}
    for new_m in mappings:
        old = existing.get(new_m.source_key)
        if old and old.origin == MappingOrigin.HUMAN and new_m.origin == MappingOrigin.AI:
            raise HTTPException(
                409,
                detail=(f"Cannot downgrade mapping '{new_m.source_key}' "
                        f"from HUMAN to AI origin"),
            )

    profile.mappings = mappings
    profile.last_updated = datetime.now()
    profile_store.put(profile)
    return profile


# ── Patch single mapping ──────────────────────────────────────────────────────

@router.patch("/{party_id}/mappings/{source_key}", response_model=FieldMapping)
@trace
def patch_mapping(party_id: str, source_key: str, body: FieldMappingPatch):
    """Screen 3 — Update a single mapping's canonical_key, transform,
    or confidence_threshold.

    Does NOT allow patching origin — origin is system-managed only.
    This ensures human-verified mappings stay marked as human.
    """
    profile = profile_store.get(party_id)
    if not profile:
        raise HTTPException(404, detail=f"Profile not found: {party_id}")

    mapping = next((m for m in profile.mappings if m.source_key == source_key), None)
    if not mapping:
        raise HTTPException(404, detail=f"Mapping not found: {source_key}")

    if body.canonical_key is not None:
        mapping.canonical_key = body.canonical_key
    if body.transform is not None:
        mapping.transform = body.transform
    if body.confidence_threshold is not None:
        mapping.confidence_threshold = body.confidence_threshold

    profile.last_updated = datetime.now()
    profile_store.put(profile)
    return mapping


# ── Add single mapping ───────────────────────────────────────────────────────

@router.post("/{party_id}/mappings", response_model=FieldMapping,
             status_code=201)
@trace
def add_mapping(party_id: str, body: FieldMappingCreate):
    """Screen 3 — Add a manually-authored mapping (always origin=HUMAN).

    Returns 409 if source_key already exists for this party.
    Manually authored mappings are never overwritten by AI.
    """
    profile = profile_store.get(party_id)
    if not profile:
        # Auto-create profile if it doesn't exist
        profile = PartyProfile(party_id=party_id)

    if any(m.source_key == body.source_key for m in profile.mappings):
        raise HTTPException(
            409,
            detail=f"Mapping '{body.source_key}' already exists for {party_id}",
        )

    mapping = FieldMapping(
        source_key=body.source_key,
        canonical_key=body.canonical_key,
        transform=body.transform,
        confidence_threshold=body.confidence_threshold,
        origin=MappingOrigin.HUMAN,  # always human for manual creation
        ai_reasoning=body.ai_reasoning,
    )
    profile.mappings.append(mapping)
    profile.last_updated = datetime.now()
    profile_store.put(profile)
    return mapping


# ── Delete single mapping ────────────────────────────────────────────────────

@router.delete("/{party_id}/mappings/{source_key}", status_code=204)
@trace
def delete_mapping(party_id: str, source_key: str):
    """Screen 3 — Remove a single field mapping.

    Returns 404 if the mapping or profile doesn't exist.
    """
    profile = profile_store.get(party_id)
    if not profile:
        raise HTTPException(404, detail=f"Profile not found: {party_id}")

    original_len = len(profile.mappings)
    profile.mappings = [m for m in profile.mappings if m.source_key != source_key]

    if len(profile.mappings) == original_len:
        raise HTTPException(404, detail=f"Mapping not found: {source_key}")

    profile.last_updated = datetime.now()
    profile_store.put(profile)


# ── Promote mappings ─────────────────────────────────────────────────────────

@router.post("/{party_id}/promote", response_model=PartyProfile)
@trace
def promote(party_id: str, body: PromoteRequest):
    """Screen 3 — Promote approved mappings into a party's profile.

    Called internally by /api/review/{job_id}/submit but also exposed
    here so admins can manually promote mappings.

    Merge logic (handled by promotion.py):
      - origin=HUMAN existing → skip (never overwrite)
      - origin=AI existing    → update values
      - new mapping           → insert as-is
    """
    profile = promote_profile(party_id, body.approved_mappings)
    return profile


# ── Clone profile ─────────────────────────────────────────────────────────────

@router.post("/{party_id}/clone/{new_party_id}", response_model=PartyProfile,
             status_code=201)
@trace
def clone_profile(party_id: str, new_party_id: str):
    """Screen 3 — Duplicate a profile under a new party_id.

    All cloned mappings get origin=AI (the clone is unverified until a
    human reviews it). Useful when a new party has a nearly identical
    document layout to an existing one.

    Returns 404 if source profile doesn't exist.
    Returns 409 if target party_id already has a profile.
    """
    source = profile_store.get(party_id)
    if not source:
        raise HTTPException(404, detail=f"Source profile not found: {party_id}")

    if profile_store.get(new_party_id):
        raise HTTPException(
            409, detail=f"Profile already exists for {new_party_id}")

    # Deep-copy mappings with origin reset to AI
    cloned_mappings = [
        FieldMapping(
            source_key=m.source_key,
            canonical_key=m.canonical_key,
            transform=m.transform,
            confidence_threshold=m.confidence_threshold,
            origin=MappingOrigin.AI,
            ai_reasoning=f"Cloned from {party_id}",
        )
        for m in source.mappings
    ]

    new_profile = PartyProfile(
        party_id=new_party_id,
        mappings=cloned_mappings,
    )
    profile_store.put(new_profile)
    return new_profile
