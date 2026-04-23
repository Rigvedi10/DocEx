"""
promotion.py — Shared profile promotion logic.

Called by both:
  - queue_api.py  /api/queue/{job_id}/quick-approve
  - api.py        /api/review/{job_id}/submit  (Screen 1)
  - profile_api.py /api/profiles/{party_id}/promote  (admin manual)

Merge rules:
  - If mapping exists with origin=HUMAN → skip (never overwrite human work)
  - If mapping exists with origin=AI   → update values, keep origin=AI
  - If mapping is new                  → insert with provided origin
  - After merge: update last_updated timestamp
"""

from datetime import datetime

from ..general_pipeline.models import PartyProfile, FieldMapping, MappingOrigin
from ..general_pipeline.store import profile_store
from ..logger.trace import trace


@trace
def promote_profile(party_id: str, approved_mappings: list[FieldMapping],
                    document_fingerprint: str | None = None) -> PartyProfile:
    """Merge approved mappings into a party's profile.

    Creates the profile if it doesn't exist yet.
    Returns the updated profile.
    """
    profile = profile_store.get(party_id)
    if not profile:
        profile = PartyProfile(party_id=party_id)

    # Index existing mappings by source_key for fast lookup
    existing = {m.source_key: m for m in profile.mappings}

    for new_m in approved_mappings:
        old = existing.get(new_m.source_key)

        if old and old.origin == MappingOrigin.HUMAN:
            # Rule: never overwrite human-verified mappings
            continue

        if old and old.origin == MappingOrigin.AI:
            # Rule: update values but keep origin=AI
            old.canonical_key = new_m.canonical_key
            old.transform = new_m.transform
            old.confidence_threshold = new_m.confidence_threshold
            old.ai_reasoning = new_m.ai_reasoning
        else:
            # New mapping — insert as-is
            profile.mappings.append(new_m)
            existing[new_m.source_key] = new_m

    # Track which document layouts this profile has seen
    if document_fingerprint and document_fingerprint not in profile.document_fingerprints:
        profile.document_fingerprints.append(document_fingerprint)

    profile.last_updated = datetime.now()
    profile_store.put(profile)
    return profile
