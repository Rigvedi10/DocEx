"""
layout_profiler.py — Stage 4: Resolve layout profile + load canonical schema.

Uses the 4-level resolution chain from profile_resolver.py:
  1. EXACT_MATCH      — party + doc type
  2. PARTY_WILDCARD   — party only
  3. DOCTYPE_DEFAULT  — default profile for doc type
  4. AI_FALLBACK      — no profile, LLM will guess in stage 7

Sets on the pipeline data dict:
  _layout_profile, _canonical_schema, _resolution_strategy, _confidence_penalty

Standalone usage:
    python -m intelligent_v1.layout_profiler --party acme_corp --doc-type flat
"""

import json, os, sys
from pathlib import Path

from ..general_pipeline.models import LayoutProfile
from ..schema.schema import schema_store
from ..general_pipeline.store import profile_store
from .profile_resolver import resolve_profile, ResolutionStrategy
from ..logger.trace import trace

# ── Profile directory (for JSON-file-based profiles) ──────────────────────────

PROFILE_DIR = Path(__file__).parent / "profile_layouts"


@trace
def _load_file_profiles() -> list[LayoutProfile]:
    """Load LayoutProfile JSONs from the profile_layouts/ directory."""
    if not PROFILE_DIR.exists():
        return []
    profiles = []
    for f in PROFILE_DIR.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            # Try parsing as LayoutProfile; fall back to skip
            if "profile_id" in data and "party_id" in data:
                profiles.append(LayoutProfile(**data))
        except Exception:
            continue
    return profiles


# ── Pipeline stage function ───────────────────────────────────────────────────

@trace
def stage_layout_profile(data: dict) -> dict:
    """Stage 4: Resolve the best layout profile and load its canonical schema.

    Reads: _party, _doc_type from pipeline data.
    Writes: _layout_profile, _canonical_schema, _resolution_strategy,
            _confidence_penalty, _profile (for backward compat).
    """
    party = data.get("_party", {})
    party_id = party.get("party_id")
    doc_info_type = data.get("_doc_info_type", "")
    file_type = data.get("_ftype", "")

    # Ensure file-based profiles are loaded into the store
    for lp in _load_file_profiles():
        if not profile_store.get(lp.party_id):
            profile_store.put(lp)

    # Resolve using 4-level priority chain (party_id, doc_info_type, file_type)
    result = resolve_profile(party_id, doc_info_type, profile_store, file_type)

    data["_layout_profile"] = result.profile
    data["_resolution_strategy"] = result.strategy.value
    data["_confidence_penalty"] = result.confidence_penalty

    # Load canonical schema if profile specifies one
    schema = None
    if result.profile and result.profile.schema_id:
        schema = schema_store.get(result.profile.schema_id,
                                   result.profile.schema_version)
    data["_canonical_schema"] = schema

    # Backward compatibility: _profile is used by older code
    data["_profile"] = result.profile

    return data


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Resolve layout profile")
    ap.add_argument("--party", default=None)
    ap.add_argument("--doc-type", default=None)
    args = ap.parse_args()

    result = resolve_profile(args.party, args.doc_type, profile_store)
    print(f"Strategy: {result.strategy.value}")
    print(f"Penalty:  {result.confidence_penalty}")
    if result.profile:
        print(f"Profile:  {result.profile.profile_id}")
    else:
        print("Profile:  None (AI fallback)")
