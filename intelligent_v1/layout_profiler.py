"""
layout_profiler.py — Stage 2c: Match a layout profile to the document.

Runs after party identification. Uses the identified party + document type
to look up a pre-configured layout profile from the profile_layouts/ folder.

Layout profiles define:
  - Expected field positions (x, y ranges for known fields)
  - Column mappings (which columns to expect in which order)
  - Validation rules (field formats, required fields)

When no profile matches (or profile_layouts/ is empty), this stage is a
no-op — the pipeline continues with fully generic extraction.

Profile file format (JSON):
  {
    "profile_id": "acme_invoice_v1",
    "party_id": "acme_corp",
    "doc_types": ["flat"],
    "expected_fields": ["invoice_number", "date", "total"],
    "column_order": ["Item", "Description", "Qty", "Price", "Total"],
    "validation": { "invoice_number": "^INV-\\d+$" }
  }

Standalone usage:
    python -m intelligent_v1.layout_profiler --party acme_corp --doc-type flat
"""

import json, os, sys
from pathlib import Path

# ── Profile directory ─────────────────────────────────────────────────────────

PROFILE_DIR = Path(__file__).parent / "profile_layouts"


def _load_profiles() -> list[dict]:
    """Load all JSON profiles from the profile_layouts/ directory."""
    if not PROFILE_DIR.exists():
        return []
    profiles = []
    for f in PROFILE_DIR.glob("*.json"):
        try:
            profiles.append(json.loads(f.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    return profiles


def match_profile(party_id: str | None, doc_type: str | None) -> dict | None:
    """Find the best matching profile for a party + doc type.

    Returns the profile dict if found, None otherwise.
    Match priority:
      1. Exact party_id + doc_type match
      2. party_id match (any doc_type)
      3. None (no match)
    """
    profiles = _load_profiles()
    if not profiles:
        return None

    # Priority 1: exact match
    for p in profiles:
        if (p.get("party_id") == party_id
                and doc_type in p.get("doc_types", [])):
            return p

    # Priority 2: party match only
    for p in profiles:
        if p.get("party_id") == party_id:
            return p

    return None


# ── Pipeline stage function ───────────────────────────────────────────────────

def stage_layout_profile(data: dict) -> dict:
    """Pipeline stage: looks up a layout profile and adds _profile to data.

    If no profile matches, _profile is None and downstream stages
    use fully generic extraction."""
    party = data.get("_party", {})
    party_id = party.get("party_id")
    doc_type = data.get("_doc_type")

    profile = match_profile(party_id, doc_type)
    data["_profile"] = profile
    return data


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Match a layout profile")
    ap.add_argument("--party", default=None, help="Party ID")
    ap.add_argument("--doc-type", default=None, help="Document type")
    args = ap.parse_args()

    profile = match_profile(args.party, args.doc_type)
    if profile:
        print(json.dumps(profile, indent=2))
    else:
        n = len(_load_profiles())
        print(f"No matching profile (searched {n} profiles in {PROFILE_DIR})")
