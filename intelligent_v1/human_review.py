"""
human_review.py — Stage 8: Human-in-the-loop field review.

After LLM repair (stage 7), this stage creates a review session where a
human reviewer can:
  - See every field with its value, confidence, bounding box, and AI reasoning
  - Accept or reject each field independently
  - Edit values inline
  - Approve the full extraction → saves a layout profile for future use

Review is asynchronous: the pipeline returns a session_id, and the reviewer
interacts via API endpoints at their own pace.

Session lifecycle:
  1. create_session()    — pipeline calls this after stage 7
  2. get_session()       — reviewer loads the mapping screen
  3. update_field()      — reviewer edits/accepts/rejects individual fields
  4. approve_session()   — reviewer approves → profile saved to profile_layouts/
  5. reject_session()    — reviewer rejects → no profile saved

Data model (per field in the review):
  {
    "field_key":    "invoice_number",
    "raw_value":    "INV770958",
    "confidence":   0.95,
    "bounding_box": [494, 274, 620, 290],
    "ai_reasoning": "Extracted via colon-label pattern: 'Invoice Number: INV770958'",
    "status":       "pending" | "accepted" | "rejected" | "edited",
    "edited_value": null | "INV-770958"
  }
"""

import json, os, time, uuid
from datetime import datetime
from pathlib import Path

SESSIONS_DIR = Path(__file__).parent / "review_sessions"
PROFILE_DIR = Path(__file__).parent / "profile_layouts"

# ── AI reasoning labels per extraction strategy ───────────────────────────────

_STRATEGY_REASONING = {
    0.95: "Extracted via colon-label pattern (e.g. 'Key: Value')",
    0.92: "Extracted via dollar-value pattern (e.g. 'Total $ 1,234.00')",
    0.90: "Extracted via embedded colon (e.g. 'Date:2025.12.30')",
    0.88: "Extracted from footer region below the table as a summary amount",
    0.85: "Matched date to column header above (date-column alignment)",
    0.80: "Extracted parenthesized ID from surrounding context",
    0.75: "Extracted via gap-split heuristic (large x-gap between label and value)",
    0.70: "Extracted date from freeform text context (low confidence)",
}

def _reasoning_for_confidence(conf: float) -> str:
    """Map confidence score to a human-readable AI reasoning string."""
    # Find closest matching confidence
    best = min(_STRATEGY_REASONING.keys(), key=lambda k: abs(k - conf))
    if abs(best - conf) < 0.05:
        return _STRATEGY_REASONING[best]
    return f"Extracted with {conf:.0%} confidence"


# ── Session management ────────────────────────────────────────────────────────

def create_session(pipeline_result: dict) -> dict:
    """Create a review session from a completed pipeline result.

    Args:
        pipeline_result: Output of run_pipeline() — must have
                         'fields_schema', 'extraction', and 'phase0'.

    Returns:
        Session dict with session_id and all fields ready for review.
    """
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    session_id = str(uuid.uuid4())[:12]
    schema = pipeline_result.get("fields_schema", {})
    extraction = pipeline_result.get("extraction", {})
    phase0 = pipeline_result.get("phase0", {})

    # Build review fields from the confidence-scored schema
    review_fields = []
    for key, info in schema.items():
        review_fields.append({
            "field_key": key,
            "raw_value": info.get("raw_value", ""),
            "confidence": info.get("confidence", 0.0),
            "bounding_box": info.get("bounding_box"),
            "ai_reasoning": _reasoning_for_confidence(info.get("confidence", 0)),
            "status": "pending",
            "edited_value": None,
        })

    # Also include fields from the flat extraction that aren't in the schema
    # (e.g. fields added by LLM repair)
    schema_keys = {f["field_key"] for f in review_fields}
    for key, value in extraction.get("fields", {}).items():
        if key not in schema_keys:
            review_fields.append({
                "field_key": key,
                "raw_value": str(value),
                "confidence": 0.60,  # LLM-repaired fields get lower base confidence
                "bounding_box": None,
                "ai_reasoning": "Added by LLM repair (not found by algorithmic extraction)",
                "status": "pending",
                "edited_value": None,
            })

    session = {
        "session_id": session_id,
        "created_at": datetime.now().isoformat(),
        "status": "pending_review",  # pending_review | approved | rejected
        "document": {
            "filename": phase0.get("filename", "unknown"),
            "file_type": phase0.get("file_type", "unknown"),
            "doc_type": phase0.get("doc_type", "unknown"),
        },
        "party": pipeline_result.get("phase1_party", {}),
        "fields": review_fields,
        "records_count": pipeline_result.get("phase4", {}).get("records_count", 0),
        "extraction": extraction,
        "tokens_used": pipeline_result.get("tokens", {}),
    }

    # Persist to disk
    path = SESSIONS_DIR / f"{session_id}.json"
    path.write_text(json.dumps(session, indent=2, default=str),
                     encoding="utf-8")
    return session


def get_session(session_id: str) -> dict | None:
    """Load a review session by ID."""
    path = SESSIONS_DIR / f"{session_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_session(session: dict):
    """Persist session changes to disk."""
    path = SESSIONS_DIR / f"{session['session_id']}.json"
    path.write_text(json.dumps(session, indent=2, default=str),
                     encoding="utf-8")


def list_sessions() -> list[dict]:
    """List all review sessions (summary only)."""
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sessions = []
    for f in sorted(SESSIONS_DIR.glob("*.json"), reverse=True):
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
            sessions.append({
                "session_id": s["session_id"],
                "status": s["status"],
                "filename": s["document"]["filename"],
                "created_at": s["created_at"],
                "field_count": len(s["fields"]),
                "pending": sum(1 for f in s["fields"] if f["status"] == "pending"),
                "accepted": sum(1 for f in s["fields"] if f["status"] == "accepted"),
                "rejected": sum(1 for f in s["fields"] if f["status"] == "rejected"),
                "edited": sum(1 for f in s["fields"] if f["status"] == "edited"),
            })
        except (json.JSONDecodeError, KeyError):
            continue
    return sessions


# ── Field-level operations ────────────────────────────────────────────────────

def update_field(session_id: str, field_key: str,
                 action: str, new_value: str = None) -> dict | None:
    """Update a single field in a review session.

    Args:
        session_id: Session identifier.
        field_key:  Which field to update (e.g. "invoice_number").
        action:     "accept" | "reject" | "edit"
        new_value:  Required when action is "edit".

    Returns:
        Updated field dict, or None if not found.
    """
    session = get_session(session_id)
    if not session:
        return None

    for field in session["fields"]:
        if field["field_key"] == field_key:
            if action == "accept":
                field["status"] = "accepted"
            elif action == "reject":
                field["status"] = "rejected"
            elif action == "edit":
                field["status"] = "edited"
                field["edited_value"] = new_value
            else:
                return None

            _save_session(session)
            return field

    return None


def bulk_accept(session_id: str, min_confidence: float = 0.90) -> int:
    """Auto-accept all fields at or above a confidence threshold.
    Returns the number of fields accepted."""
    session = get_session(session_id)
    if not session:
        return 0
    count = 0
    for field in session["fields"]:
        if field["status"] == "pending" and field["confidence"] >= min_confidence:
            field["status"] = "accepted"
            count += 1
    _save_session(session)
    return count


# ── Session approval → profile creation ───────────────────────────────────────

def approve_session(session_id: str) -> dict | None:
    """Approve a review session and save the result as a layout profile.

    Creates a profile in profile_layouts/ with:
      - The final accepted/edited field values
      - Minimum confidence thresholds per field
      - Document type and party info

    Returns the saved profile dict, or None if session not found.
    """
    session = get_session(session_id)
    if not session:
        return None

    session["status"] = "approved"
    session["approved_at"] = datetime.now().isoformat()
    _save_session(session)

    # Build profile from reviewed fields
    doc = session["document"]
    party = session.get("party", {})
    party_id = party.get("party_id")

    # Generate a profile_id from party + doc type + timestamp
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = (party_id or doc["filename"].split(".")[0]).replace(" ", "_").lower()
    profile_id = f"{slug}_{doc['doc_type']}_{ts}"

    # Collect final field values and confidence thresholds
    expected_fields = []
    field_confidences = {}
    final_values = {}
    for field in session["fields"]:
        if field["status"] in ("accepted", "edited"):
            key = field["field_key"]
            expected_fields.append(key)
            # Min confidence = 80% of the AI's confidence (gives some headroom)
            field_confidences[key] = round(field["confidence"] * 0.8, 2)
            final_values[key] = (field["edited_value"]
                                  if field["status"] == "edited"
                                  else field["raw_value"])

    profile = {
        "profile_id": profile_id,
        "party_id": party_id,
        "doc_types": [doc["doc_type"]],
        "source_filename": doc["filename"],
        "created_from_session": session_id,
        "created_at": datetime.now().isoformat(),
        "expected_fields": expected_fields,
        "min_confidences": field_confidences,
        "reference_values": final_values,
    }

    # Save to profile_layouts/
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    profile_path = PROFILE_DIR / f"{profile_id}.json"
    profile_path.write_text(json.dumps(profile, indent=2, default=str),
                             encoding="utf-8")

    return profile


def reject_session(session_id: str) -> bool:
    """Reject a review session. No profile is saved."""
    session = get_session(session_id)
    if not session:
        return False
    session["status"] = "rejected"
    session["rejected_at"] = datetime.now().isoformat()
    _save_session(session)
    return True


def get_final_extraction(session_id: str) -> dict | None:
    """Get the final extraction with human corrections applied.

    Returns the extraction dict with field values replaced by
    accepted/edited values from the review session."""
    session = get_session(session_id)
    if not session:
        return None

    extraction = dict(session.get("extraction", {}))
    fields = dict(extraction.get("fields", {}))

    for field in session["fields"]:
        key = field["field_key"]
        if field["status"] == "edited" and field["edited_value"] is not None:
            fields[key] = field["edited_value"]
        elif field["status"] == "rejected":
            fields.pop(key, None)

    extraction["fields"] = fields
    extraction["_reviewed"] = True
    extraction["_session_id"] = session_id
    return extraction
