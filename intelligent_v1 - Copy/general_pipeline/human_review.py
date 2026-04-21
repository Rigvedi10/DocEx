"""
human_review.py — Stage 8: Human-in-the-loop field review.

Review sessions show ONLY canonical schema fields (not all raw extractions).
When approved, bounding boxes and anchors for the corrected values are
inferred from the source document and saved in a LayoutProfile.
"""

import json, os, uuid
from datetime import datetime
from pathlib import Path

SESSIONS_DIR = Path(__file__).parent.parent / "review_sessions"

# ── AI reasoning labels per confidence level ──────────────────────────────────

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

def _reasoning_for_confidence(conf):
    best = min(_STRATEGY_REASONING.keys(), key=lambda k: abs(k - conf))
    if abs(best - conf) < 0.05:
        return _STRATEGY_REASONING[best]
    return f"Extracted with {conf:.0%} confidence"


# ── Session management ────────────────────────────────────────────────────────

def create_session(pipeline_result: dict) -> dict:
    """Create a review session from pipeline results.

    If mapped_fields is present (schema-mapped output), shows ONLY those
    canonical fields. Otherwise falls back to showing all raw fields.
    """
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    session_id = str(uuid.uuid4())[:12]
    phase0 = pipeline_result.get("phase0", {})
    mapped = pipeline_result.get("mapped_fields", {})
    extraction = pipeline_result.get("extraction", {})
    schema_id = pipeline_result.get("schema_id", "")

    review_fields = []

    if mapped:
        # Schema-mapped mode: show only canonical schema fields
        for ck, info in mapped.items():
            review_fields.append({
                "field_key": ck,
                "raw_value": info.get("value") or "",
                "raw_source": info.get("raw_source"),
                "confidence": info.get("confidence", 0.0),
                "bounding_box": info.get("bounding_box"),
                "transform_type": info.get("transform_type"),
                "transform_config": info.get("transform_config", {}),
                "required": info.get("required", False),
                "canonical_type": info.get("canonical_type", "string"),
                "ai_reasoning": _reasoning_for_confidence(info.get("confidence", 0)),
                "status": "pending",
                "edited_value": None,
            })
    else:
        # Fallback: show all raw extracted fields
        fs = pipeline_result.get("fields_schema", {})
        for key, info in fs.items():
            review_fields.append({
                "field_key": key,
                "raw_value": info.get("raw_value", ""),
                "raw_source": key,
                "confidence": info.get("confidence", 0.0),
                "bounding_box": info.get("bounding_box"),
                "transform_type": None,
                "transform_config": {},
                "required": False,
                "canonical_type": "string",
                "ai_reasoning": _reasoning_for_confidence(info.get("confidence", 0)),
                "status": "pending",
                "edited_value": None,
            })

    session = {
        "session_id": session_id,
        "created_at": datetime.now().isoformat(),
        "status": "pending_review",
        "schema_id": schema_id,
        "document": {
            "filename": phase0.get("filename", "unknown"),
            "file_type": phase0.get("file_type", "unknown"),
            "doc_type": phase0.get("doc_type", "unknown"),
            "doc_info_type": phase0.get("doc_info_type", ""),
        },
        "source_filepath": pipeline_result.get("source_filepath", ""),
        "party": pipeline_result.get("phase1_party", {}),
        "fields": review_fields,
        "records_count": pipeline_result.get("phase4", {}).get("records_count", 0),
        "extraction": extraction,
        "tokens_used": pipeline_result.get("tokens", {}),
    }

    path = SESSIONS_DIR / f"{session_id}.json"
    path.write_text(json.dumps(session, indent=2, default=str), encoding="utf-8")
    return session


def get_session(session_id: str) -> dict | None:
    path = SESSIONS_DIR / f"{session_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_session(session: dict):
    path = SESSIONS_DIR / f"{session['session_id']}.json"
    path.write_text(json.dumps(session, indent=2, default=str), encoding="utf-8")


def list_sessions() -> list[dict]:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sessions = []
    for f in sorted(SESSIONS_DIR.glob("*.json"), reverse=True):
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
            sessions.append({
                "session_id": s["session_id"],
                "status": s["status"],
                "filename": s["document"]["filename"],
                "schema_id": s.get("schema_id", ""),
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

def update_field(session_id, field_key, action, new_value=None):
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


def bulk_accept(session_id, min_confidence=0.90):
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


# ── Approval → LayoutProfile with inferred bounding boxes ─────────────────────

def approve_session(session_id):
    """Approve session and save a LayoutProfile with bounding boxes inferred
    from the source document for each accepted/edited field."""
    session = get_session(session_id)
    if not session:
        return None

    session["status"] = "approved"
    session["approved_at"] = datetime.now().isoformat()
    _save_session(session)

    # Load source tokens for bounding box inference
    tokens_data = None
    src = session.get("source_filepath", "")
    if src and Path(src).exists() and src.lower().endswith(".pdf"):
        try:
            from .tokenizer import pdf_to_tokens
            tokens_data = pdf_to_tokens(src)
        except Exception:
            pass

    # Build a proper LayoutProfile via profile_builder
    from ..layout.profile_builder import build_profile_from_review
    profile = build_profile_from_review(session, tokens_data)

    # Save to profile_store (which persists to disk)
    from .store import profile_store
    profile_store.put(profile)

    return {
        "profile_id": profile.profile_id,
        "party_id": profile.party_id,
        "anchor_mappings": len(profile.anchor_mappings),
        "min_confidences": profile.min_confidences,
    }


def reject_session(session_id):
    session = get_session(session_id)
    if not session:
        return False
    session["status"] = "rejected"
    session["rejected_at"] = datetime.now().isoformat()
    _save_session(session)
    return True


def get_final_extraction(session_id):
    """Get final extraction with human corrections applied."""
    session = get_session(session_id)
    if not session:
        return None
    result = {}
    for field in session["fields"]:
        key = field["field_key"]
        if field["status"] == "edited" and field.get("edited_value") is not None:
            result[key] = field["edited_value"]
        elif field["status"] == "rejected":
            continue
        elif field.get("raw_value"):
            result[key] = field["raw_value"]
    return {"fields": result, "_reviewed": True, "_session_id": session_id}
