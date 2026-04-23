"""
frontend_api.py — Adapter endpoints matching the frontend's expected contract.

Thin wrappers that delegate to existing pipeline logic and reshape
responses into the exact JSON shapes the React frontend expects.

Mounted in main.py — no path collisions with existing routes.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from ..general_pipeline.human_review import (
    get_session,
    list_sessions,
    update_field,
    approve_session,
    reject_session,
    _save_session,
    SESSIONS_DIR,
)
from ..general_pipeline.store import profile_store
from ..general_pipeline.models import LayoutProfile
from ..schema.schema import schema_store, CanonicalSchema, CanonicalField
from ..logger.trace import trace

router = APIRouter()

SLA_WINDOW_MINUTES = 60


# ═══════════════════════════════════════════════════════════════════════════════
#  Auth
# ═══════════════════════════════════════════════════════════════════════════════

DUMMY_USERS = {
    "admin": {"password": "admin", "display_name": "Admin User"},
    "reviewer": {"password": "review123", "display_name": "Jane Reviewer"},
    "demo": {"password": "demo", "display_name": "Demo User"},
}


class TokenRequest(BaseModel):
    username: str
    password: str


@router.post("/auth/token")
@trace
def auth_token(body: TokenRequest):
    """Login — validates credentials and returns an access token.

    For now this is a dummy implementation matching the frontend's
    localStorage auth. A real deployment would issue a signed JWT.
    """
    user = DUMMY_USERS.get(body.username)
    if not user or user["password"] != body.password:
        raise HTTPException(401, "Invalid username or password")
    return {
        "access_token": f"dummy-token-{body.username}",
        "token_type": "bearer",
        "username": body.username,
        "display_name": user["display_name"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Document Types (wraps /api/schemas)
# ═══════════════════════════════════════════════════════════════════════════════


@trace
def _schema_to_doctype(s: CanonicalSchema) -> dict:
    return {
        "id": s.schema_id,
        "name": s.doc_info_type or s.schema_id,
        "description": f"{len(s.fields)} canonical fields, v{s.version}",
        "schema_id": s.schema_id,
        "doc_info_type": s.doc_info_type,
        "version": s.version,
        "field_count": len(s.fields),
        "required_count": sum(
            1 for f in s.fields if f.required_for_delivery
        ),
        "fields": [
            {
                "field_key": f.field_key,
                "type": f.type,
                "required_for_delivery": f.required_for_delivery,
                "confidence_threshold": f.confidence_threshold,
                "validation_rules": list(f.validation_rules or []),
            }
            for f in s.fields
        ],
    }


@router.get("/document-types")
@trace
def list_document_types():
    return [_schema_to_doctype(s) for s in schema_store.list_all()]


class CreateDocTypeRequest(BaseModel):
    name: str
    description: str = ""
    schema_id: Optional[str] = None
    fields: list[dict] = []


@router.post("/document-types", status_code=201)
@trace
def create_document_type(body: CreateDocTypeRequest):
    sid = (body.schema_id or body.name).strip().lower().replace(" ", "_")
    if schema_store.get(sid):
        raise HTTPException(409, f"Document type '{sid}' already exists")

    parsed_fields = []
    for f in body.fields:
        try:
            parsed_fields.append(CanonicalField(**f))
        except Exception as e:
            raise HTTPException(422, f"Invalid field: {e}")

    schema = CanonicalSchema(
        schema_id=sid,
        doc_info_type=body.name.strip().upper(),
        fields=parsed_fields,
    )
    schema_store.save(schema)
    return _schema_to_doctype(schema)


@router.delete("/document-types/{doc_type_id}", status_code=200)
@trace
def delete_document_type(doc_type_id: str):
    """Delete a document type (schema) by id."""
    s = schema_store.get(doc_type_id)
    if not s:
        raise HTTPException(404, f"Document type not found: {doc_type_id}")
    # Remove from memory
    key = (s.schema_id, s.version)
    schema_store._schemas.pop(key, None)
    # Remove from disk
    from ..schema.schema import SCHEMA_DIR
    for f in SCHEMA_DIR.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if data.get("schema_id") == doc_type_id:
                f.unlink()
        except Exception:
            continue
    return {"deleted": doc_type_id}


# ═══════════════════════════════════════════════════════════════════════════════
#  Parties (wraps /api/profiles)
# ═══════════════════════════════════════════════════════════════════════════════

@router.get("/parties")
@trace
def list_parties():
    out = []
    for p in profile_store.list():
        is_layout = isinstance(p, LayoutProfile)
        out.append({
            "id": p.party_id,
            "name": p.party_id,
            "mapping_count": len(p.mappings),
            "doc_info_type": getattr(p, "doc_info_type", "") if is_layout else "",
            "schema_id": getattr(p, "schema_id", "") if is_layout else "",
            "last_updated": p.last_updated.isoformat()
            if hasattr(p, "last_updated") and p.last_updated
            else None,
        })
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Documents / Upload
# ═══════════════════════════════════════════════════════════════════════════════

@router.post("/documents/upload", status_code=201)
@trace
async def upload_document(
    file: UploadFile = File(...),
    party_id: Optional[str] = Form(None),
    doc_type: Optional[str] = Form(None),
    schema_id: Optional[str] = Form(None),
):
    """Upload a file, run the extraction pipeline, return {id}."""
    from .api import _save_upload, _tokens_sidecar_path
    from ..general_pipeline.orchestrator import run_pipeline

    content = await file.read()
    tmp_path = _save_upload(file, content)
    try:
        ctx = {}
        if party_id:
            ctx["submitter"] = party_id
        if doc_type:
            ctx["doc_info_type"] = doc_type
        if schema_id:
            ctx["schema_id"] = schema_id

        stages = run_pipeline(tmp_path, **ctx)

        # Cache tokens sidecar
        sid = stages.get("review", {}).get("session_id")
        tokens_in_mem = stages.pop("_tokens_data", None)
        if sid and tokens_in_mem is not None:
            try:
                _tokens_sidecar_path(sid).write_text(
                    json.dumps(tokens_in_mem, default=str), encoding="utf-8"
                )
            except Exception:
                pass

        # Patch session with caller-forced overrides
        if sid and (party_id or schema_id or doc_type):
            from ..general_pipeline.human_review import get_session as _gs, _save_session as _ss
            sess = _gs(sid)
            if sess:
                if party_id:
                    sess.setdefault("party", {})["party_id"] = party_id
                    sess["party"]["party_name"] = party_id
                if schema_id:
                    sess["schema_id"] = schema_id
                if doc_type:
                    sess.setdefault("document", {})["doc_info_type"] = doc_type
                _ss(sess)

        return {"id": sid}
    finally:
        pass  # keep file for document viewer


@router.get("/documents/{doc_id}/extraction-json")
@trace
def get_extraction_json(doc_id: str):
    """Return the full canonical extraction as downloadable JSON."""
    session = get_session(doc_id)
    if not session:
        raise HTTPException(404, f"Document not found: {doc_id}")

    doc = session.get("document", {})
    party = session.get("party", {})

    canonical = {}
    for f in session.get("fields", []):
        canonical[f.get("field_key")] = {
            "value": f.get("edited_value") or f.get("raw_value") or None,
            "confidence": f.get("confidence", 0),
            "source_key": f.get("raw_source"),
            "status": f.get("status"),
            "type": f.get("canonical_type"),
        }

    return {
        "session_id": doc_id,
        "document": {
            "filename": doc.get("filename"),
            "file_type": doc.get("file_type"),
            "doc_info_type": doc.get("doc_info_type"),
        },
        "party": {
            "party_id": party.get("party_id"),
            "party_name": party.get("party_name"),
        },
        "schema_id": session.get("schema_id"),
        "status": session.get("status"),
        "fields": canonical,
        "auto_approved": session.get("auto_approved", False),
    }


@router.get("/documents/{doc_id}/mapping")
@trace
def get_document_mapping(doc_id: str):
    """Return AI-proposed field mappings for a document.

    Response shape matches frontend expectation:
    { fields[], raw_text, party_name, sender, document_type, submitted_at }
    """
    session = get_session(doc_id)
    if not session:
        raise HTTPException(404, f"Document not found: {doc_id}")

    fields = []
    for f in session.get("fields", []):
        fields.append({
            "canonical_field": f.get("field_key"),
            "source_field": f.get("raw_source") or f.get("field_key"),
            "value": f.get("edited_value") or f.get("raw_value") or "",
            "confidence": f.get("confidence", 0),
            "status": f.get("status", "pending"),
            "issue": (
                "missing" if not (f.get("edited_value") or f.get("raw_value"))
                else (
                    "low_confidence"
                    if f.get("status") == "pending" and f.get("confidence", 0) < 0.85
                    else None
                )
            ),
            "ai_reasoning": f.get("ai_reasoning"),
            "canonical_type": f.get("canonical_type"),
            "required": f.get("required", False),
        })

    doc = session.get("document", {})
    party = session.get("party", {})

    # Build a text excerpt from the fields for raw_text
    raw_lines = []
    for f in session.get("fields", []):
        src = f.get("raw_source") or f.get("field_key", "")
        val = f.get("raw_value") or ""
        if val:
            raw_lines.append(f"{src}: {val}")

    return {
        "id": doc_id,
        "fields": fields,
        "raw_text": "\n".join(raw_lines),
        "party_name": party.get("party_name") or party.get("party_id") or "Unknown",
        "sender": party.get("party_id"),
        "document_type": doc.get("doc_info_type") or doc.get("doc_type") or "",
        "filename": doc.get("filename", ""),
        "file_type": doc.get("file_type", ""),
        "schema_id": session.get("schema_id", ""),
        "submitted_at": session.get("created_at"),
        "status": session.get("status"),
    }


class SaveDraftRequest(BaseModel):
    fields: dict[str, str]  # { canonical_field: value }


@router.post("/documents/{doc_id}/save")
@trace
def save_document_draft(doc_id: str, body: SaveDraftRequest):
    """Bulk-save field values on a document draft.

    Accepts { fields: { canonical_field: value } } and applies each
    as an 'edit' action to the review session.
    """
    session = get_session(doc_id)
    if not session:
        raise HTTPException(404, f"Document not found: {doc_id}")

    updated = 0
    for field_key, value in body.fields.items():
        result = update_field(doc_id, field_key, "edit", value)
        if result:
            updated += 1

    return {"saved": updated, "total": len(body.fields)}


@router.post("/documents/{doc_id}/reject")
@trace
def reject_document(doc_id: str):
    session = get_session(doc_id)
    if not session:
        raise HTTPException(404, f"Document not found: {doc_id}")
    reject_session(doc_id)
    return {"status": "rejected", "id": doc_id}


@router.post("/documents/{doc_id}/approve")
@trace
def approve_document(doc_id: str):
    session = get_session(doc_id)
    if not session:
        raise HTTPException(404, f"Document not found: {doc_id}")
    if session["status"] != "pending_review":
        raise HTTPException(400, f"Document already {session['status']}")
    profile = approve_session(doc_id)
    return {"status": "approved", "id": doc_id, "profile": profile}


# ═══════════════════════════════════════════════════════════════════════════════
#  Exceptions
# ═══════════════════════════════════════════════════════════════════════════════

@trace
def _sla_info(created_at_iso: str) -> dict:
    """Compute SLA percent and remaining time from created_at."""
    try:
        created = datetime.fromisoformat(created_at_iso)
    except (ValueError, TypeError):
        return {"sla_percent": 0, "sla_remaining": "unknown"}

    elapsed_min = (datetime.now() - created).total_seconds() / 60
    pct = min(100, int((elapsed_min / SLA_WINDOW_MINUTES) * 100))
    remaining_min = max(0, SLA_WINDOW_MINUTES - elapsed_min)

    if remaining_min <= 0:
        remaining_str = f"{int(-remaining_min + SLA_WINDOW_MINUTES)}min overdue"
    elif remaining_min < 60:
        remaining_str = f"{int(remaining_min)}min remaining"
    else:
        remaining_str = f"{int(remaining_min // 60)}h {int(remaining_min % 60)}min remaining"

    return {"sla_percent": pct, "sla_remaining": remaining_str}


@trace
def _document_excerpt(session: dict, max_lines: int = 8) -> str:
    """Build a short text excerpt from the session's fields."""
    lines = []
    for f in session.get("fields", [])[:max_lines]:
        src = f.get("raw_source") or f.get("field_key", "")
        val = f.get("edited_value") or f.get("raw_value") or "(missing)"
        lines.append(f"{src}: {val}")
    return "\n".join(lines)


@router.get("/exceptions")
@trace
def list_exceptions():
    """List all exception documents with SLA and excerpt info."""
    sessions = list_sessions()
    out = []
    for s in sessions:
        sla = _sla_info(s.get("created_at", ""))

        # Compute field-level issues
        fields = []
        full_session = get_session(s["session_id"])
        excerpt = ""
        reason = ""

        if full_session:
            excerpt = _document_excerpt(full_session)
            for f in full_session.get("fields", []):
                val = f.get("edited_value") or f.get("raw_value") or ""
                conf = f.get("confidence", 0)
                issue = None
                if not val:
                    issue = "missing"
                elif conf < 0.85 and f.get("status") == "pending":
                    issue = "low_confidence"
                fields.append({
                    "canonical_field": f.get("field_key"),
                    "source_field": f.get("raw_source"),
                    "value": val,
                    "confidence": conf,
                    "status": f.get("status"),
                    "issue": issue,
                })

            # Determine reason for exception
            null_count = sum(1 for f in fields if f["issue"] == "missing")
            low_count = sum(1 for f in fields if f["issue"] == "low_confidence")
            if null_count:
                reason = f"{null_count} missing field(s)"
            elif low_count:
                reason = f"{low_count} low-confidence field(s)"
            elif s.get("status") == "rejected":
                reason = "Rejected by reviewer"

        out.append({
            "id": s["session_id"],
            "title": f"{s.get('doc_info_type', 'Document')} #{s['session_id'][:4]}",
            "status": s["status"],
            "party_name": s.get("party_name") or s.get("party_id") or "Unknown party",
            "document_type": s.get("doc_info_type", ""),
            "created_at": s.get("created_at"),
            "sla_percent": sla["sla_percent"],
            "sla_remaining": sla["sla_remaining"],
            "document_excerpt": excerpt,
            "fields": fields,
            "reason": reason,
            "filename": s.get("filename", ""),
            "field_count": s.get("field_count", 0),
            "null_count": s.get("null_count", 0),
            "low_count": s.get("low_count", 0),
            "field_summary": s.get("field_summary", []),
            "auto_approved": s.get("auto_approved", False),
        })
    return out


@router.post("/exceptions/{exception_id}/reject")
@trace
def reject_exception(exception_id: str):
    session = get_session(exception_id)
    if not session:
        raise HTTPException(404, f"Exception not found: {exception_id}")
    reject_session(exception_id)
    return {"status": "rejected", "id": exception_id}


@router.post("/exceptions/{exception_id}/skip")
@trace
def skip_exception(exception_id: str):
    """Skip an exception for later review.

    Marks the session with a 'skipped_at' timestamp but keeps it in
    pending_review status so it shows up again later.
    """
    session = get_session(exception_id)
    if not session:
        raise HTTPException(404, f"Exception not found: {exception_id}")
    session["skipped_at"] = datetime.now().isoformat()
    session.setdefault("skip_count", 0)
    session["skip_count"] += 1
    _save_session(session)
    return {
        "status": "skipped",
        "id": exception_id,
        "skip_count": session["skip_count"],
    }
