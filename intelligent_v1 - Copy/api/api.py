"""
api.py — FastAPI endpoints for the intelligent extraction pipeline.

Extraction endpoints:
  GET  /health                — LLM status + supported types
  POST /extract               — Upload file → full pipeline + review session
  POST /extract/up-to/{stage} — Upload file → run up to a specific stage

Review endpoints (human-in-the-loop):
  GET  /review                      — List all review sessions
  GET  /review/{id}                 — Get a review session (mapping screen data)
  PUT  /review/{id}/field/{key}     — Accept/reject/edit one field
  POST /review/{id}/bulk-accept     — Auto-accept fields above a confidence threshold
  POST /review/{id}/approve         — Approve session → save layout profile
  POST /review/{id}/reject          — Reject session
  GET  /review/{id}/final           — Get final extraction with human corrections

Usage:
    uvicorn intelligent_v1.api:app --reload --port 8000
"""

import json, os, tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..general_pipeline.tokenizer import detect_file_type
from ..general_pipeline.orchestrator import run_pipeline, run_up_to_stage, STAGES
from ..general_pipeline.llm_phases import make_client
from ..general_pipeline.human_review import (
    get_session, list_sessions, update_field, bulk_accept,
    approve_session, reject_session, get_final_extraction,
)

app = FastAPI(
    title="Intelligent Document Extraction Pipeline", version="5.0",
    description="Universal extraction with human-in-the-loop review. "
                "Supports PDF (native + scanned), images, CSV, TSV, Excel.")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


def _save_upload(file: UploadFile, content: bytes) -> str:
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, file.filename)
    with open(tmp_path, "wb") as f:
        f.write(content)
    return tmp_path


# ═══════════════════════════════════════════════════════════════════════════════
#  Extraction endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    client, model = make_client()
    return {
        "status": "ok",
        "llm_available": client is not None,
        "llm_model": model,
        "supported_types": ["pdf", "image (png/jpg/tiff)", "csv", "tsv",
                             "excel (xlsx/xls)", "text"],
        "stages": STAGES,
    }


@app.post("/extract")
async def extract(
    file: UploadFile = File(...),
    x_submitter: Optional[str] = Header(None),
    x_sender_email: Optional[str] = Header(None),
):
    """Upload any file → full pipeline (stages 1-7) + review session (stage 8).

    Returns the extraction results plus a review session_id for human review.
    Use the /review/{session_id} endpoints to inspect and correct fields.
    """
    content = await file.read()
    tmp_path = _save_upload(file, content)
    try:
        ctx = {}
        if x_submitter:    ctx["submitter"] = x_submitter
        if x_sender_email: ctx["sender_email"] = x_sender_email

        stages = run_pipeline(tmp_path, **ctx)
        stages["filename"] = file.filename
        ext = stages.get("extraction", {})
        stages["extraction"] = {k: v for k, v in ext.items()
                                 if not k.startswith("_")}
        return JSONResponse(
            content=json.loads(json.dumps(stages, default=str)))
    finally:
        try: os.unlink(tmp_path)
        except OSError: pass


@app.post("/extract/up-to/{stage}")
async def extract_up_to(
    stage: str,
    file: UploadFile = File(...),
    x_submitter: Optional[str] = Header(None),
    x_sender_email: Optional[str] = Header(None),
):
    """Upload a file → run pipeline up to a specific stage (no review session)."""
    content = await file.read()
    tmp_path = _save_upload(file, content)
    try:
        ctx = {}
        if x_submitter:    ctx["submitter"] = x_submitter
        if x_sender_email: ctx["sender_email"] = x_sender_email

        data = run_up_to_stage(stage, tmp_path, **ctx)
        output = {"filename": file.filename, "stage": stage}
        for k in ("_ftype", "_doc_type", "_fields", "_fields_schema",
                   "_party", "_profile", "_tokens_used"):
            if k in data: output[k.lstrip("_")] = data[k]
        if "_result" in data:
            output["extraction"] = {k: v for k, v in data["_result"].items()
                                     if not k.startswith("_")}
        return JSONResponse(
            content=json.loads(json.dumps(output, default=str)))
    finally:
        try: os.unlink(tmp_path)
        except OSError: pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Review endpoints (human-in-the-loop)
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/review")
def review_list():
    """List all review sessions with status summary."""
    return list_sessions()


@app.get("/review/{session_id}")
def review_get(session_id: str):
    """Get a review session — the mapping screen data.

    Returns all fields with their values, confidences, bounding boxes,
    and AI reasoning. The reviewer uses this to accept/reject/edit fields.
    Each field has:
      - field_key, raw_value, confidence, bounding_box
      - ai_reasoning (why the AI extracted this value)
      - status (pending/accepted/rejected/edited)
      - edited_value (set when status is 'edited')
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")
    return JSONResponse(content=json.loads(json.dumps(session, default=str)))


class FieldUpdate(BaseModel):
    action: str   # "accept" | "reject" | "edit"
    value: Optional[str] = None  # required when action is "edit"


@app.put("/review/{session_id}/field/{field_key}")
def review_update_field(session_id: str, field_key: str, body: FieldUpdate):
    """Accept, reject, or edit a single field.

    Actions:
      - accept: Mark this field as correct
      - reject: Mark this field as incorrect (will be excluded from final output)
      - edit:   Replace the value (provide 'value' in request body)
    """
    if body.action not in ("accept", "reject", "edit"):
        raise HTTPException(400, "action must be 'accept', 'reject', or 'edit'")
    if body.action == "edit" and not body.value:
        raise HTTPException(400, "value is required when action is 'edit'")

    result = update_field(session_id, field_key, body.action, body.value)
    if result is None:
        raise HTTPException(404, f"Field {field_key!r} not found in session {session_id}")
    return result


class BulkAcceptRequest(BaseModel):
    min_confidence: float = 0.90


@app.post("/review/{session_id}/bulk-accept")
def review_bulk_accept(session_id: str, body: BulkAcceptRequest = BulkAcceptRequest()):
    """Auto-accept all pending fields at or above a confidence threshold.

    Default threshold: 0.90 (accepts colon-label and dollar-value extractions,
    leaves gap-split and contextual extractions for manual review).
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")
    count = bulk_accept(session_id, body.min_confidence)
    return {"accepted": count, "threshold": body.min_confidence}


@app.post("/review/{session_id}/approve")
def review_approve(session_id: str):
    """Approve the review session.

    This:
      1. Marks the session as approved
      2. Saves a layout profile to profile_layouts/ with the accepted fields
         and minimum confidence thresholds
      3. Future documents from the same party will use this profile
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")
    if session["status"] != "pending_review":
        raise HTTPException(400, f"Session already {session['status']}")

    profile = approve_session(session_id)
    return {"status": "approved", "profile": profile}


@app.post("/review/{session_id}/reject")
def review_reject(session_id: str):
    """Reject the review session. No profile is saved."""
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")
    reject_session(session_id)
    return {"status": "rejected"}


@app.get("/review/{session_id}/final")
def review_final(session_id: str):
    """Get the final extraction with all human corrections applied.

    Edited values replace originals. Rejected fields are removed.
    Only available for approved sessions.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    extraction = get_final_extraction(session_id)
    return JSONResponse(content=json.loads(json.dumps(extraction, default=str)))


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("intelligent_v1.api:app", host="0.0.0.0", port=8000, reload=True)
