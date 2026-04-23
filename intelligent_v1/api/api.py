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

from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Body, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from pydantic import BaseModel

from ..general_pipeline.tokenizer import detect_file_type
from ..general_pipeline.orchestrator import run_pipeline, run_up_to_stage, STAGES
from ..general_pipeline.llm_phases import make_client
from ..general_pipeline.human_review import (
    get_session, list_sessions, update_field, bulk_accept,
    approve_session, reject_session, get_final_extraction,
)
from ..logger.trace import trace

app = FastAPI(
    title="Intelligent Document Extraction Pipeline", version="5.0",
    description="Universal extraction with human-in-the-loop review. "
                "Supports PDF (native + scanned), images, CSV, TSV, Excel.")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


_UPLOADS_DIR = Path(__file__).parent.parent / "review_sessions" / "uploads"


@trace
def _save_upload(file: UploadFile, content: bytes) -> str:
    """Persist the upload under review_sessions/uploads/ so later endpoints
    (e.g. /review/{id}/document, /review/{id}/tokens) can serve it back.
    Names colliding with an existing file get a numeric suffix."""
    _UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    name = file.filename or "upload.bin"
    target = _UPLOADS_DIR / name
    if target.exists():
        stem, suffix = Path(name).stem, Path(name).suffix
        i = 1
        while (_UPLOADS_DIR / f"{stem}_{i}{suffix}").exists():
            i += 1
        target = _UPLOADS_DIR / f"{stem}_{i}{suffix}"
    target.write_bytes(content)
    return str(target)


# ═══════════════════════════════════════════════════════════════════════════════
#  Extraction endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
@trace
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
@trace
async def extract(
    file: UploadFile = File(...),
    party_id: Optional[str] = Form(None),
    doc_type: Optional[str] = Form(None),
    schema_id: Optional[str] = Form(None),
    x_submitter: Optional[str] = Header(None),
    x_sender_email: Optional[str] = Header(None),
):
    """Upload any file → full pipeline (stages 1-7) + review session (stage 8).

    Optional form fields override the auto-detected party, document type,
    and canonical schema. These propagate into the review session and the
    saved LayoutProfile after approval.
    """
    content = await file.read()
    tmp_path = _save_upload(file, content)
    try:
        ctx = {}
        if x_submitter:    ctx["submitter"] = x_submitter
        if x_sender_email: ctx["sender_email"] = x_sender_email
        if party_id:       ctx["submitter"] = party_id  # party_id wins over header
        if doc_type:       ctx["doc_info_type"] = doc_type
        if schema_id:      ctx["schema_id"] = schema_id

        stages = run_pipeline(tmp_path, **ctx)
        stages["filename"] = file.filename
        ext = stages.get("extraction", {})
        stages["extraction"] = {k: v for k, v in ext.items()
                                 if not k.startswith("_")}

        # Cache tokens as a sidecar next to the session JSON so
        # /review/{id}/tokens can serve them instantly. The tokens were
        # already computed in stage 1 of the pipeline — we just persist
        # them. No second tokenization pass.
        sid = stages.get("review", {}).get("session_id")
        tokens_in_mem = stages.pop("_tokens_data", None)
        if sid and tokens_in_mem is not None:
            try:
                _tokens_sidecar_path(sid).write_text(
                    json.dumps(tokens_in_mem, default=str), encoding="utf-8"
                )
            except Exception:
                pass  # sidecar is a perf optimisation, not required

        # If the caller forced a party_id/schema_id/doc_type, make sure
        # the session JSON reflects those even if the pipeline auto-detected
        # something else (so approval saves a profile under the right key).
        if sid and (party_id or schema_id or doc_type):
            from ..general_pipeline.human_review import (
                get_session, _save_session,
            )
            sess = get_session(sid)
            if sess:
                if party_id:
                    sess.setdefault("party", {})["party_id"] = party_id
                    sess["party"]["party_name"] = party_id
                if schema_id:
                    sess["schema_id"] = schema_id
                if doc_type:
                    sess.setdefault("document", {})["doc_info_type"] = doc_type
                _save_session(sess)

        return JSONResponse(
            content=json.loads(json.dumps(stages, default=str)))
    finally:
        # Keep the uploaded file — it's needed by /review/{id}/document
        # and /review/{id}/tokens for the viewer + tracing.
        pass


@app.post("/extract/up-to/{stage}")
@trace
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
        # Keep the uploaded file — it's needed by /review/{id}/document
        # and /review/{id}/tokens for the viewer + tracing.
        pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Review endpoints (human-in-the-loop)
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/review")
@trace
def review_list():
    """List all review sessions with status summary."""
    return list_sessions()


@app.get("/review/{session_id}")
@trace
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
@trace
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
@trace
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
@trace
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
@trace
def review_reject(session_id: str):
    """Reject the review session. No profile is saved."""
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")
    reject_session(session_id)
    return {"status": "rejected"}


@app.get("/review/{session_id}/final")
@trace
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
#  Schema listing (for profile-creation dropdown)
# ═══════════════════════════════════════════════════════════════════════════════


@trace
def _schema_summary(s) -> dict:
    """Serialize a CanonicalSchema for the frontend."""
    @trace
    def _field(f):
        return {
            "field_key": f.field_key,
            "type": f.type,
            "required_for_delivery": f.required_for_delivery,
            "confidence_threshold": f.confidence_threshold,
            "validation_rules": list(f.validation_rules or []),
            "normalize": f.normalize,
        }
    line_items = list(getattr(s, "line_item_fields", []) or [])
    return {
        "schema_id": s.schema_id,
        "doc_info_type": s.doc_info_type,
        "version": s.version,
        "field_count": len(s.fields),
        "line_item_field_count": len(line_items),
        "fields": [_field(f) for f in s.fields],
        "line_item_fields": [_field(f) for f in line_items],
        "has_source_json_schema": bool(getattr(s, "source_json_schema", None)),
    }


@app.get("/api/schemas")
@trace
def list_schemas():
    """Return every canonical schema on disk with its fields summarised."""
    from ..schema.schema import schema_store
    return [_schema_summary(s) for s in schema_store.list_all()]


@app.get("/api/schemas/{schema_id}")
@trace
def get_schema(schema_id: str):
    """Return a single schema (latest version)."""
    from ..schema.schema import schema_store
    s = schema_store.get(schema_id)
    if not s:
        raise HTTPException(404, f"Schema not found: {schema_id}")
    return _schema_summary(s)


@app.post("/api/schemas", status_code=201)
@trace
def create_schema(body: dict):
    """Create a new canonical schema.

    Body shape::

        {
            "schema_id": "remittance_v1",
            "doc_info_type": "REMITTANCE",
            "fields": [
                {"field_key": "total", "type": "currency",
                 "required_for_delivery": true, "confidence_threshold": 0.85,
                 "validation_rules": ["format_numeric", "range_positive"]}
            ]
        }

    Alternatively, pass a full JSON Schema (Draft 2020-12) under
    ``json_schema`` — it will be converted into canonical fields via
    ``JsonSchemaAdapter``. When ``json_schema`` is provided, ``fields``
    is ignored.
    """
    from ..schema.schema import schema_store, CanonicalSchema, CanonicalField

    schema_id = (body.get("schema_id") or "").strip()
    if not schema_id:
        raise HTTPException(422, "schema_id is required")
    if schema_store.get(schema_id):
        raise HTTPException(409, f"Schema {schema_id!r} already exists")

    doc_info_type = (body.get("doc_info_type") or "").strip()
    version = int(body.get("version") or 1)

    # Path 1: caller supplied a full JSON Schema — adapt it.
    json_schema = body.get("json_schema")
    if json_schema:
        if not isinstance(json_schema, dict):
            raise HTTPException(422, "json_schema must be an object")
        from ..schema.json_schema_adapter import JsonSchemaAdapter
        try:
            adapter = JsonSchemaAdapter(schema_id, json_schema)
            canonical = adapter.to_canonical_schema(version=version)
            line_item_canonical = adapter.line_item_canonical_schema()
        except Exception as e:
            raise HTTPException(422, f"Could not adapt json_schema: {e}")
        if not canonical.fields:
            raise HTTPException(
                422,
                "json_schema produced no header fields — "
                "check that it has top-level `properties` "
                "or a `header` object",
            )
        line_item_fields = (
            line_item_canonical.fields if line_item_canonical else []
        )
        schema = CanonicalSchema(
            schema_id=schema_id,
            doc_info_type=doc_info_type or canonical.doc_info_type,
            version=version,
            fields=canonical.fields,
            line_item_fields=line_item_fields,
            source_json_schema=json_schema,
        )
        schema_store.save(schema)
        return _schema_summary(schema)

    # Path 2: explicit fields list.
    fields = []
    for f in body.get("fields", []) or []:
        try:
            fields.append(CanonicalField(**f))
        except Exception as e:
            raise HTTPException(422, f"Invalid field: {e}")

    schema = CanonicalSchema(
        schema_id=schema_id,
        doc_info_type=doc_info_type,
        version=version,
        fields=fields,
    )
    schema_store.save(schema)
    return _schema_summary(schema)


@app.delete("/api/schemas/{schema_id}")
@trace
def delete_schema(schema_id: str):
    """Remove a canonical schema (every version) from the store.

    Always succeeds when the schema exists. Any LayoutProfile that
    referenced the deleted schema is LEFT WITH A DANGLING ``schema_id``
    — the response lists them under ``orphaned_profiles`` so the
    caller can reassign / clean up downstream.
    """
    from ..schema.schema import schema_store
    from ..general_pipeline.store import profile_store

    if not schema_store.get(schema_id):
        raise HTTPException(404, f"Schema not found: {schema_id}")

    dependents = [
        p.party_id for p in profile_store.list()
        if p.schema_id == schema_id
    ]
    schema_store.delete(schema_id)
    return {"deleted": schema_id, "orphaned_profiles": dependents}


@app.post("/api/schemas/{schema_id}/clone", status_code=201)
@trace
def clone_schema(schema_id: str, body: dict):
    """Clone an existing schema under a new ``schema_id`` (and optionally
    a new ``doc_info_type``). Copies every field verbatim.

    Body::

        {
            "new_schema_id": "purchase_order_forestry",
            "doc_info_type": "FORESTRY_PO"   # optional; defaults to source
        }

    This is the "one field-set, many doc types" workflow: the source
    schema keeps its original ``doc_info_type``, and the clone gets a
    fresh id plus whatever label the caller passed in.
    """
    from ..schema.schema import schema_store, CanonicalSchema

    source = schema_store.get(schema_id)
    if not source:
        raise HTTPException(404, f"Schema not found: {schema_id}")

    new_id = (body.get("new_schema_id") or "").strip()
    if not new_id:
        raise HTTPException(422, "new_schema_id is required")
    if new_id == schema_id:
        raise HTTPException(422, "new_schema_id must differ from source")
    if schema_store.get(new_id):
        raise HTTPException(409, f"Schema {new_id!r} already exists")

    doc_info_type = body.get("doc_info_type")
    if doc_info_type is None or not str(doc_info_type).strip():
        doc_info_type = source.doc_info_type
    else:
        doc_info_type = str(doc_info_type).strip()

    clone = CanonicalSchema(
        schema_id=new_id,
        doc_info_type=doc_info_type,
        version=1,
        fields=[f.model_copy(deep=True) for f in source.fields],
        line_item_fields=[
            f.model_copy(deep=True)
            for f in (source.line_item_fields or [])
        ],
        source_json_schema=source.source_json_schema,
    )
    schema_store.save(clone)
    return _schema_summary(clone)


@app.put("/api/schemas/{schema_id}")
@trace
def update_schema(schema_id: str, body: dict):
    """Replace the fields list (and optionally doc_info_type) of a schema.

    Body::

        {
            "doc_info_type": "INVOICE",     # optional
            "fields": [ ... same shape as create ... ]
        }
    """
    from ..schema.schema import schema_store, CanonicalSchema, CanonicalField

    existing = schema_store.get(schema_id)
    if not existing:
        raise HTTPException(404, f"Schema not found: {schema_id}")

    raw_fields = body.get("fields")
    fields = existing.fields
    if raw_fields is not None:
        fields = []
        for f in raw_fields:
            try:
                fields.append(CanonicalField(**f))
            except Exception as e:
                raise HTTPException(422, f"Invalid field: {e}")

    updated = CanonicalSchema(
        schema_id=existing.schema_id,
        doc_info_type=body.get("doc_info_type", existing.doc_info_type),
        version=existing.version,
        fields=fields,
        line_item_fields=list(existing.line_item_fields or []),
        source_json_schema=existing.source_json_schema,
    )
    schema_store.save(updated)
    return _schema_summary(updated)


@app.post("/api/profiles", status_code=201)
@trace
def create_profile(body: dict):
    """Create an empty LayoutProfile for a party.

    Body::

        {
            "party_id": "acme_corp",
            "doc_info_type": "INVOICE",      # optional
            "schema_id": "standard_invoice", # optional
            "file_type": "pdf"               # optional, default pdf
        }

    The profile is created with no anchor mappings — the reviewer will
    populate them by uploading a sample document and approving the
    review (the approval flow auto-promotes mappings into this profile).
    """
    from ..general_pipeline.store import profile_store
    from ..general_pipeline.models import LayoutProfile

    party_id = (body.get("party_id") or "").strip()
    if not party_id:
        raise HTTPException(422, "party_id is required")
    if profile_store.get(party_id):
        raise HTTPException(409, f"Profile already exists for {party_id!r}")

    profile = LayoutProfile(
        party_id=party_id,
        profile_id=f"{party_id.lower().replace(' ', '_')}_empty",
        doc_info_type=(body.get("doc_info_type") or "").strip(),
        schema_id=(body.get("schema_id") or "").strip() or None,
        file_type=(body.get("file_type") or "pdf").strip(),
    )
    profile_store.put(profile)
    return {
        "party_id": profile.party_id,
        "profile_id": profile.profile_id,
        "doc_info_type": profile.doc_info_type,
        "schema_id": profile.schema_id,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Document serving endpoints (for frontend viewer)
# ═══════════════════════════════════════════════════════════════════════════════

UPLOADS_DIR = Path(__file__).parent.parent / "review_sessions" / "uploads"


@app.get("/review/{session_id}/document")
@trace
def review_document(session_id: str):
    """Serve the original uploaded document file for the review viewer.

    Looks up the source_filepath stored in the session JSON. If the
    original path no longer exists, falls back to review_sessions/uploads/.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    filename = session.get("document", {}).get("filename", "")
    src = session.get("source_filepath", "")

    # Try the stored path first, then uploads dir
    for candidate in [src, str(UPLOADS_DIR / filename)]:
        p = Path(candidate)
        if p.exists() and p.is_file():
            media = "application/pdf"
            low = p.name.lower()
            if low.endswith(".png"):
                media = "image/png"
            elif low.endswith((".jpg", ".jpeg")):
                media = "image/jpeg"
            elif low.endswith((".tiff", ".tif")):
                media = "image/tiff"
            elif low.endswith((".xlsx",)):
                media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            elif low.endswith((".csv",)):
                media = "text/csv"
            return FileResponse(str(p), media_type=media, filename=filename)

    raise HTTPException(404, f"Document file not found for session {session_id}")


@trace
def _tokens_sidecar_path(session_id: str) -> Path:
    """Sidecar file path where tokens are cached alongside the session."""
    from ..general_pipeline.human_review import SESSIONS_DIR
    return SESSIONS_DIR / f"{session_id}.tokens.json"


@app.get("/review/{session_id}/tokens")
@trace
def review_tokens(session_id: str):
    """Return tokenized text with bounding boxes for the source document.

    Tokens are cached as a sidecar JSON file ({session_id}.tokens.json)
    that is written during /extract. This endpoint reads the cache; it
    only falls back to re-tokenising the source document if the sidecar
    is missing (older sessions, manual recovery).
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    # Fast path: serve cached tokens
    sidecar = _tokens_sidecar_path(session_id)
    if sidecar.exists():
        try:
            return JSONResponse(
                content=json.loads(sidecar.read_text(encoding="utf-8"))
            )
        except Exception:
            pass  # fall through to re-tokenise on corruption

    # Slow fallback: re-run the tokenizer and cache the result
    filename = session.get("document", {}).get("filename", "")
    ftype = session.get("document", {}).get("file_type", "")
    src = session.get("source_filepath", "")

    doc_path = None
    for candidate in [src, str(UPLOADS_DIR / filename)]:
        p = Path(candidate)
        if p.exists() and p.is_file():
            doc_path = str(p)
            break
    if not doc_path:
        raise HTTPException(404, f"Document file not found for session {session_id}")

    from ..general_pipeline.tokenizer import pdf_to_tokens, image_to_tokens
    try:
        if ftype == "pdf":
            tokens = pdf_to_tokens(doc_path)
        elif ftype == "image":
            tokens = image_to_tokens(doc_path)
        else:
            tokens = {"pages": []}
    except Exception as e:
        raise HTTPException(500, f"Token extraction failed: {e}")

    # Persist so subsequent opens skip the tokenizer entirely
    try:
        sidecar.write_text(
            json.dumps(tokens, default=str), encoding="utf-8"
        )
    except Exception:
        pass  # cache-write failure should not break the response

    return JSONResponse(content=json.loads(json.dumps(tokens, default=str)))


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("intelligent_v1.api:app", host="0.0.0.0", port=8000, reload=True)
