"""
api.py — Stage 8: FastAPI endpoints wrapping the pipeline.

Endpoints:
  GET  /health     — LLM status check
  POST /extract    — Upload any file, get stage-by-stage extraction

Usage:
    uvicorn final_general.api:app --reload --port 8000
    # or from project root:
    uvicorn statistics_agent.final_general.api:app --reload --port 8000
"""

import json, os, re, sys, tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .tokenizer import detect_file_type
from .orchestrator import run_pipeline
from .llm_phases import make_client

app = FastAPI(title="Document Extraction Pipeline", version="3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health():
    """Check LLM availability and model."""
    client, model = make_client()
    return {"status": "ok",
            "llm_available": client is not None,
            "llm_model": model}

@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    """Upload any file (PDF/CSV/Excel/text) → stage-by-stage extraction."""
    # Save uploaded file preserving original name (needed for type detection)
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, file.filename)
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    try:
        stages = run_pipeline(tmp_path)
        stages["filename"] = file.filename
        # Clean non-serializable internals from extraction
        ext = stages.get("extraction", {})
        stages["extraction"] = {k: v for k, v in ext.items()
                                 if not k.startswith("_")}
        return JSONResponse(
            content=json.loads(json.dumps(stages, default=str)))
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("final_general.api:app", host="0.0.0.0", port=8000, reload=True)
