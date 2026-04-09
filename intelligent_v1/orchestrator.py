"""
orchestrator.py — Smart orchestrator with auto-prerequisite resolution.

Each stage can be called independently. If a stage is called on a raw file
instead of its expected input, the orchestrator automatically runs all
prerequisite stages first.

Stage dependency chain (8 stages):
  tokenize → classify → party_id → profile → fields → layout → llm → review
      1          2          3          4         5        6       7       8

Stages 1-7 are synchronous (algorithmic + LLM).
Stage 8 (review) is asynchronous — it creates a review session that a human
interacts with via API endpoints.

Entry points:
  run_pipeline(filepath, **ctx)     — Run stages 1-7, return results + review session
  run_from_stage(stage, input)      — Run a single stage on pre-computed input
  run_up_to_stage(stage, filepath)  — Run from raw file up to a stage

Standalone usage:
  python -m intelligent_v1.orchestrator <filepath>
  python -m intelligent_v1.orchestrator <filepath> --stage fields
  python -m intelligent_v1.orchestrator <filepath> --submitter acme-corp
"""

import contextlib, io, json, os, sys, tempfile, time
from pathlib import Path

from .tokenizer import (
    detect_file_type, pdf_to_tokens, image_to_tokens,
    extract_csv, extract_tsv, extract_excel, extract_text, page_lines,
)
from .classifier import classify_document, TokenPage, analyze_structure
from .field_extractor import (
    extract_all_fields, extract_all_fields_with_confidence, normalise_label,
)
from .layout_extractor import (
    run_extraction, extract_flat, extract_block_repeat,
    detect_table_start_y, extract_line_items_table,
)
from .llm_phases import (
    Tokens, make_client, phase_blueprint, phase_audit, phase_repair_fields,
)
from .party_identifier import stage_party_id
from .layout_profiler import stage_layout_profile
from .human_review import create_session as _create_review_session

# ── Stage names (in execution order) ─────────────────────────────────────────

STAGES = ["tokenize", "classify", "party_id", "profile", "fields", "layout", "llm", "review"]

def _stage_index(name: str) -> int:
    """Map a stage name (or alias) to its index. Raises on unknown."""
    aliases = {
        "tokenize": 0, "token": 0, "tok": 0, "1": 0,
        "classify": 1, "class": 1, "cls": 1, "2": 1,
        "party_id": 2, "party": 2, "sender": 2, "3": 2,
        "profile": 3, "layout_profile": 3, "4": 3,
        "fields": 4, "field": 4, "extract_fields": 4, "5": 4,
        "layout": 5, "extract": 5, "table": 5, "6": 5,
        "llm": 6, "audit": 6, "repair": 6, "7": 6,
        "review": 7, "human": 7, "hitl": 7, "8": 7,
    }
    idx = aliases.get(name.lower())
    if idx is not None:
        return idx
    raise ValueError(f"Unknown stage: {name!r}. Valid: {STAGES}")


# ── Single-stage runners ─────────────────────────────────────────────────────

def stage_tokenize(filepath: str) -> dict:
    """Stage 1: Detect file type and tokenize."""
    ftype = detect_file_type(filepath)
    if ftype == "pdf":
        return {"_ftype": "pdf", "_tokens": pdf_to_tokens(filepath),
                "_source": filepath}
    elif ftype == "image":
        return {"_ftype": "image", "_tokens": image_to_tokens(filepath),
                "_source": filepath}
    elif ftype == "csv":
        return {"_ftype": "csv", "_result": extract_csv(filepath),
                "_source": filepath}
    elif ftype == "tsv":
        return {"_ftype": "tsv", "_result": extract_tsv(filepath),
                "_source": filepath}
    elif ftype == "excel":
        return {"_ftype": "excel", "_result": extract_excel(filepath),
                "_source": filepath}
    else:
        return {"_ftype": "text", "_result": extract_text(filepath),
                "_source": filepath}


def stage_classify(data: dict) -> dict:
    """Stage 2: Classify document type."""
    td = data.get("_tokens")
    if td is None:
        data["_doc_type"] = data["_ftype"]
        return data
    doc_type = classify_document(td)
    data["_doc_type"] = doc_type
    pages = [TokenPage(p) for p in td["pages"]]
    data["_pages"] = pages
    data["_structure"] = analyze_structure(pages)
    return data


# stage_party_id is imported from party_identifier.py
# stage_layout_profile is imported from layout_profiler.py


def stage_fields(data: dict) -> dict:
    """Stage 5: Extract header fields with confidence scores."""
    if data["_ftype"] not in ("pdf", "image"):
        data["_fields"] = data.get("_result", {}).get("fields", {})
        data["_fields_schema"] = {}
        return data
    pages = data["_pages"]
    fields = {}
    schema = {}
    for page in pages:
        ty = detect_table_start_y(page)
        fields.update(extract_all_fields(page, ty))
        schema.update(extract_all_fields_with_confidence(page, ty))
    data["_fields"] = fields
    data["_fields_schema"] = schema
    return data


def stage_layout(data: dict) -> dict:
    """Stage 6: Extract tables/blocks."""
    if data["_ftype"] not in ("pdf", "image"):
        return data
    td = data["_tokens"]
    tmp = tempfile.mkdtemp()
    tp = Path(tmp) / "tokens.json"
    tp.write_text(json.dumps(td))
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_extraction(str(tp))
    data["_result"] = result
    return data


def stage_llm(data: dict) -> dict:
    """Stage 7: LLM audit + repair."""
    if data["_ftype"] not in ("pdf", "image"):
        data["_tokens_used"] = Tokens().to_dict()
        return data
    td = data["_tokens"]
    result = data["_result"]
    tk = Tokens()
    client, model = make_client()
    if client:
        bp = phase_blueprint(td, client, model, tk)
        data["_blueprint"] = bp
        audit = phase_audit(bp, result, td, client, model, tk)
        data["_audit"] = audit
        issues = audit.get("issues", [])
        if not audit.get("is_complete", True) and issues:
            af = [i for i in issues if i.get("type") == "missing_field"]
            if af:
                fp = phase_repair_fields(issues, td, result, client, model, tk)
                if fp:
                    for k, v in fp.items():
                        if v is not None:
                            result.setdefault("fields", {})[k] = v
                data["_repair"] = fp
    data["_tokens_used"] = tk.to_dict()
    return data


# ── Stage runner dispatch ─────────────────────────────────────────────────────

# Context kwargs that stage_party_id needs (submitter, sender_email)
_PIPELINE_CTX: dict = {}

def _run_stage(idx: int, data):
    """Dispatch to the right stage function."""
    if idx == 0:
        return stage_tokenize(data)  # data is a filepath here
    elif idx == 1:
        return stage_classify(data)
    elif idx == 2:
        return stage_party_id(data,
                              submitter=_PIPELINE_CTX.get("submitter"),
                              sender_email=_PIPELINE_CTX.get("sender_email"))
    elif idx == 3:
        return stage_layout_profile(data)
    elif idx == 4:
        return stage_fields(data)
    elif idx == 5:
        return stage_layout(data)
    elif idx == 6:
        return stage_llm(data)
    elif idx == 7:
        # Review is a no-op in the stage chain — it just marks that the
        # pipeline reached review stage. Actual review happens via API.
        data["_review_ready"] = True
        return data
    raise ValueError(f"Invalid stage index: {idx}")


# ── Auto-prerequisite runners ─────────────────────────────────────────────────

def run_up_to_stage(stage_name: str, filepath: str, **ctx) -> dict:
    """Run from raw file up to and including the named stage.
    Pass submitter= or sender_email= as context for party identification."""
    global _PIPELINE_CTX
    _PIPELINE_CTX = ctx
    target = _stage_index(stage_name)
    data = _run_stage(0, filepath)
    for i in range(1, target + 1):
        data = _run_stage(i, data)
    return data


def run_from_stage(stage_name: str, precomputed: dict, **ctx) -> dict:
    """Run a single stage on already-computed input."""
    global _PIPELINE_CTX
    _PIPELINE_CTX = ctx
    idx = _stage_index(stage_name)
    if idx == 0:
        raise ValueError("Use stage_tokenize(filepath) directly for stage 0")
    return _run_stage(idx, precomputed)


# ── Full pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(filepath: str, **ctx) -> dict:
    """Run all 8 stages. Returns clean stage-by-stage results dict.

    Stages 1-7 run synchronously. Stage 8 (review) creates an async
    review session — the reviewer interacts via API endpoints.

    Optional context kwargs:
      submitter    — HTTP header token for party identification
      sender_email — Forwarding email address for party identification
    """
    t0 = time.time()
    data = run_up_to_stage("llm", filepath, **ctx)

    result = data.get("_result", {})
    recs = result.get("records", [])
    rec_count = (len(recs) if isinstance(recs, list)
                 else sum(len(v) for v in recs.values()))

    stages = {
        "phase0": {
            "name": "Classification",
            "file_type": data.get("_ftype", "unknown"),
            "doc_type": data.get("_doc_type", "unknown"),
            "filename": Path(filepath).name,
        },
        "phase1_party": data.get("_party", {"party_id": None}),
        "phase1_profile": ({"profile_id": data["_profile"]["profile_id"]}
                           if data.get("_profile") else {"matched": False}),
        "phase2": {
            "name": "Algorithmic Extraction",
            "fields_count": len(result.get("fields", {})),
            "records_count": rec_count,
        },
        "phase3_audit": data.get("_audit", {"name": "LLM Audit", "skipped": True}),
        "phase3_repair": {"name": "LLM Repair",
                          **({"fields_added": list((data.get("_repair") or {}).keys())}
                             if data.get("_repair") else {"skipped": True})},
        "phase4": {
            "name": "Output Summary",
            "fields_count": len(result.get("fields", {})),
            "records_count": rec_count,
        },
        "tokens": data.get("_tokens_used", Tokens().to_dict()),
        "elapsed": round(time.time() - t0, 2),
        "extraction": {k: v for k, v in result.items() if not k.startswith("_")},
        "fields_schema": data.get("_fields_schema", {}),
    }

    # Stage 8: Create a review session for human-in-the-loop
    review = _create_review_session(stages)
    stages["review"] = {
        "session_id": review["session_id"],
        "status": review["status"],
        "field_count": len(review["fields"]),
        "review_url": f"/review/{review['session_id']}",
    }
    return stages


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="Run the extraction pipeline (full or partial)")
    ap.add_argument("filepath", help="Input file or tokens.json")
    ap.add_argument("--stage", default=None,
                    help=f"Run up to this stage: {', '.join(STAGES)}")
    ap.add_argument("--only", default=None,
                    help="Run ONLY this stage (input must be pre-computed JSON)")
    ap.add_argument("--submitter", default=None,
                    help="Submitter token for party identification")
    ap.add_argument("--email", default=None,
                    help="Sender email for party identification")
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    ctx = {}
    if args.submitter:
        ctx["submitter"] = args.submitter
    if args.email:
        ctx["sender_email"] = args.email

    if args.only:
        precomputed = json.loads(Path(args.filepath).read_text(encoding="utf-8"))
        data = run_from_stage(args.only, precomputed, **ctx)
        output = {}
        for k in ("_ftype", "_doc_type", "_fields", "_fields_schema",
                   "_party", "_profile"):
            if k in data:
                output[k.lstrip("_")] = data[k]
        if "_result" in data:
            output["extraction"] = {k: v for k, v in data["_result"].items()
                                     if not k.startswith("_")}
    elif args.stage:
        data = run_up_to_stage(args.stage, args.filepath, **ctx)
        output = {}
        for k in ("_ftype", "_doc_type", "_fields", "_fields_schema",
                   "_party", "_profile", "_tokens_used"):
            if k in data:
                output[k.lstrip("_")] = data[k]
        if "_result" in data:
            output["extraction"] = {k: v for k, v in data["_result"].items()
                                     if not k.startswith("_")}
    else:
        stages = run_pipeline(args.filepath, **ctx)
        output = stages
        ph = stages["phase0"]
        print(f"Type: {ph['file_type']} ({ph['doc_type']})")
        print(f"Party: {stages['phase1_party'].get('party_id', 'unknown')}")
        print(f"Fields: {stages['phase4']['fields_count']}  "
              f"Records: {stages['phase4']['records_count']}")
        print(f"LLM tokens: {stages['tokens']['total']}")
        print(f"Elapsed: {stages['elapsed']}s")

    if args.out:
        Path(args.out).write_text(
            json.dumps(output, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8")
        print(f"Written: {args.out}")
    elif args.stage or args.only:
        print(json.dumps(output, indent=2, default=str)[:3000])
