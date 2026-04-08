"""
orchestrator.py — Smart orchestrator with auto-prerequisite resolution.

Each stage can be called independently. If a stage is called on a raw file
instead of its expected input, the orchestrator automatically runs all
prerequisite stages first.

Stage dependency chain:
  tokenizer → classifier → field_extractor → layout_extractor → llm_phases
       1           2              3                  4               5

Entry points:
  run_pipeline(filepath)            — Full pipeline, all stages
  run_from_stage(stage, input)      — Run a single stage on pre-computed input
  run_up_to_stage(stage, filepath)  — Run from raw file up to (and including) a stage

Standalone usage:
  python -m final_general.orchestrator <filepath>                  # full pipeline
  python -m final_general.orchestrator <filepath> --stage classify # up to classifier
  python -m final_general.orchestrator tokens.json --only fields   # single stage
"""

import contextlib, io, json, os, sys, tempfile, time
from pathlib import Path

from .tokenizer import (
    detect_file_type, pdf_to_tokens, extract_csv, extract_excel,
    extract_text, page_lines,
)
from .classifier import classify_document, TokenPage, analyze_structure
from .field_extractor import extract_all_fields, normalise_label
from .layout_extractor import (
    run_extraction, extract_flat, extract_block_repeat,
    detect_table_start_y, extract_line_items_table,
)
from .llm_phases import (
    Tokens, make_client, phase_blueprint, phase_audit, phase_repair_fields,
)

# ── Stage names (in execution order) ─────────────────────────────────────────

STAGES = ["tokenize", "classify", "fields", "layout", "llm"]

def _stage_index(name: str) -> int:
    """Map a stage name (or prefix) to its index. Raises on unknown."""
    aliases = {
        "tokenize": 0, "token": 0, "tok": 0, "1": 0,
        "classify": 1, "class": 1, "cls": 1, "2": 1,
        "fields": 2, "field": 2, "extract_fields": 2, "3": 2,
        "layout": 3, "extract": 3, "table": 3, "4": 3,
        "llm": 4, "audit": 4, "repair": 4, "5": 4,
    }
    idx = aliases.get(name.lower())
    if idx is not None:
        return idx
    raise ValueError(f"Unknown stage: {name!r}. Valid: {STAGES}")


# ── Single-stage runners (no prerequisites, expects correct input) ────────────

def stage_tokenize(filepath: str) -> dict:
    """Stage 1: Detect file type and tokenize. Input: file path. Output: token dict."""
    ftype = detect_file_type(filepath)
    if ftype == "pdf":
        return {"_ftype": "pdf", "_tokens": pdf_to_tokens(filepath)}
    elif ftype == "csv":
        return {"_ftype": "csv", "_result": extract_csv(filepath)}
    elif ftype == "excel":
        return {"_ftype": "excel", "_result": extract_excel(filepath)}
    else:
        return {"_ftype": "text", "_result": extract_text(filepath)}


def stage_classify(token_data: dict) -> dict:
    """Stage 2: Classify document type. Input: tokenize output. Output: adds _doc_type."""
    td = token_data.get("_tokens")
    if td is None:
        # Non-PDF: already fully extracted at tokenize stage
        token_data["_doc_type"] = token_data["_ftype"]
        return token_data
    doc_type = classify_document(td)
    token_data["_doc_type"] = doc_type
    pages = [TokenPage(p) for p in td["pages"]]
    token_data["_pages"] = pages
    token_data["_structure"] = analyze_structure(pages)
    return token_data


def stage_fields(classified: dict) -> dict:
    """Stage 3: Extract header fields. Input: classify output. Output: adds _fields."""
    if classified["_ftype"] != "pdf":
        classified["_fields"] = classified.get("_result", {}).get("fields", {})
        return classified
    pages = classified["_pages"]
    fields = {}
    for page in pages:
        ty = detect_table_start_y(page)
        fields.update(extract_all_fields(page, ty))
    classified["_fields"] = fields
    return classified


def stage_layout(fielded: dict) -> dict:
    """Stage 4: Extract tables/blocks. Input: fields output. Output: adds _result."""
    if fielded["_ftype"] != "pdf":
        # CSV/Excel/text: already have result from tokenize
        return fielded
    td = fielded["_tokens"]
    tmp = tempfile.mkdtemp()
    tp = Path(tmp) / "tokens.json"
    tp.write_text(json.dumps(td))
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_extraction(str(tp))
    fielded["_result"] = result
    return fielded


def stage_llm(extracted: dict) -> dict:
    """Stage 5: LLM audit + repair. Input: layout output. Output: patches _result."""
    if extracted["_ftype"] != "pdf":
        extracted["_tokens_used"] = Tokens().to_dict()
        return extracted
    td = extracted["_tokens"]
    result = extracted["_result"]
    tk = Tokens()
    client, model = make_client()
    if client:
        bp = phase_blueprint(td, client, model, tk)
        extracted["_blueprint"] = bp
        audit = phase_audit(bp, result, td, client, model, tk)
        extracted["_audit"] = audit
        issues = audit.get("issues", [])
        if not audit.get("is_complete", True) and issues:
            af = [i for i in issues if i.get("type") == "missing_field"]
            if af:
                fp = phase_repair_fields(issues, td, result, client, model, tk)
                if fp:
                    for k, v in fp.items():
                        if v is not None:
                            result.setdefault("fields", {})[k] = v
                extracted["_repair"] = fp
    extracted["_tokens_used"] = tk.to_dict()
    return extracted


# Stage runner dispatch
_STAGE_FUNCS = [stage_tokenize, stage_classify, stage_fields, stage_layout, stage_llm]


# ── Auto-prerequisite runners ─────────────────────────────────────────────────

def run_up_to_stage(stage_name: str, filepath: str) -> dict:
    """Run from raw file up to and including the named stage.
    e.g. run_up_to_stage("fields", "invoice.pdf") runs tokenize → classify → fields."""
    target = _stage_index(stage_name)
    # Stage 0 (tokenize) takes a filepath
    data = _STAGE_FUNCS[0](filepath)
    # Stages 1+ take the output of the previous stage
    for i in range(1, target + 1):
        data = _STAGE_FUNCS[i](data)
    return data


def run_from_stage(stage_name: str, precomputed: dict) -> dict:
    """Run a single stage on already-computed input. No prerequisites.
    e.g. run_from_stage("classify", tokenize_output) runs only the classifier."""
    idx = _stage_index(stage_name)
    if idx == 0:
        raise ValueError("Use stage_tokenize(filepath) directly for stage 0")
    return _STAGE_FUNCS[idx](precomputed)


# ── Full pipeline (convenience) ───────────────────────────────────────────────

def run_pipeline(filepath: str) -> dict:
    """Run all stages and return a clean stage-by-stage results dict."""
    t0 = time.time()
    data = run_up_to_stage("llm", filepath)

    # Build clean output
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
        "phase1": {
            "name": "Algorithmic Extraction",
            "fields_count": len(result.get("fields", {})),
            "records_count": rec_count,
        },
        "phase2": data.get("_audit", {"name": "LLM Audit", "skipped": True}),
        "phase3": {"name": "LLM Repair",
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
    }
    return stages


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="Run the extraction pipeline (full or partial)")
    ap.add_argument("filepath", help="Input file or tokens.json")
    ap.add_argument("--stage", default=None,
                    help="Run up to this stage: tokenize, classify, fields, layout, llm")
    ap.add_argument("--only", default=None,
                    help="Run ONLY this stage (input must be pre-computed JSON)")
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    if args.only:
        # Single stage on pre-computed input
        precomputed = json.loads(Path(args.filepath).read_text(encoding="utf-8"))
        data = run_from_stage(args.only, precomputed)
        output = {k: v for k, v in data.items() if not k.startswith("_")}
        # Include key results
        if "_fields" in data:
            output["fields"] = data["_fields"]
        if "_doc_type" in data:
            output["doc_type"] = data["_doc_type"]
        if "_result" in data:
            output["extraction"] = data["_result"]
    elif args.stage:
        # Run from raw file up to a stage
        data = run_up_to_stage(args.stage, args.filepath)
        output = {}
        if "_ftype" in data:
            output["file_type"] = data["_ftype"]
        if "_doc_type" in data:
            output["doc_type"] = data["_doc_type"]
        if "_fields" in data:
            output["fields"] = data["_fields"]
        if "_result" in data:
            output["extraction"] = {k: v for k, v in data["_result"].items()
                                     if not k.startswith("_")}
        if "_tokens_used" in data:
            output["tokens"] = data["_tokens_used"]
    else:
        # Full pipeline
        stages = run_pipeline(args.filepath)
        output = stages
        ph0 = stages["phase0"]
        print(f"Type: {ph0['file_type']}"
              + (f" ({ph0['doc_type']})" if ph0.get('doc_type') else ""))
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
