"""
logger.py — Stage-by-stage JSON logger for the extraction pipeline.

Runs each pipeline stage and saves its output as a separate JSON file
in a timestamped log directory. Captures:
  - tokenize.json   : raw tokens (words, boxes, page dimensions)
  - classify.json   : document type + structural analysis
  - fields.json     : extracted header key-value fields
  - layout.json     : tables, blocks, sections, line items
  - llm.json        : blueprint, audit results, repair patches
  - summary.json    : final extraction + token usage + timing

Usage:
    from final_general.logger.logger import log_pipeline
    log_dir = log_pipeline("invoice.pdf")

CLI:
    python -m final_general.logger.logger invoice.pdf [--out-dir logs/]
"""

import json, os, time
from datetime import datetime
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from final_general.orchestrator import (
    stage_tokenize, run_from_stage, run_pipeline, STAGES,
)


def _safe_serialize(obj):
    """Make any object JSON-serializable."""
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in obj.__dict__.items() if not k.startswith("_")}
    return str(obj)


def _write(path, data):
    """Write data to JSON, handling non-serializable types."""
    Path(path).write_text(
        json.dumps(data, indent=2, default=_safe_serialize, ensure_ascii=False),
        encoding="utf-8",
    )


def log_pipeline(filepath: str, out_dir: str = None) -> str:
    """Run the full pipeline and log each stage to a separate JSON file.

    Args:
        filepath: Path to the input document.
        out_dir:  Directory to write log files. Defaults to
                  final_general/logger/logs/<timestamp>_<filename>/

    Returns:
        Path to the log directory.
    """
    fname = Path(filepath).stem
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if out_dir is None:
        out_dir = str(Path(__file__).parent / "logs" / f"{ts}_{fname}")
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    log_meta = {"input_file": str(filepath), "timestamp": ts, "stages": {}}

    # ── Stage 1: Tokenize ────────────────────────────────────────────────────
    t1 = time.time()
    data = stage_tokenize(filepath)
    elapsed_tok = round(time.time() - t1, 3)

    tok_log = {"file_type": data.get("_ftype")}
    if "_tokens" in data:
        td = data["_tokens"]
        tok_log["pages"] = len(td.get("pages", []))
        tok_log["total_words"] = sum(len(p.get("words", [])) for p in td.get("pages", []))
        # Save full tokens separately (can be large)
        _write(os.path.join(out_dir, "tokenize_full.json"), td)
    elif "_result" in data:
        r = data["_result"]
        tok_log["doc_type"] = r.get("doc_type")
        recs = r.get("records", [])
        tok_log["record_count"] = len(recs) if isinstance(recs, list) else sum(len(v) for v in recs.values())
    tok_log["elapsed_s"] = elapsed_tok
    _write(os.path.join(out_dir, "tokenize.json"), tok_log)
    log_meta["stages"]["tokenize"] = tok_log

    # ── Stage 2: Classify ────────────────────────────────────────────────────
    t2 = time.time()
    data = run_from_stage("classify", data)
    elapsed_cls = round(time.time() - t2, 3)

    cls_log = {
        "doc_type": data.get("_doc_type"),
        "elapsed_s": elapsed_cls,
    }
    if "_structure" in data:
        s = data["_structure"]
        cls_log["block_anchor"] = s.block_anchor
        cls_log["block_count"] = s.block_count
    _write(os.path.join(out_dir, "classify.json"), cls_log)
    log_meta["stages"]["classify"] = cls_log

    # ── Stage 3: Fields ──────────────────────────────────────────────────────
    t3 = time.time()
    data = run_from_stage("fields", data)
    elapsed_fld = round(time.time() - t3, 3)

    fld_log = {
        "field_count": len(data.get("_fields", {})),
        "fields": data.get("_fields", {}),
        "elapsed_s": elapsed_fld,
    }
    _write(os.path.join(out_dir, "fields.json"), fld_log)
    log_meta["stages"]["fields"] = {"field_count": fld_log["field_count"], "elapsed_s": elapsed_fld}

    # ── Stage 4: Layout ──────────────────────────────────────────────────────
    t4 = time.time()
    data = run_from_stage("layout", data)
    elapsed_lay = round(time.time() - t4, 3)

    result = data.get("_result", {})
    recs = result.get("records", [])
    rec_count = len(recs) if isinstance(recs, list) else sum(len(v) for v in recs.values())
    lay_log = {
        "fields_count": len(result.get("fields", {})),
        "records_count": rec_count,
        "extraction": {k: v for k, v in result.items() if not k.startswith("_")},
        "elapsed_s": elapsed_lay,
    }
    _write(os.path.join(out_dir, "layout.json"), lay_log)
    log_meta["stages"]["layout"] = {"fields_count": lay_log["fields_count"],
                                     "records_count": rec_count, "elapsed_s": elapsed_lay}

    # ── Stage 5: LLM ─────────────────────────────────────────────────────────
    t5 = time.time()
    data = run_from_stage("llm", data)
    elapsed_llm = round(time.time() - t5, 3)

    llm_log = {
        "tokens_used": data.get("_tokens_used", {}),
        "elapsed_s": elapsed_llm,
    }
    if "_blueprint" in data:
        llm_log["blueprint"] = data["_blueprint"]
    if "_audit" in data:
        llm_log["audit"] = data["_audit"]
    if "_repair" in data:
        llm_log["repair"] = data["_repair"]
    _write(os.path.join(out_dir, "llm.json"), llm_log)
    log_meta["stages"]["llm"] = {"tokens_used": llm_log["tokens_used"], "elapsed_s": elapsed_llm}

    # ── Summary ──────────────────────────────────────────────────────────────
    total_elapsed = round(time.time() - t0, 2)
    final_result = data.get("_result", {})
    summary = {
        "input_file": str(filepath),
        "file_type": data.get("_ftype"),
        "doc_type": data.get("_doc_type"),
        "total_fields": len(final_result.get("fields", {})),
        "total_records": rec_count,
        "tokens_used": data.get("_tokens_used", {}),
        "total_elapsed_s": total_elapsed,
        "stage_times": {
            "tokenize": elapsed_tok,
            "classify": elapsed_cls,
            "fields": elapsed_fld,
            "layout": elapsed_lay,
            "llm": elapsed_llm,
        },
    }
    _write(os.path.join(out_dir, "summary.json"), summary)
    log_meta["summary"] = summary

    print(f"Logged {len(log_meta['stages'])} stages to {out_dir}/")
    print(f"  Type: {data.get('_ftype')}/{data.get('_doc_type')}  "
          f"Fields: {summary['total_fields']}  Records: {rec_count}  "
          f"LLM tokens: {summary['tokens_used'].get('total', 0)}  "
          f"Elapsed: {total_elapsed}s")

    return out_dir


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Log pipeline stages to JSON files")
    ap.add_argument("filepath", help="Input document")
    ap.add_argument("--out-dir", default=None, help="Log output directory")
    args = ap.parse_args()
    log_pipeline(args.filepath, args.out_dir)
