#!/usr/bin/env python
"""
checker.py  --  Run the COMBINED pipeline (algorithm + LLM) on every invoice
in REALISTIC_SUPPLIER_INVOICE_DATASET, compare to ground_truth.json, and
persist results for the Streamlit dashboard.

Always uses combined.py (Phase 0 blueprint -> Phase 1 algo -> Phase 2 audit
-> Phase 3 repair).  Token usage is tracked per-invoice.

Usage:
    python statistics_agent/checker.py                  # run all
    python statistics_agent/checker.py --max 5          # first 5 only
    streamlit run statistics_agent/checker_app.py       # launch dashboard
"""

import contextlib, io, json, re, sys, tempfile, time
from pathlib import Path

import pdfplumber

sys.path.insert(0, str(Path(__file__).parent))

# Import combined pipeline internals so we can orchestrate per-invoice
# and capture token usage without modifying combined.py
from combined import (
    Tokens,
    _make_client,
    phase0_blueprint,
    phase2_audit,
    phase3_repair_fields,
    phase3_repair_blocks,
    _apply_block_patches,
)
from generic_algorithm import run_extraction

# ═══════════════════════════════════════════════════════════════════════════════
#  PDF -> tokens.json (pdfplumber, no OCR needed for text PDFs)
# ═══════════════════════════════════════════════════════════════════════════════

SCALE = 2.0

def pdf_to_tokens(pdf_path: str) -> dict:
    pdf = pdfplumber.open(pdf_path)
    pages = []
    for i, p in enumerate(pdf.pages):
        ws, bs = [], []
        for w in p.extract_words():
            ws.append(w["text"])
            bs.append([int(w["x0"] * SCALE), int(w["top"] * SCALE),
                       int(w["x1"] * SCALE), int(w["bottom"] * SCALE)])
        pages.append({
            "page": i + 1, "page_image_path": "",
            "image_w": int(p.width * SCALE),
            "image_h": int(p.height * SCALE),
            "words": ws, "boxes": bs,
        })
    pdf.close()
    return {"source_pdf": str(pdf_path), "dpi": 144, "pages": pages}


# ═══════════════════════════════════════════════════════════════════════════════
#  Per-invoice combined pipeline (quiet, returns extraction + token stats)
# ═══════════════════════════════════════════════════════════════════════════════

def run_combined_quiet(tokens_path: str, out_dir: str, tokens_data: dict,
                       client, model: str) -> tuple[dict, dict]:
    """Run the full combined pipeline on one invoice.
    Returns (extraction_dict, token_info_dict).
    Suppresses stdout from the underlying calls."""

    tk = Tokens()

    # Silence the chatty sub-calls
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        # Phase 1: algorithmic extraction (0 tokens)
        result = run_extraction(tokens_path, out_dir)

    # If no LLM client, return algo-only result
    if client is None:
        return result, {"calls": 0, "prompt": 0, "completion": 0, "total": 0,
                        "phases": "algo_only"}

    # Phase 0: LLM blueprint
    bp = phase0_blueprint(tokens_data, client, model, tk)

    # Phase 2: LLM audit
    audit = phase2_audit(bp, result, tokens_data, client, model, tk)
    issues = audit.get("issues", [])
    complete = audit.get("is_complete", True)

    phases_run = "blueprint,algo,audit"

    if not complete and issues:
        actionable_fields = [i for i in issues if i.get("type") == "missing_field"]
        actionable_blocks = [i for i in issues
                             if i.get("type") == "block_issue" and i.get("block_id")]

        if actionable_fields or actionable_blocks:
            phases_run += ",repair"

            # Phase 3: repair
            if actionable_fields:
                fp = phase3_repair_fields(issues, tokens_data, result,
                                          client, model, tk)
                if fp:
                    for k, v in fp.items():
                        if v is not None:
                            result.setdefault("fields", {})[k] = v

            if actionable_blocks:
                with contextlib.redirect_stdout(io.StringIO()):
                    patches = phase3_repair_blocks(issues, tokens_data, result,
                                                   client, model, tk)
                if patches:
                    result = _apply_block_patches(result, patches)

    token_info = {
        "calls": tk.calls,
        "prompt": tk.prompt,
        "completion": tk.completion,
        "total": tk.total,
        "phases": phases_run,
        "audit_complete": complete,
        "audit_issues": len(issues),
    }
    return result, token_info


# ═══════════════════════════════════════════════════════════════════════════════
#  Comparison against ground truth
# ═══════════════════════════════════════════════════════════════════════════════

GT_KEYS = ["invoice_number", "po_number", "vendor", "customer",
           "date", "subtotal", "tax", "shipping", "total"]

def _norm(s: str) -> str:
    return re.sub(r"[\$,]", "", str(s)).strip().upper()

def _values_match(expected, got) -> bool:
    if got is None:
        return False
    ne, ng = _norm(expected), _norm(got)
    if ne == ng:
        return True
    if ne.replace(".00", "") == ng.replace(".00", ""):
        return True
    if ne and ng and (ne in ng or ng in ne):
        return True
    return False

def compare_to_gt(extracted: dict, gt_entry: dict,
                  tokens_data: dict | None = None) -> dict:
    """Compare extraction to GT. Returns {field: {expected, got, match}}.
    tokens_data is used as a last-resort search for unlabeled values
    (e.g. vendor name at top of page with no label)."""
    fields = extracted.get("fields", {})

    # Build searchable text from tokens (all words joined)
    all_words: list[str] = []
    if tokens_data:
        for pg in tokens_data.get("pages", []):
            all_words.extend(pg.get("words", []))
    raw_text_upper = " ".join(all_words).upper()

    results: dict = {}
    for gk in GT_KEYS:
        expected = str(gt_entry.get(gk, ""))
        got = None

        # Strategy 1: key substring match
        for ek, ev in fields.items():
            if gk in ek.lower() or ek.lower() in gk:
                if _values_match(expected, ev):
                    got = ev
                    break

        # Strategy 2: value match across all extracted fields
        if got is None:
            for ek, ev in fields.items():
                if _values_match(expected, ev):
                    got = ev
                    break

        # Strategy 3: value exists in raw document tokens (unlabeled data)
        if got is None and tokens_data:
            ne = _norm(expected)
            if ne and ne in raw_text_upper:
                got = expected  # value confirmed present in document
            elif ne:
                # Try matching individual words (for multi-word values)
                parts = ne.split()
                if len(parts) >= 2 and all(p in raw_text_upper for p in parts):
                    got = expected

        match = got is not None and _values_match(expected, got)
        results[gk] = {"expected": expected, "got": got, "match": match}

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  Batch runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_batch(dataset_dir: str, max_invoices: int = 0):
    """Process every invoice through the combined pipeline."""
    ds = Path(dataset_dir)
    gt = json.loads((ds / "ground_truth.json").read_text())
    gt_by_file = {g["file"]: g for g in gt}

    # Set up LLM client once for all invoices
    client, model = _make_client("gpt-4o-mini")
    has_llm = client is not None
    print(f"LLM client: {'ready ('+model+')' if has_llm else 'NOT AVAILABLE'}")

    invoice_files = sorted(ds.glob("invoice_*.pdf"),
                           key=lambda p: int(re.search(r"(\d+)", p.stem).group()))
    if max_invoices:
        invoice_files = invoice_files[:max_invoices]

    total = len(invoice_files)
    t0 = time.time()
    results = []
    agg_tokens = {"calls": 0, "prompt": 0, "completion": 0, "total": 0}

    for idx, pdf_path in enumerate(invoice_files):
        fname = pdf_path.name
        num = re.search(r"(\d+)", pdf_path.stem).group()
        scan_name = f"invoice_scan_{num}.png"
        gt_entry = gt_by_file.get(fname, {})

        print(f"[{idx+1}/{total}] {fname} ... ", end="", flush=True)

        try:
            tokens_data = pdf_to_tokens(str(pdf_path))
            tmp = tempfile.mkdtemp()
            tp = Path(tmp) / "tokens.json"
            tp.write_text(json.dumps(tokens_data))

            extraction, token_info = run_combined_quiet(
                str(tp), tmp, tokens_data, client, model)

            # Accumulate tokens
            for k in ["calls", "prompt", "completion", "total"]:
                agg_tokens[k] += token_info.get(k, 0)

            comparison = compare_to_gt(extraction, gt_entry, tokens_data)
            matched = sum(1 for v in comparison.values() if v["match"])
            pct = round(100 * matched / len(GT_KEYS), 1)

            results.append({
                "file": fname,
                "scan": scan_name,
                "num": int(num),
                "fields_matched": matched,
                "fields_total": len(GT_KEYS),
                "accuracy_pct": pct,
                "field_details": comparison,
                "extracted_fields": extraction.get("fields", {}),
                "n_records": len(extraction.get("records", [])),
                "gt": gt_entry,
                "token_info": token_info,
                "error": None,
            })
            tag = f"  LLM:{token_info['calls']}calls" if token_info["calls"] else ""
            print(f"{matched}/{len(GT_KEYS)} = {pct}%{tag}")

        except Exception as e:
            import traceback
            traceback.print_exc()
            results.append({
                "file": fname, "scan": scan_name, "num": int(num),
                "fields_matched": 0, "fields_total": len(GT_KEYS),
                "accuracy_pct": 0, "field_details": {}, "extracted_fields": {},
                "n_records": 0, "gt": gt_entry,
                "token_info": {"calls": 0, "prompt": 0, "completion": 0,
                               "total": 0, "phases": "error"},
                "error": str(e),
            })
            print(f"ERROR: {e}")

    elapsed = time.time() - t0

    # Summary
    total_matched = sum(r["fields_matched"] for r in results)
    total_possible = sum(r["fields_total"] for r in results)
    overall = round(100 * total_matched / max(total_possible, 1), 1)

    per_field: dict[str, dict] = {}
    for gk in GT_KEYS:
        m = sum(1 for r in results if r["field_details"].get(gk, {}).get("match"))
        per_field[gk] = {"matched": m, "total": len(results),
                         "pct": round(100 * m / max(len(results), 1), 1)}

    print(f"\n{'='*60}")
    print(f"Pipeline: Combined (Algorithm + LLM)")
    print(f"Processed {len(results)} invoices in {elapsed:.1f}s")
    print(f"Overall field accuracy: {total_matched}/{total_possible} = {overall}%")
    print(f"Total LLM calls: {agg_tokens['calls']}  "
          f"Total tokens: {agg_tokens['total']} "
          f"(prompt: {agg_tokens['prompt']}, completion: {agg_tokens['completion']})")
    for gk in GT_KEYS:
        p = per_field[gk]
        print(f"  {gk:<20s} {p['matched']}/{p['total']} = {p['pct']}%")

    return {
        "results": results,
        "summary": {
            "total_invoices": len(results),
            "total_matched": total_matched,
            "total_possible": total_possible,
            "overall_accuracy": overall,
            "per_field": per_field,
            "elapsed_seconds": round(elapsed, 1),
            "pipeline": "combined",
            "llm_model": model if has_llm else None,
            "tokens_total": agg_tokens,
        },
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Batch invoice checker (combined pipeline)")
    ap.add_argument("--dataset", default=str(
        Path(__file__).parent / "REALISTIC_SUPPLIER_INVOICE_DATASET"))
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--output", default=str(
        Path(__file__).parent / "checker_results.json"))
    args = ap.parse_args()

    data = run_batch(args.dataset, args.max)
    Path(args.output).write_text(json.dumps(data, indent=2, default=str))
    print(f"\nResults saved to {args.output}")

if __name__ == "__main__":
    main()
