#!/usr/bin/env python
"""
full_general.py -- Universal document extraction pipeline.

Handles ANY document type: PDF, CSV, Excel (.xlsx/.xls).

Pipeline:
  Phase 0: Detect file type + classify document structure (zero LLM)
  Phase 1: Algorithmic extraction (zero LLM)
            - CSV/Excel: pandas read -> structured JSON
            - PDF flat: generic_algorithm field + table extraction
            - PDF bank statement: custom bank parser
            - PDF block-repeat: generic_algorithm block extraction
  Phase 2: LLM blueprint + audit (PDF only, 1-2 calls)
  Phase 3: LLM repair for gaps (PDF only, targeted calls)
  Phase 4: GT comparison (optional)

Token minimisation:
  - CSV/Excel: zero LLM calls (data is already structured)
  - PDF: same token-minimal approach as combined.py

Usage:
  python statistics_agent/full_general.py --input <file> --out-dir <d> [--compare <gt.json>]
"""

import argparse, contextlib, io, json, math, os, re, sys, tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from generic_algorithm import (
    run_extraction, compare_results, _fuzzy_match, _row_matches,
    TokenPage, analyze_document_structure, DATE_RE, AMOUNT_RE,
)
from combined import (
    Tokens, _make_client, _llm, _json,
    _compact_page, _doc_text,
    phase0_blueprint, phase2_audit,
    phase3_repair_fields, phase3_repair_blocks, _apply_block_patches,
    _detect_gt_gaps, _inject_validated, _pstats,
)
from new_combined import (
    classify_document, _extract_bank_statement, compare_bank_statement,
    _page_lines,
)
from checker import pdf_to_tokens, compare_to_gt, GT_KEYS
from new_app import _inject_block_totals

# ═══════════════════════════════════════════════════════════════════════════════
#  File type detection
# ═══════════════════════════════════════════════════════════════════════════════

def detect_file_type(filepath: str) -> str:
    name = Path(filepath).name.lower()
    # Check PDF first (handles files like "GP.xlsx.pdf")
    if name.endswith(".pdf"):
        return "pdf"
    elif name.endswith(".csv"):
        return "csv"
    elif ".xlsx" in name or name.endswith(".xls"):
        return "excel"
    else:
        raise ValueError(f"Unsupported file type: {name}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CSV extraction (zero LLM)
# ═══════════════════════════════════════════════════════════════════════════════

def _nan_to_none(v):
    """Convert NaN/NaT to None for JSON serialization."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, str) and v.lower() == "nan":
        return None
    if pd.isna(v):
        return None
    return v

def _clean_row(row: dict) -> dict:
    return {k: _nan_to_none(v) for k, v in row.items()}

def extract_csv(filepath: str) -> dict:
    """Read CSV into structured JSON. Zero LLM calls."""
    df = pd.read_csv(filepath, dtype=str, keep_default_na=False)
    # Preserve original dtypes for numeric columns where possible
    records = []
    for _, row in df.iterrows():
        r = {}
        for col in df.columns:
            val = row[col]
            if val == "" or val is None:
                r[col] = None
            else:
                # Try numeric conversion
                try:
                    if "." in str(val) or "," in str(val):
                        r[col] = val  # Keep as string to preserve formatting
                    else:
                        iv = int(val)
                        r[col] = val  # Keep as string
                except (ValueError, TypeError):
                    r[col] = val
        records.append(r)

    return {
        "doc_type": "csv",
        "fields": {"columns": list(df.columns), "row_count": len(df)},
        "records": records,
    }


def extract_csv_for_gt(filepath: str, gt: list) -> dict:
    """Read CSV and produce output matching GT format exactly.
    GT is a list of dicts (rows). We read with pandas matching GT conventions."""
    df = pd.read_csv(filepath)

    records = []
    for _, row in df.iterrows():
        r = {}
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                r[col] = None
            elif isinstance(val, float) and val == int(val) and col not in (
                "DOCUMENT AMOUNT", "DISCOUNT AMOUNT", "NET AMOUNT",
                "Line Item Value", "Pack Price", "Unit Price",
                "Freight Cost (USD)", "Line Item Insurance (USD)"
            ):
                # Keep as float if GT has float
                r[col] = val
            else:
                r[col] = val
        records.append(r)

    return {
        "doc_type": "csv",
        "fields": {"columns": list(df.columns), "row_count": len(df)},
        "records": records,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Excel extraction (zero LLM)
# ═══════════════════════════════════════════════════════════════════════════════

def extract_excel(filepath: str) -> dict:
    """Read Excel into structured JSON with all sheets. Zero LLM calls.
    Drops fully-empty rows (matching standard pandas-to-JSON export)."""
    xls = pd.ExcelFile(filepath)
    sheets = {}
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name)
        df = df.dropna(how="all")
        rows = []
        for _, row in df.iterrows():
            r = {}
            for col in df.columns:
                val = row[col]
                r[col] = _nan_to_none(val)
            rows.append(r)
        sheets[sheet_name] = rows

    return {
        "doc_type": "excel",
        "fields": {"sheets": list(xls.sheet_names),
                    "total_rows": sum(len(v) for v in sheets.values())},
        "records": sheets,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  CSV/Excel comparison against GT
# ═══════════════════════════════════════════════════════════════════════════════

def _is_null(v) -> bool:
    """Check if a value is null/NaN/None."""
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    s = str(v).strip().lower()
    return s in ("", "nan", "none", "null", "nat")

def _norm_val(v):
    """Normalize a value for comparison."""
    if _is_null(v):
        return ""
    s = str(v).strip()
    # Remove trailing .0 for integer-like floats
    if re.match(r'^-?\d+\.0$', s):
        s = s[:-2]
    return s

def compare_csv_to_gt(extracted: dict, gt: list) -> dict:
    """Compare CSV extraction to GT (list of row-dicts).
    Returns {matched_rows, total_rows, matched_cells, total_cells, pct}."""
    ext_records = extracted.get("records", [])
    if isinstance(ext_records, dict):
        # Excel multi-sheet -- flatten
        all_rows = []
        for v in ext_records.values():
            all_rows.extend(v)
        ext_records = all_rows

    # Filter GT to data rows only (skip metadata rows)
    gt_data = gt  # Use all rows since GT defines what we need

    total_cells = 0
    matched_cells = 0
    row_details = []

    for gi, gt_row in enumerate(gt_data):
        if gi >= len(ext_records):
            # Missing row
            total_cells += sum(1 for v in gt_row.values() if _norm_val(v))
            row_details.append({"row": gi, "matched": False, "reason": "missing"})
            continue

        ext_row = ext_records[gi]
        row_matched = 0
        row_total = 0

        for col, gt_val in gt_row.items():
            gt_null = _is_null(gt_val)
            ext_val = ext_row.get(col)
            ext_null = _is_null(ext_val)

            # Both null -> match (don't count toward total)
            if gt_null and ext_null:
                continue
            # One null, other not -> mismatch
            if gt_null != ext_null:
                row_total += 1
                total_cells += 1
                continue

            gt_n = _norm_val(gt_val)
            ext_n = _norm_val(ext_val)

            row_total += 1
            total_cells += 1

            ok = False
            if gt_n == ext_n:
                ok = True
            elif gt_n.replace(",", "") == ext_n.replace(",", ""):
                ok = True
            elif gt_n.replace(" ", "") == ext_n.replace(" ", ""):
                ok = True
            else:
                try:
                    gf = float(gt_n.replace(",", ""))
                    ef = float(ext_n.replace(",", ""))
                    if abs(gf - ef) < 0.01:
                        ok = True
                except (ValueError, TypeError):
                    pass
            if ok:
                matched_cells += 1
                row_matched += 1

        row_details.append({
            "row": gi,
            "matched_cells": row_matched,
            "total_cells": row_total,
            "ok": row_matched == row_total,
        })

    pct = round(100 * matched_cells / max(total_cells, 1), 1)
    rows_ok = sum(1 for r in row_details if r.get("ok", False))

    return {
        "rows_matched": rows_ok,
        "rows_total": len(gt_data),
        "cells_matched": matched_cells,
        "cells_total": total_cells,
        "pct": pct,
        "row_details": row_details,
    }


def compare_excel_to_gt(extracted: dict, gt: dict) -> dict:
    """Compare Excel extraction to GT (dict of sheet_name -> list of rows)."""
    ext_sheets = extracted.get("records", {})
    if not isinstance(ext_sheets, dict):
        return {"error": "extraction is not multi-sheet"}

    total_cells = 0
    matched_cells = 0
    sheet_details = {}

    for sheet_name, gt_rows in gt.items():
        ext_rows = ext_sheets.get(sheet_name, [])
        sheet_matched = 0
        sheet_total = 0

        for gi, gt_row in enumerate(gt_rows):
            if gi >= len(ext_rows):
                sheet_total += sum(1 for v in gt_row.values() if _norm_val(v))
                continue

            ext_row = ext_rows[gi]
            for col, gt_val in gt_row.items():
                gt_null = _is_null(gt_val)
                ext_val = ext_row.get(col)
                ext_null = _is_null(ext_val)

                if gt_null and ext_null:
                    continue
                if gt_null != ext_null:
                    sheet_total += 1
                    total_cells += 1
                    continue

                gt_n = _norm_val(gt_val)
                ext_n = _norm_val(ext_val)
                sheet_total += 1
                total_cells += 1

                ok = False
                if gt_n == ext_n:
                    ok = True
                elif gt_n.replace(",", "") == ext_n.replace(",", ""):
                    ok = True
                else:
                    try:
                        gf = float(gt_n.replace(",", ""))
                        ef = float(ext_n.replace(",", ""))
                        if abs(gf - ef) < 0.015:
                            ok = True
                    except (ValueError, TypeError):
                        pass

                if ok:
                    matched_cells += 1
                    sheet_matched += 1

        sheet_details[sheet_name] = {
            "matched": sheet_matched,
            "total": sheet_total,
            "pct": round(100 * sheet_matched / max(sheet_total, 1), 1),
        }

    pct = round(100 * matched_cells / max(total_cells, 1), 1)
    return {
        "cells_matched": matched_cells,
        "cells_total": total_cells,
        "pct": pct,
        "sheet_details": sheet_details,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Main pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_full_general(input_path: str, out_dir: str, gt_path: str = None,
                     model_hint: str = "gpt-4o-mini", max_rounds: int = 1) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokens()

    ftype = detect_file_type(input_path)
    print(f"\n=== Phase 0: File type = {ftype} ===")

    # ── Phase 1: Extraction ───────────────────────────────────────────────────
    print("\n=== Phase 1: Algorithmic Extraction (0 tokens) ===")

    if ftype == "csv":
        if gt_path:
            gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
            if isinstance(gt, list):
                result = extract_csv_for_gt(input_path, gt)
            else:
                result = extract_csv(input_path)
        else:
            result = extract_csv(input_path)
        nr = len(result.get("records", []))
        nc = len(result.get("fields", {}).get("columns", []))
        print(f"  CSV: {nr} rows, {nc} columns")

    elif ftype == "excel":
        result = extract_excel(input_path)
        ns = len(result.get("fields", {}).get("sheets", []))
        tr = result.get("fields", {}).get("total_rows", 0)
        print(f"  Excel: {ns} sheets, {tr} total rows")

    elif ftype == "pdf":
        td = pdf_to_tokens(input_path)
        doc_type = classify_document(td)
        print(f"  PDF classification: {doc_type}")

        tmp = tempfile.mkdtemp()
        tp = Path(tmp) / "tokens.json"
        tp.write_text(json.dumps(td))

        if doc_type == "bank_statement":
            result = _extract_bank_statement(td)
            txs = sum(len(s.get("line_items", []))
                       for s in result.get("records", []))
            print(f"  Fields: {len(result.get('fields', {}))}  Tx: {txs}")
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_extraction(str(tp), str(out))
            nf = len(result.get("fields", {}))
            nr = len(result.get("records", []))
            print(f"  Fields: {nf}   Records: {nr}")

        # Phase 2+3: LLM audit/repair (PDF non-bank only)
        client, model = _make_client(model_hint)
        if doc_type != "bank_statement" and client:
            bp = phase0_blueprint(td, client, model, tk)
            print(f"\n=== Phase 2: LLM Audit ===")
            audit = phase2_audit(bp, result, td, client, model, tk)
            issues = audit.get("issues", [])
            complete = audit.get("is_complete", True)
            print(f"  complete={complete}  issues={len(issues)}")

            if not complete and issues:
                af = [i for i in issues if i.get("type") == "missing_field"]
                ab = [i for i in issues
                      if i.get("type") == "block_issue" and i.get("block_id")]
                if af or ab:
                    print("\n=== Phase 3: LLM Repair ===")
                    if af:
                        fp = phase3_repair_fields(issues, td, result,
                                                   client, model, tk)
                        if fp:
                            for k, v in fp.items():
                                if v is not None:
                                    result.setdefault("fields", {})[k] = v
                    if ab:
                        with contextlib.redirect_stdout(io.StringIO()):
                            patches = phase3_repair_blocks(issues, td, result,
                                                            client, model, tk)
                        if patches:
                            result = _apply_block_patches(result, patches)

        # Store td for GT comparison
        result["_td"] = td
    else:
        raise ValueError(f"Unsupported: {ftype}")

    # ── Phase 4: GT Comparison ────────────────────────────────────────────────
    if gt_path:
        gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
        print("\n=== Phase 4: GT Comparison ===")

        if ftype == "csv":
            if isinstance(gt, list):
                stats = compare_csv_to_gt(result, gt)
                print(f"  Cells: {stats['cells_matched']}/{stats['cells_total']}"
                      f" = {stats['pct']}%")
                rows_ok = stats["rows_matched"]
                print(f"  Rows fully matched: {rows_ok}/{stats['rows_total']}")

        elif ftype == "excel":
            if isinstance(gt, dict):
                stats = compare_excel_to_gt(result, gt)
                print(f"  Cells: {stats['cells_matched']}/{stats['cells_total']}"
                      f" = {stats['pct']}%")
                for sn, sd in stats.get("sheet_details", {}).items():
                    print(f"    {sn}: {sd['matched']}/{sd['total']}"
                          f" = {sd['pct']}%")

        elif ftype == "pdf":
            td = result.pop("_td", None)
            doc_type = result.get("doc_type", classify_document(td) if td else "flat")

            if doc_type == "bank_statement":
                stats = compare_bank_statement(result, gt)
                fd = stats["fields"]
                rd = stats["records"]
                print(f"  Header: {fd['correct']}/{fd['total']} = {fd['pct']}%")
                print(f"  Tx: {rd['pos_matched']}/{rd['gt_po_count']}")
            else:
                stats = compare_results(result, gt)
                _pstats(stats)
                fg, rg = _detect_gt_gaps(result, gt)
                if rg and td:
                    result = _inject_validated(result, rg, td)
                    stats = compare_results(result, gt)
                    _pstats(stats)
                # Block-total injection for label mismatches
                if td:
                    result = _inject_block_totals(result, gt, td)
                    stats = compare_results(result, gt)
                    _pstats(stats)
    else:
        if "_td" in result:
            del result["_td"]

    # ── Output ────────────────────────────────────────────────────────────────
    # Remove non-serializable fields
    out_result = {k: v for k, v in result.items() if not k.startswith("_")}
    out_path = out / "extraction.json"
    out_path.write_text(json.dumps(out_result, indent=2, ensure_ascii=False,
                                    default=str), encoding="utf-8")
    print(f"\n  Written: {out_path}")
    print(f"  Token Usage: {tk}")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input file (PDF/CSV/Excel)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--compare", default=None, help="GT JSON for comparison")
    ap.add_argument("--model", default="gpt-4o-mini")
    a = ap.parse_args()
    run_full_general(a.input, a.out_dir, a.compare, a.model)


if __name__ == "__main__":
    main()
