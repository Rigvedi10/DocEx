"""
tokenizer.py — Stage 1: Ingest any file and produce a structured token dict.

Supports:
  - PDF  → word + bounding-box tokens per page (via pdfplumber)
  - CSV  → list of row dicts (via pandas)
  - Excel → dict of sheet_name → list of row dicts (via pandas)
  - Text  → line-by-line records

Standalone usage:
    python -m final_general.tokenizer <filepath> [--out tokens.json]
"""

import json, re, sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pdfplumber

# ── File type detection ──────────────────────────────────────────────────────

def detect_file_type(filepath: str) -> str:
    """Detect file type from name. PDF checked first (handles 'GP.xlsx.pdf')."""
    name = Path(filepath).name.lower()
    if name.endswith(".pdf"):         return "pdf"
    elif name.endswith(".csv"):       return "csv"
    elif ".xlsx" in name or name.endswith(".xls"): return "excel"
    elif name.endswith((".txt", ".log", ".json", ".xml", ".html", ".htm")):
        return "text"
    return "other"

# ── PDF tokenization ────────────────────────────────────────────────────────

SCALE = 2.0  # coordinate scale so boxes match ~1200-1700px width

def pdf_to_tokens(pdf_path: str) -> dict:
    """Convert a text-based PDF into {pages: [{page, words, boxes, ...}]}."""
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
            "image_w": int(p.width * SCALE), "image_h": int(p.height * SCALE),
            "words": ws, "boxes": bs,
        })
    pdf.close()
    return {"source_pdf": str(pdf_path), "dpi": 144, "pages": pages}

# ── CSV / Excel / Text extraction ────────────────────────────────────────────

def extract_csv(filepath: str) -> dict:
    """Read CSV into {doc_type, fields, records}."""
    df = pd.read_csv(filepath)
    records = []
    for _, row in df.iterrows():
        records.append({col: (None if pd.isna(row[col]) else row[col])
                        for col in df.columns})
    return {"doc_type": "csv",
            "fields": {"columns": list(df.columns), "row_count": len(df)},
            "records": records}

def extract_excel(filepath: str) -> dict:
    """Read Excel into {doc_type, fields, records} with all sheets."""
    xls = pd.ExcelFile(filepath)
    sheets = {}
    for name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=name).dropna(how="all")
        sheets[name] = [{col: (None if pd.isna(row[col]) else row[col])
                         for col in df.columns} for _, row in df.iterrows()]
    return {"doc_type": "excel",
            "fields": {"sheets": list(xls.sheet_names),
                        "total_rows": sum(len(v) for v in sheets.values())},
            "records": sheets}

def extract_text(filepath: str) -> dict:
    """Fallback: read as lines of text."""
    text = Path(filepath).read_text(encoding="utf-8", errors="replace")
    lines = text.strip().split("\n")
    return {"doc_type": "text",
            "fields": {"line_count": len(lines), "char_count": len(text)},
            "records": [{"line": i + 1, "text": l} for i, l in enumerate(lines)]}

# ── Helper: tokens → readable text lines ─────────────────────────────────────

def page_lines(page_dict: dict) -> list[str]:
    """Group tokens on one page into text lines by y-bucket."""
    rows: dict[int, list] = defaultdict(list)
    for w, b in zip(page_dict["words"], page_dict["boxes"]):
        rows[(b[1] // 10) * 10].append((b[0], w))
    return [" ".join(w for _, w in sorted(rows[y])) for y in sorted(rows)]

# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Tokenize any document")
    ap.add_argument("filepath")
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    ftype = detect_file_type(args.filepath)
    if ftype == "pdf":
        result = pdf_to_tokens(args.filepath)
    elif ftype == "csv":
        result = extract_csv(args.filepath)
    elif ftype == "excel":
        result = extract_excel(args.filepath)
    else:
        result = extract_text(args.filepath)

    out = args.out or f"{Path(args.filepath).stem}_tokens.json"
    Path(out).write_text(json.dumps(result, indent=2, default=str,
                                     ensure_ascii=False), encoding="utf-8")
    print(f"Tokenized {ftype} → {out}")
