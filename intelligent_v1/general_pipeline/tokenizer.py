"""
tokenizer.py — Stage 1: Ingest any file and produce a structured token dict.

Supports:
  - PDF (native text)  → word + bounding-box tokens per page (pdfplumber)
  - PDF (scanned/image) → OCR via pytesseract when native text is sparse
  - Image (png/jpg/tiff/bmp/webp) → OCR via pytesseract
  - CSV / TSV           → list of row dicts (pandas)
  - Excel (.xlsx/.xls)  → dict of sheet_name → list of row dicts (pandas)
  - Text / other        → line-by-line fallback

Standalone usage:
    python -m intelligent_v1.tokenizer <filepath> [--out tokens.json]
"""

import json, re, sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pdfplumber

SCALE = 2.0  # coordinate scale so boxes match ~1200-1700px width
OCR_WORD_THRESHOLD = 20  # if a PDF page has fewer words, try OCR

# ── File type detection ──────────────────────────────────────────────────────

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}

def detect_file_type(filepath: str) -> str:
    """Detect file type from name. PDF checked first (handles 'GP.xlsx.pdf')."""
    name = Path(filepath).name.lower()
    if name.endswith(".pdf"):
        return "pdf"
    ext = Path(name).suffix
    if ext in IMAGE_EXTS:
        return "image"
    if name.endswith(".csv"):
        return "csv"
    if name.endswith(".tsv"):
        return "tsv"
    if ".xlsx" in name or name.endswith(".xls"):
        return "excel"
    if ext in (".txt", ".log", ".json", ".xml", ".html", ".htm"):
        return "text"
    return "other"

# ── OCR helper (lazy-imported) ───────────────────────────────────────────────

def _ocr_image(image) -> list[dict]:
    """Run pytesseract on a PIL Image. Returns list of {text, x0, y0, x1, y1}."""
    try:
        import pytesseract
    except ImportError:
        return []
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    results = []
    for i, txt in enumerate(data["text"]):
        txt = txt.strip()
        if not txt:
            continue
        results.append({
            "text": txt,
            "x0": data["left"][i],
            "y0": data["top"][i],
            "x1": data["left"][i] + data["width"][i],
            "y1": data["top"][i] + data["height"][i],
            "conf": data["conf"][i],
        })
    return results

# ── PDF tokenization (native + OCR fallback) ─────────────────────────────────

def pdf_to_tokens(pdf_path: str) -> dict:
    """Convert a PDF into {pages: [{page, words, boxes, ...}]}.
    Uses pdfplumber for native text. Falls back to OCR if a page has < 20 words."""
    pdf = pdfplumber.open(pdf_path)
    pages = []
    for i, p in enumerate(pdf.pages):
        ws, bs = [], []
        # Try native text extraction first
        for w in p.extract_words():
            ws.append(w["text"])
            bs.append([int(w["x0"] * SCALE), int(w["top"] * SCALE),
                       int(w["x1"] * SCALE), int(w["bottom"] * SCALE)])

        # If sparse, attempt OCR on the rendered page image
        if len(ws) < OCR_WORD_THRESHOLD:
            try:
                img = p.to_image(resolution=200).original
                ocr = _ocr_image(img)
                if len(ocr) > len(ws):
                    ws = [r["text"] for r in ocr]
                    bs = [[int(r["x0"] * SCALE), int(r["y0"] * SCALE),
                           int(r["x1"] * SCALE), int(r["y1"] * SCALE)]
                          for r in ocr]
            except Exception:
                pass  # OCR unavailable or failed — keep native words

        pages.append({
            "page": i + 1, "page_image_path": "",
            "image_w": int(p.width * SCALE), "image_h": int(p.height * SCALE),
            "words": ws, "boxes": bs,
        })
    pdf.close()
    return {"source_pdf": str(pdf_path), "dpi": 144, "pages": pages}

# ── Image tokenization (pure OCR) ────────────────────────────────────────────

def image_to_tokens(image_path: str) -> dict:
    """Convert an image file to tokens via OCR."""
    from PIL import Image
    img = Image.open(image_path)
    w, h = img.size
    ocr = _ocr_image(img)
    ws = [r["text"] for r in ocr]
    bs = [[int(r["x0"] * SCALE), int(r["y0"] * SCALE),
           int(r["x1"] * SCALE), int(r["y1"] * SCALE)] for r in ocr]
    return {
        "source_image": str(image_path), "dpi": 200,
        "pages": [{
            "page": 1, "page_image_path": str(image_path),
            "image_w": int(w * SCALE), "image_h": int(h * SCALE),
            "words": ws, "boxes": bs,
        }],
    }

# ── CSV / TSV / Excel / Text extraction ───────────────────────────────────────

def extract_csv(filepath: str) -> dict:
    """Read CSV into {doc_type, fields, records}."""
    df = pd.read_csv(filepath)
    records = [{col: (None if pd.isna(row[col]) else row[col])
                for col in df.columns} for _, row in df.iterrows()]
    return {"doc_type": "csv",
            "fields": {"columns": list(df.columns), "row_count": len(df)},
            "records": records}

def extract_tsv(filepath: str) -> dict:
    """Read TSV (tab-separated) into {doc_type, fields, records}."""
    df = pd.read_csv(filepath, sep="\t")
    records = [{col: (None if pd.isna(row[col]) else row[col])
                for col in df.columns} for _, row in df.iterrows()]
    return {"doc_type": "tsv",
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
    if ftype == "pdf":      result = pdf_to_tokens(args.filepath)
    elif ftype == "image":  result = image_to_tokens(args.filepath)
    elif ftype == "csv":    result = extract_csv(args.filepath)
    elif ftype == "tsv":    result = extract_tsv(args.filepath)
    elif ftype == "excel":  result = extract_excel(args.filepath)
    else:                   result = extract_text(args.filepath)

    out = args.out or f"{Path(args.filepath).stem}_tokens.json"
    Path(out).write_text(json.dumps(result, indent=2, default=str,
                                     ensure_ascii=False), encoding="utf-8")
    print(f"Tokenized {ftype} → {out}")
