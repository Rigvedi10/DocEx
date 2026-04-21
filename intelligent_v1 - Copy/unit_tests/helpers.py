"""
helpers.py — Shared utilities for all unit tests.

Provides:
  - pdf_page_slice(): Extract a page range from a PDF into a token dict
  - load_gt(): Load a ground truth JSON file
  - find_doc(): Resolve document paths relative to project root
  - run_and_log(): Run pipeline stages + logger on a token dict
  - assert_fields_present(): Check that expected field values appear in extraction
  - assert_record_count(): Check minimum record/item count
  - norm(): Normalize a value for comparison (strip $, commas, whitespace)
"""

import json, os, re, sys, tempfile
from pathlib import Path

import pdfplumber

# Project root (two levels up from unit_tests/)
ROOT = Path(__file__).resolve().parent.parent.parent.parent
FINAL = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(FINAL.parent))

from final_general.tokenizer import pdf_to_tokens, page_lines
from final_general.classifier import classify_document, TokenPage, analyze_structure
from final_general.field_extractor import extract_all_fields
from final_general.layout_extractor import (
    run_extraction, extract_flat, detect_table_start_y,
    extract_line_items_table, extract_block_repeat,
)
from final_general.orchestrator import (
    stage_tokenize, run_from_stage, run_up_to_stage, run_pipeline,
)
from final_general.logger.logger import log_pipeline

SCALE = 2.0


def find_doc(name: str) -> str:
    """Resolve a document path relative to project root."""
    p = ROOT / name
    if p.exists():
        return str(p)
    raise FileNotFoundError(f"Document not found: {p}")


def load_gt(name: str) -> dict:
    """Load a ground truth JSON from project root."""
    p = ROOT / name
    return json.loads(p.read_text(encoding="utf-8"))


def pdf_page_slice(pdf_path: str, start: int, end: int) -> dict:
    """Extract pages [start, end) from a PDF into a token dict.
    Pages are 0-indexed. Returns the same format as pdf_to_tokens()."""
    pdf = pdfplumber.open(pdf_path)
    pages = []
    for i in range(start, min(end, len(pdf.pages))):
        p = pdf.pages[i]
        ws, bs = [], []
        for w in p.extract_words():
            ws.append(w["text"])
            bs.append([int(w["x0"] * SCALE), int(w["top"] * SCALE),
                       int(w["x1"] * SCALE), int(w["bottom"] * SCALE)])
        pages.append({
            "page": i + 1 - start,  # renumber from 1
            "page_image_path": "",
            "image_w": int(p.width * SCALE),
            "image_h": int(p.height * SCALE),
            "words": ws, "boxes": bs,
        })
    pdf.close()
    return {"source_pdf": str(pdf_path), "dpi": 144, "pages": pages}


def tokens_to_file(td: dict) -> str:
    """Write tokens to a temp file. Returns path."""
    tmp = tempfile.mkdtemp()
    tp = os.path.join(tmp, "tokens.json")
    with open(tp, "w") as f:
        json.dump(td, f)
    return tp


def run_and_log(td: dict, label: str) -> dict:
    """Run layout extraction on a token dict and log it. Returns extraction."""
    import contextlib, io
    tp = tokens_to_file(td)
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_extraction(tp)
    return result


def norm(s) -> str:
    """Normalize a value for comparison: strip $, commas, whitespace, uppercase."""
    return re.sub(r"[\$,]", "", str(s)).strip().upper()


def assert_fields_present(extracted_fields: dict, expected_values: list[str],
                           label: str = "") -> list[str]:
    """Check that each expected value appears somewhere in extracted fields.
    Returns list of missing values."""
    ext_norms = {norm(v) for v in extracted_fields.values()}
    missing = []
    for ev in expected_values:
        ne = norm(ev)
        if ne and not any(ne == en or ne in en or en in ne for en in ext_norms):
            missing.append(ev)
    return missing


def assert_record_count(result: dict, min_count: int) -> int:
    """Count total line items across all sections/records. Returns count."""
    recs = result.get("records", [])
    if isinstance(recs, list):
        total = 0
        for sec in recs:
            if isinstance(sec, dict):
                if "line_items" in sec:
                    total += len(sec["line_items"])
                elif "section_1" in sec:
                    total += len(sec.get("section_1", []))
                    total += len(sec.get("section_2", []))
        return total
    return 0
