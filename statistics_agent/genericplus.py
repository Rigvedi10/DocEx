#!/usr/bin/env python3
"""
statistics_agent/genericplus.py

Enhanced generic pipeline with 5 structural signals for document-agnostic
header field identification — no hardcoded field names, no hardcoded anchors.

Signals:
  1. Token uniqueness  — tokens appearing exactly once are likely header values;
                         tokens appearing >=2 times are likely table-cell values
                         and are removed from extracted header fields post-hoc.
  2. Colon-label hints — tokens ending in ':' reliably mark header label/value pairs;
                         injected as explicit hints in the header-extraction prompt.
  3. y-position split  — first row with >=3 tokens spanning >=400px is treated as the
                         table header row; only tokens ABOVE this y are sent to the
                         Phase 1 (header) LLM, dramatically reducing noise.
  4. Column regex hints — column names matching qty/price/amount patterns get regex
                          validation hints injected into the record-extraction prompt.
  5. Modal row gap      — most common y-gap in the table region is computed and
                          reported; consistent spacing confirms repeating rows and
                          is included as context in the record prompt.

Two-phase approach:
  Phase 1: Header extraction   — header-region tokens only (above table_start_y)
  Phase 2: Record extraction   — full tokens + column type validation hints

Usage:
    python statistics_agent/genericplus.py --pdf path/to/invoice.pdf
    python statistics_agent/genericplus.py --pdf invoice_13.pdf --out-dir results/inv13plus
    python statistics_agent/genericplus.py --tokens tokens.json \\
        --base-plan combined_plan.json --base-extraction extraction.json
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import requests
except ImportError:
    print("ERROR: install requests:  pip install requests", file=sys.stderr)
    raise

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT         = Path(__file__).resolve().parent.parent
CHUNKEDPLUSA = Path(__file__).resolve().parent / "final_output" / "chunkedplusa.py"
EXTRACT_PY   = ROOT / "extract.py"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GROQ_API_KEY  = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY", "")
GROQ_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL     = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS    = 8192
TEMPERATURE   = 0.2

REF_PLAN_CHARS    = 1500
NO_REF_STRATEGIES = {"d", "e", "f"}
ROW_Y_TOLERANCE   = 5

BATCHES = [["a", "b"], ["c", "d"], ["e", "f"]]

# Signal 3 thresholds
TABLE_MIN_TOKENS = 3    # min tokens in a row to be considered a table row
TABLE_MIN_X_SPAN = 400  # min x-span (px) for a row to be considered a table row

# Signal 4 column-type patterns
COL_TYPE_PATTERNS = [
    (re.compile(r"qty|quantity|units?|pcs|count",   re.I), r"^\d+(\.\d+)?$",       "integer quantity"),
    (re.compile(r"price|rate|unit.?cost|each",       re.I), r"^\d+\.\d{2,4}$",      "unit price"),
    (re.compile(r"amount|total|subtotal|ext",        re.I), r"^\d[\d,]*\.\d{2,4}$", "currency amount"),
    (re.compile(r"date",                             re.I), r"\d{1,2}[/\-]\d{1,2}", "date"),
]


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def llm_call(prompt: str, model: str = LLM_MODEL):
    t0 = time.perf_counter()
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {GROQ_API_KEY}"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE},
        timeout=180,
    )
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    d = resp.json()
    u = d.get("usage", {})
    return (d["choices"][0]["message"]["content"],
            u.get("prompt_tokens", 0),
            u.get("completion_tokens", 0),
            elapsed)


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def load_tokens(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def page1_only(tokens_obj: dict) -> dict:
    return {**tokens_obj,
            "pages": [p for p in tokens_obj.get("pages", []) if p.get("page") == 1]}


def _group_rows(tokens_obj: dict, y_tol: int = ROW_Y_TOLERANCE) -> list:
    """Return list of rows, each row is a sorted list of (word, box) tuples."""
    rows_by_y: dict = {}
    for page in tokens_obj.get("pages", []):
        for word, box in zip(page.get("words", []), page.get("boxes", [])):
            if len(box) != 4:
                continue
            y_mid   = (box[1] + box[3]) // 2
            matched = next((gy for gy in rows_by_y if abs(gy - y_mid) <= y_tol), None)
            if matched is None:
                matched = y_mid
                rows_by_y[matched] = []
            rows_by_y[matched].append((str(word), box))
    return [sorted(rows_by_y[gy], key=lambda t: t[1][0]) for gy in sorted(rows_by_y)]


def format_tokens_compact_grouped(tokens_obj: dict, y_tol: int = ROW_Y_TOLERANCE) -> str:
    output = []
    for page in tokens_obj.get("pages", []):
        pg, img_w, img_h = (page.get("page", "?"),
                            page.get("image_w", "?"),
                            page.get("image_h", "?"))
        output.append(f"\nPAGE {pg}  ({img_w}x{img_h} px, coords 0-1000)")
        groups: dict = {}
        for word, box in zip(page.get("words", []), page.get("boxes", [])):
            if len(box) != 4:
                continue
            y_mid   = (box[1] + box[3]) // 2
            matched = next((gy for gy in groups if abs(gy - y_mid) <= y_tol), None)
            if matched is None:
                matched = y_mid
                groups[matched] = []
            groups[matched].append((str(word), box))
        for gy in sorted(groups):
            row = sorted(groups[gy], key=lambda t: t[1][0])
            output.append("y~{:4d}:  {}".format(
                gy, "  ".join(f"{w}[{b[0]}-{b[2]}]" for w, b in row)
            ))
    return "\n".join(output)


# ---------------------------------------------------------------------------
# Signal implementation
# ---------------------------------------------------------------------------

@dataclass
class StructureInfo:
    """Structural analysis result for a document's token layout."""
    # Signal 3 — y-position split
    table_start_y: int = 9999
    header_end_y: int  = 9999
    # Signal 5 — modal row gap
    modal_row_gap: int = 0
    table_row_count: int = 0
    # Signal 2 — colon labels
    colon_tokens: list = field(default_factory=list)
    colon_hints: str = ""
    # Signal 1 — token uniqueness
    token_freq: dict = field(default_factory=dict)
    table_words: set = field(default_factory=set)
    # Signal 4 — column type hints
    col_type_hints: list = field(default_factory=list)


def analyze_token_structure(tokens_obj: dict) -> StructureInfo:
    """
    Analyze page-1 token layout and extract 5 structural signals.

    Signal 1: token_freq — maps each word value to how many distinct rows it appears in.
    Signal 2: colon_tokens — all tokens ending with ':'.
    Signal 3: table_start_y — first row with >= TABLE_MIN_TOKENS tokens spanning >= TABLE_MIN_X_SPAN px.
    Signal 4: col_type_hints — columns with predictable value formats (qty, price, date).
    Signal 5: modal_row_gap — most common y-gap between consecutive rows in the table region.
    """
    info = StructureInfo()
    p1   = page1_only(tokens_obj)
    rows = _group_rows(p1)

    if not rows:
        return info

    # ── Signal 1: token frequency ────────────────────────────────────────────
    word_rows: dict = collections.defaultdict(set)
    for row_idx, row in enumerate(rows):
        for word, _ in row:
            word_rows[word].add(row_idx)
    info.token_freq  = {w: len(idxs) for w, idxs in word_rows.items()}
    info.table_words = {w for w, cnt in info.token_freq.items() if cnt >= 2}

    # ── Signal 2: colon labels ───────────────────────────────────────────────
    colon_set = []
    for row in rows:
        for word, box in row:
            if word.endswith(":") and len(word) > 1:
                colon_set.append((word, box))
    info.colon_tokens = [w for w, _ in colon_set]

    if colon_set:
        hints = []
        for word, box in colon_set[:20]:
            hints.append(f"  '{word}' at y~{(box[1]+box[3])//2} x~{box[0]}-{box[2]}")
        info.colon_hints = (
            "Colon-label tokens (high-confidence header fields are right of these):\n"
            + "\n".join(hints)
        )

    # ── Signal 3: y-position split ───────────────────────────────────────────
    for row in rows:
        if len(row) < TABLE_MIN_TOKENS:
            continue
        x_coords = [b[0] for _, b in row] + [b[2] for _, b in row]
        x_span   = max(x_coords) - min(x_coords)
        if x_span >= TABLE_MIN_X_SPAN:
            y_vals            = [(b[1] + b[3]) // 2 for _, b in row]
            info.table_start_y = min(y_vals)
            info.header_end_y  = info.table_start_y - 1
            break

    # ── Signal 4: column type hints ──────────────────────────────────────────
    if info.table_start_y < 9999:
        table_header_row = None
        for row in rows:
            if not row:
                continue
            y_mid = (row[0][1][1] + row[0][1][3]) // 2
            if abs(y_mid - info.table_start_y) <= ROW_Y_TOLERANCE * 2:
                table_header_row = row
                break
        if table_header_row:
            for word, box in table_header_row:
                for pattern, regex, desc in COL_TYPE_PATTERNS:
                    if pattern.search(word):
                        info.col_type_hints.append({
                            "name":        word,
                            "x_range":     [box[0] - 10, box[2] + 10],
                            "regex":       regex,
                            "description": desc,
                        })
                        break

    # ── Signal 5: modal row gap ───────────────────────────────────────────────
    if info.table_start_y < 9999:
        table_ys = []
        in_table = False
        for row in rows:
            if not row:
                continue
            y_mid = (row[0][1][1] + row[0][1][3]) // 2
            if abs(y_mid - info.table_start_y) <= ROW_Y_TOLERANCE * 2:
                in_table = True
            if in_table:
                table_ys.append(y_mid)

        if len(table_ys) >= 3:
            gaps = [table_ys[i+1] - table_ys[i]
                    for i in range(len(table_ys)-1)
                    if table_ys[i+1] - table_ys[i] > 2]
            if gaps:
                counter = collections.Counter(gaps)
                info.modal_row_gap    = counter.most_common(1)[0][0]
                info.table_row_count  = len(table_ys) - 1

    return info


def format_tokens_region(tokens_obj: dict, max_y: int) -> str:
    """
    Return compact token text for tokens strictly ABOVE max_y on page 1.
    Used for Phase 1 (header-only prompt) — Signal 3.
    Falls back to full page 1 if nothing found above max_y.
    """
    p1 = page1_only(tokens_obj)
    output = []
    for page in p1.get("pages", []):
        pg, img_w, img_h = (page.get("page", "?"),
                            page.get("image_w", "?"),
                            page.get("image_h", "?"))
        output.append(f"\nPAGE {pg}  ({img_w}x{img_h} px, coords 0-1000)")
        groups: dict = {}
        for word, box in zip(page.get("words", []), page.get("boxes", [])):
            if len(box) != 4:
                continue
            y_mid = (box[1] + box[3]) // 2
            if y_mid >= max_y:
                continue
            matched = next((gy for gy in groups if abs(gy - y_mid) <= ROW_Y_TOLERANCE), None)
            if matched is None:
                matched = y_mid
                groups[matched] = []
            groups[matched].append((str(word), box))
        for gy in sorted(groups):
            row = sorted(groups[gy], key=lambda t: t[1][0])
            output.append("y~{:4d}:  {}".format(
                gy, "  ".join(f"{w}[{b[0]}-{b[2]}]" for w, b in row)
            ))
    result = "\n".join(output)
    if not result.strip():
        return format_tokens_compact_grouped(p1)
    return result


def filter_spurious_fields(fields: dict, info: StructureInfo) -> dict:
    """
    Signal 1: Remove extracted header fields whose VALUE appears in table_words
    (i.e., the value is a repeated token — likely a table cell, not a unique header value).
    Conservative: only remove single-word values that appear in >=3 rows.
    """
    clean = {}
    for k, v in fields.items():
        if not v or not isinstance(v, str) or len(v.strip()) < 2:
            clean[k] = v
            continue
        val = v.strip()
        # Only flag single-word values that appear very frequently (>=3 rows)
        if " " not in val and info.token_freq.get(val, 0) >= 3:
            # Likely a table-column header repeated across rows — skip
            print(f"    [Signal 1] Removing '{k}': value '{val}' "
                  f"appears in {info.token_freq[val]} rows (likely table cell)")
            continue
        clean[k] = v
    return clean


# ---------------------------------------------------------------------------
# System context + strategies
# ---------------------------------------------------------------------------

SYSTEM_CONTEXT = """
You are an expert document extraction engineer writing plan JSON files for a
spatial token extractor (extract.py).  Output a single JSON object with a
"profile_id" string and a "layouts" array; each layout has "name",
"page_scope", optional "fields" map, and optional "records" block.

=== PICK TYPES ===
- first_match_right_of_anchor     first token right of anchor on same row
- first_match_below_anchor        first token in x_range strictly below anchor
- first_match_left_of_anchor      first token left of anchor on same row
- collect_same_row_until_word     collect tokens right of anchor until stop_words
- collect_same_row_right_matching collect tokens matching word_regex right of anchor
- collect_until_anchor_word       collect tokens across rows until stop_words

=== COORDINATE SYSTEM ===
0 = left/top edge, 1000 = right/bottom edge.
Token rows show y~<mid> and each token as WORD[x1-x2].
Use x1/x2 values directly in x_range fields; add ~10-20 px padding.

=== RULES ===
1. anchor.words must appear verbatim in the token list shown.
2. x_range and y_tolerance must capture the target value without neighbours.
3. Add validate.regex only for highly predictable formats; omit otherwise.
4. Output ONLY valid JSON — no markdown fences, no explanation.
"""

ALL_STRATEGIES = {
    "a": {"name": "anchor-right",             "label": "plan_a", "instructions": textwrap.dedent("""
        PRIMARY: Use 'first_match_right_of_anchor' for all header fields.
        - Anchor on the LABEL token(s) immediately LEFT of the value.
        - Use tight x_range on the pick to capture only the value column.
        - Prefer multi-word anchors (2-3 words) for uniqueness.
        - Keep y_tolerance at 5-8.
    """).strip()},
    "b": {"name": "anchor-below",             "label": "plan_b", "instructions": textwrap.dedent("""
        PRIMARY: Use 'first_match_below_anchor' for header fields wherever
        the value appears on the ROW BELOW the column header label.
        - Anchor on the COLUMN HEADER token(s) above the value.
        - Use x_range on the pick to stay within the column band.
        - Use max_rows_below: 2-3.
        - Choose DIFFERENT anchor words than Plan A wherever possible.
    """).strip()},
    "c": {"name": "spatial-zone",             "label": "plan_c", "instructions": textwrap.dedent("""
        PRIMARY: Identify values purely by their spatial ZONE (x_range + page).
        - Anchor on a STRUCTURAL marker near the top/left of each section.
        - Pick using first_match_below_anchor with SPECIFIC x_range bands.
        - Use wider x_range tolerances (+-20px) but tighter validate.regex.
        - Choose DIFFERENT structural anchors than Plan A and Plan B.
    """).strip()},
    "d": {"name": "multi-word-phrase-anchor",  "label": "plan_d", "instructions": textwrap.dedent("""
        PRIMARY: Use 2-4 consecutive tokens from the SAME label row as a
        multi-word anchor sequence.
        - pick.type = "first_match_right_of_anchor", x_range = right 40% of page.
        - y_tolerance = 8-10.
        - Choose DIFFERENT anchor words than Plans A, B, C.
    """).strip()},
    "e": {"name": "address-block-extraction",  "label": "plan_e", "instructions": textwrap.dedent("""
        PRIMARY: Extract values inside structured address/payment-section blocks.
        - Anchor on SHORT label token immediately before the value.
        - pick.type = "first_match_right_of_anchor", tight x_range.
        - Choose DIFFERENT anchor words than Plans A, B, C, D.
    """).strip()},
    "f": {"name": "right-half-zone-pick",     "label": "plan_f", "instructions": textwrap.dedent("""
        PRIMARY: For values far right of their label (amounts, totals),
        anchor on the first 1-2 clean label words and use a wide x_range
        covering the right half of the page.
        - Amount/total: pick.x_range = [500, 1000]. y_tolerance = 8.
        - Choose DIFFERENT anchor words than Plans A, B, C, D, E.
    """).strip()},
}


# ---------------------------------------------------------------------------
# Phase 1 prompt builder (Signal 2 colon hints + Signal 3 region filtering)
# ---------------------------------------------------------------------------

def build_prompt_plus(
    tokens_text: str,
    ref_plan_b: str,
    strategy_key: str,
    strategy_name: str,
    strategy_instructions: str,
    doc_stem: str,
    plan_label: str,
    info: StructureInfo,
) -> str:
    ref_section = (
        f"\n=== REFERENCE PLAN (summary bill style) ===\n{ref_plan_b[:REF_PLAN_CHARS]}\n"
        if strategy_key not in NO_REF_STRATEGIES and ref_plan_b else ""
    )

    colon_section = (
        f"\n=== STRUCTURAL HINTS (Signal 2 — colon labels) ===\n{info.colon_hints}\n"
        if info.colon_hints else ""
    )

    region_note = ""
    if info.table_start_y < 9999:
        region_note = (
            f"\n[NOTE: Tokens shown are HEADER REGION only (y < {info.table_start_y}). "
            f"The repeating table starts at y~{info.table_start_y}. "
            f"Generate FIELDS only — do NOT generate records blocks.]\n"
        )

    return textwrap.dedent(f"""
{SYSTEM_CONTEXT}
{ref_section}{colon_section}{region_note}
=== DOCUMENT TOKENS (header region only, row-grouped compact) ===
{tokens_text}

=== YOUR TASK ===
Write a plan JSON with FIELDS only (no records blocks) for the header region above.
The tokens shown are from the document header — above the repeating line-item table.

Strategy you MUST follow ({strategy_name}):
{strategy_instructions}

Rules:
- profile_id must be "{doc_stem}_{plan_label}"
- Identify ALL header fields: dates, invoice numbers, amounts, IDs, addresses.
- Focus on tokens ending with ':' — these almost always precede a header value.
- Every field anchor must use words verbatim from the token list.
- All coordinates must match actual token positions shown above.
- Output ONLY the raw JSON object — no markdown fences, no explanation.
""").strip()


# ---------------------------------------------------------------------------
# Phase 2 prompt builder (Signal 4 column hints + Signal 5 row gap)
# ---------------------------------------------------------------------------

def build_record_prompt_plus(
    tokens_text: str,
    doc_stem: str,
    min_tables: int,
    min_records: int,
    info: StructureInfo,
) -> str:
    max_rows = max(min_records, 50)
    if info.table_row_count > 0:
        max_rows = max(max_rows, info.table_row_count + 10)

    col_hints_text = ""
    if info.col_type_hints:
        lines = ["Column type hints (add validate.regex for these columns):"]
        for ch in info.col_type_hints:
            lines.append(
                f"  '{ch['name']}' at x_range {ch['x_range']} "
                f"-> regex \"{ch['regex']}\" ({ch['description']})"
            )
        col_hints_text = "\n=== COLUMN TYPE HINTS (Signal 4) ===\n" + "\n".join(lines) + "\n"

    gap_text = ""
    if info.modal_row_gap > 0:
        gap_text = (
            f"\n=== TABLE STRUCTURE (Signal 5) ===\n"
            f"Detected ~{info.table_row_count} data rows, "
            f"modal y-gap = {info.modal_row_gap}px. "
            f"Set max_rows >= {max_rows}.\n"
        )

    example = '''{
  "profile_id": "REPLACE_profile_id",
  "layouts": [
    {
      "name": "line_items",
      "page_scope": {"pages": [1]},
      "records": {
        "type": "block_repeat",
        "block_start": {
          "anchor": {"words": ["Item"], "any_y": true}
        },
        "block_end": {
          "anchor": {"words": ["Subtotal"], "any_y": true}
        },
        "subrecords": {
          "items": {
            "type": "spatial_table_repeat",
            "header_anchor": {"words": ["Item"], "any_y": true},
            "columns": [
              {"name": "col1_name", "x_range": [100, 200]},
              {"name": "col2_name", "x_range": [210, 500]},
              {"name": "col3_name", "x_range": [510, 620]},
              {"name": "col4_name", "x_range": [630, 780]},
              {"name": "col5_name", "x_range": [790, 900]}
            ],
            "data_rows_below_header": {
              "max_rows": REPLACE_max_rows,
              "min_non_null_cols": 2
            }
          }
        }
      }
    }
  ]
}'''
    example = example.replace("REPLACE_profile_id", f"{doc_stem}_records")
    example = example.replace("REPLACE_max_rows", str(max_rows))

    return textwrap.dedent(f"""
You are an expert document extraction engineer writing a plan JSON for a spatial token extractor.

=== OUTPUT FORMAT (follow this structure exactly) ===
{example}

CRITICAL rules — the extractor silently returns [] if these are violated:
- "records.type" MUST be "block_repeat" at the TOP level of the records object
- "records.block_start.anchor.words" MUST contain EXACTLY ONE word — the FIRST column header token
  (e.g. ["Item"] NOT ["Item","Description",...]). Multiple words causes anchor to resolve to the
  LAST matched word, excluding earlier header tokens from the block.
- "subrecords.ITEMNAME.header_anchor.words" MUST be same single word as block_start.anchor.words
- "subrecords.ITEMNAME.columns" is a LIST of objects with "name" and "x_range"
- x_range comes from column header token coordinates (add ~10px padding each side)
{col_hints_text}{gap_text}
=== DOCUMENT TOKENS (all pages, row-grouped compact) ===
{tokens_text}

=== YOUR TASK ===
Find the repeating table(s) in this document (at least {min_tables} table with {min_records} data rows).

Steps:
1. Locate the column header row (tokens like Item, Description, Qty, Price, Amount).
2. Set block_start.anchor.words to ["FIRST_HEADER_TOKEN"] — ONLY the first column header token.
3. Set header_anchor.words to the SAME single token.
4. Find footer row below table (e.g. "Subtotal") for block_end.anchor.words.
5. For EACH column: x_range = [col_x1-10, col_x2+10]. Name each column after what it contains.
6. Set page_scope.pages to include all pages with data rows.

Output ONLY the raw JSON — no markdown fences, no explanation.
profile_id must be "{doc_stem}_records"
""").strip()


# ---------------------------------------------------------------------------
# JSON / extraction helpers
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    text  = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("Incomplete JSON in LLM response")


def _clean_parens(extraction: dict) -> None:
    for k, v in list((extraction.get("fields") or {}).items()):
        if v:
            s = str(v).strip()
            if s.startswith("(") and s.endswith(")") and len(s) > 2:
                extraction["fields"][k] = s[1:-1].strip()


def _dedup_records(extraction: dict) -> None:
    seen: dict = {}
    order: dict = {}
    best: dict = {}
    for rec in (extraction.get("records") or []):
        k  = str(rec.get("po_number", rec.get("order_number", rec.get("invoice_number", ""))))
        sc = (sum(1 for v in rec.values() if v not in (None, "")) +
              sum(len(v) for v in rec.values() if isinstance(v, list)))
        if k not in seen:
            seen[k] = True; order[k] = len(order); best[k] = (sc, rec)
        elif sc > best[k][0]:
            best[k] = (sc, rec)
    extraction["records"] = [best[k][1] for k in sorted(order, key=lambda x: order[x])]


def run_extract(merged_plan: dict, tokens_path: str, cwd: str) -> dict:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json",
                                    delete=False, encoding="utf-8") as tf:
        json.dump(merged_plan, tf)
        plan_tmp = tf.name
    out_tmp = plan_tmp.replace(".json", "_out.json")
    try:
        subprocess.run(
            [sys.executable, str(EXTRACT_PY),
             "--plan", plan_tmp, "--tokens", tokens_path, "--out", out_tmp],
            capture_output=True, text=True, timeout=60, cwd=cwd,
        )
        return (json.loads(Path(out_tmp).read_text(encoding="utf-8"))
                if Path(out_tmp).exists() else {})
    finally:
        for p in (plan_tmp, out_tmp):
            try:
                os.unlink(p)
            except OSError:
                pass


def add_plans_to_merged(merged: dict, new_plans: dict, base_ext: dict, overridden: set) -> int:
    """Merge header field overrides. Records blocks intentionally excluded."""
    added = 0
    for s_key, plan in new_plans.items():
        if not isinstance(plan, dict):
            continue
        for layout in plan.get("layouts", []):
            if not isinstance(layout, dict):
                continue
            page_scope = layout.get("page_scope")
            if not isinstance(page_scope, dict) or 1 not in page_scope.get("pages", []):
                continue
            fields = layout.get("fields") or {}
            fa = {
                fn: fs for fn, fs in fields.items()
                if fn not in overridden
                and not (base_ext.get("fields") or {}).get(fn)
            }
            if fa:
                merged["layouts"].append({
                    "name":       f"statfix_{s_key}",
                    "page_scope": {"pages": [1]},
                    "fields":     fa,
                })
                overridden.update(fa.keys())
                added += len(fa)
    return added


def discover_fields(extraction: dict) -> list:
    return list((extraction.get("fields") or {}).keys())


def check_sufficient(
    extraction: dict,
    required_fields: list,
    n_added: int,
    ignore_matched: bool = False,
) -> tuple:
    ext_f   = extraction.get("fields") or {}
    matched = sum(1 for k in required_fields if ext_f.get(k))
    total   = len(required_fields)
    sufficient = (not ignore_matched and matched == total) or (n_added == 0)
    return matched, total, sufficient


def _has_empty_records(ext: dict) -> bool:
    records = ext.get("records") or []
    return len(records) == 0 or all(not r for r in records)


def _count_tables(ext: dict) -> int:
    return sum(1 for r in (ext.get("records") or []) if r)


def _count_rows(ext: dict) -> int:
    total = 0
    for rec in (ext.get("records") or []):
        for v in rec.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                total += len(v)
    return total


# ---------------------------------------------------------------------------
# Phase 2: targeted record extraction with Signal 4+5 hints
# ---------------------------------------------------------------------------

def run_record_step_plus(
    merged: dict,
    tokens_obj: dict,
    tokens_path: str,
    doc_stem: str,
    min_tables: int,
    min_records: int,
    model: str,
    out_dir: Path,
    info: StructureInfo,
) -> tuple:
    tokens_text_all = format_tokens_compact_grouped(tokens_obj)
    prompt = build_record_prompt_plus(
        tokens_text_all, doc_stem, min_tables, min_records, info
    )

    print(f"  Phase 2 record prompt: ~{len(prompt)//4} tok ...", end=" ", flush=True)
    try:
        raw, pt, ct, t = llm_call(prompt, model=model)
        print(f"{t:.1f}s  ({pt}p/{ct}c)")
    except Exception as e:
        print(f"FAILED: {e}")
        return merged, {}, 0, 0, 0.0

    try:
        rec_plan = extract_json(raw)
    except Exception as e:
        print(f"  WARNING: Could not parse record plan JSON: {e}")
        return merged, {}, pt, ct, t

    (out_dir / f"{doc_stem}_records_plan.json").write_text(
        json.dumps(rec_plan, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    rec_merged = copy.deepcopy(merged)
    for layout in rec_plan.get("layouts", []):
        if not isinstance(layout, dict):
            continue
        rec_merged["layouts"].append({
            **layout,
            "name": f"recfix_{layout.get('name', 'records')}",
        })

    print(f"  Extracting with record plan ...", end=" ", flush=True)
    t0 = time.perf_counter()
    ext = run_extract(rec_merged, tokens_path, str(ROOT))
    t_ext = time.perf_counter() - t0
    _clean_parens(ext)
    _dedup_records(ext)
    print(f"{t_ext:.1f}s")

    return rec_merged, ext, pt, ct, t + t_ext


# ---------------------------------------------------------------------------
# Step 1+2: chunkedplusa
# ---------------------------------------------------------------------------

def run_chunkedplusa(
    pdf_path: Path,
    out_dir: Path,
    ref_plan: Optional[Path] = None,
) -> tuple:
    cmd = [
        sys.executable, str(CHUNKEDPLUSA),
        "--pdf",     str(pdf_path),
        "--out-dir", str(out_dir),
    ]
    if ref_plan and ref_plan.exists():
        cmd += ["--ref-plan", str(ref_plan)]

    print(f"\nRunning chunkedplusa on {pdf_path.name} ...")
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=False, text=True)
    if result.returncode not in (0, 1):
        print(f"  WARNING: chunkedplusa exited with code {result.returncode}",
              file=sys.stderr)

    plan_path = out_dir / "combined_plan.json"
    ext_path  = out_dir / "extraction.json"
    if not plan_path.exists():
        raise FileNotFoundError(f"chunkedplusa did not produce {plan_path}")
    if not ext_path.exists():
        raise FileNotFoundError(f"chunkedplusa did not produce {ext_path}")
    return plan_path, ext_path


# ---------------------------------------------------------------------------
# Main adaptive pipeline
# ---------------------------------------------------------------------------

def run_genericplus(
    pdf_path: Optional[Path],
    out_dir: Path,
    tokens_path: Optional[Path] = None,
    base_plan_path: Optional[Path] = None,
    base_ext_path: Optional[Path] = None,
    ref_plan_path: Optional[Path] = None,
    model: str = LLM_MODEL,
    save_merged_plan: Optional[Path] = None,
    min_tables: int = 0,
    min_records: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1+2: run chunkedplusa if PDF given
    if pdf_path is not None:
        base_plan_path, base_ext_path = run_chunkedplusa(pdf_path, out_dir, ref_plan_path)
        if tokens_path is None:
            stem = pdf_path.stem.replace(" ", "_").replace(".", "_")
            tokens_path = out_dir / f"{stem}_tokens" / "tokens.json"
            if not tokens_path.exists():
                candidates = list(out_dir.rglob("tokens.json"))
                tokens_path = candidates[0] if candidates else tokens_path

    if tokens_path is None or not tokens_path.exists():
        raise FileNotFoundError(f"tokens.json not found (looked at {tokens_path})")
    if base_plan_path is None or not base_plan_path.exists():
        raise FileNotFoundError(f"combined_plan.json not found (looked at {base_plan_path})")
    if base_ext_path is None or not base_ext_path.exists():
        raise FileNotFoundError(f"extraction.json not found (looked at {base_ext_path})")

    # Load base outputs
    base_plan = json.loads(base_plan_path.read_text(encoding="utf-8"))
    base_ext  = json.loads(base_ext_path.read_text(encoding="utf-8"))
    _clean_parens(base_ext)
    _dedup_records(base_ext)

    # Load tokens and run structural analysis (all 5 signals)
    tokens_obj = load_tokens(str(tokens_path))
    p1_obj     = page1_only(tokens_obj)

    print("\nAnalyzing token structure (5 signals) ...")
    info = analyze_token_structure(tokens_obj)

    print(f"  Signal 3 — table_start_y  : {info.table_start_y} "
          f"({'detected' if info.table_start_y < 9999 else 'not detected'})")
    print(f"  Signal 2 — colon labels   : {len(info.colon_tokens)} tokens: "
          f"{info.colon_tokens[:8]}")
    print(f"  Signal 1 — table words    : {len(info.table_words)} repeated tokens")
    print(f"  Signal 5 — modal row gap  : {info.modal_row_gap}px "
          f"({info.table_row_count} data rows)")
    print(f"  Signal 4 — col type hints : {[h['name'] for h in info.col_type_hints]}")

    (out_dir / "structure_analysis.json").write_text(
        json.dumps({
            "table_start_y":       info.table_start_y,
            "header_end_y":        info.header_end_y,
            "modal_row_gap":       info.modal_row_gap,
            "table_row_count":     info.table_row_count,
            "colon_tokens":        info.colon_tokens,
            "table_words_sample":  sorted(info.table_words)[:30],
            "col_type_hints":      info.col_type_hints,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Phase 1 header token region (Signal 3)
    # Minimum chars needed to have useful context for the LLM
    MIN_HEADER_CHARS = 300
    full_page_text = format_tokens_compact_grouped(p1_obj)
    full_len = len(full_page_text)
    if info.table_start_y < 9999:
        region_text = format_tokens_region(p1_obj, info.table_start_y)
        if len(region_text) >= MIN_HEADER_CHARS:
            header_tokens_text = region_text
            print(f"\nPhase 1 (header region y<{info.table_start_y}): "
                  f"{len(header_tokens_text)} chars  (full page: {full_len} chars, "
                  f"saved {100 - 100*len(header_tokens_text)//max(full_len,1)}%)")
        else:
            # Header region too small — fall back to full page (table is near top of page)
            header_tokens_text = full_page_text
            print(f"\nPhase 1 (full page 1 — header region too small "
                  f"{len(region_text)}<{MIN_HEADER_CHARS} chars): {full_len} chars")
    else:
        header_tokens_text = full_page_text
        print(f"\nPhase 1 (full page 1, table not detected): {full_len} chars")

    doc_stem = tokens_path.parent.stem.replace("_tokens", "") or "doc"

    required_fields = discover_fields(base_ext)
    n_base_non_null = sum(1 for k in required_fields
                          if (base_ext.get("fields") or {}).get(k))
    if required_fields:
        print(f"\nDiscovered {len(required_fields)} header fields from base extraction "
              f"({n_base_non_null} non-null): {required_fields}")
    else:
        print("\nBase extraction has no header fields — will discover from first LLM batch.")

    ref_plan_b = ""
    if ref_plan_path and ref_plan_path.exists():
        ref_plan_b = ref_plan_path.read_text(encoding="utf-8")
    else:
        for candidate in [
            Path(__file__).parent.parent / "template" / "grainger.json",
            ROOT / "template" / "grainger.json",
        ]:
            if candidate.exists():
                ref_plan_b = candidate.read_text(encoding="utf-8")
                break

    merged     = copy.deepcopy(base_plan)
    overridden: set = set()
    cum_ptok = cum_ctok = 0
    cum_time = 0.0
    batch_reports = []
    last_ext = base_ext

    # Early return if base extraction already complete
    # Signal 2 override: if colon_count >> field_count, more fields probably exist
    colon_override = len(info.colon_tokens) > len(required_fields) + 2
    if required_fields:
        matched, total, sufficient = check_sufficient(base_ext, required_fields, n_added=1)
        print(f"\nBase extraction coverage: {matched}/{total} header fields non-null")
        if colon_override:
            print(f"  Signal 2 override: {len(info.colon_tokens)} colon labels >> "
                  f"{total} extracted fields — running LLM batches to find more.")
        if sufficient and matched == total and not colon_override:
            print("  All fields already non-null — skipping LLM batches.")
            if save_merged_plan:
                save_merged_plan.write_text(
                    json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            (out_dir / "extraction_records.json").write_text(
                json.dumps(base_ext, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            summary = {
                "batches": [], "batches_run": 0, "plans_skipped": len(BATCHES) * 2,
                "total_ptok": 0, "total_ctok": 0, "total_time_s": 0.0,
                "signals": {
                    "table_start_y":    info.table_start_y,
                    "modal_row_gap":    info.modal_row_gap,
                    "colon_count":      len(info.colon_tokens),
                    "table_word_count": len(info.table_words),
                    "col_type_hints":   len(info.col_type_hints),
                },
            }
            (out_dir / "genericplus_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            _print_summary(base_ext, batch_reports, cum_ptok, cum_ctok, cum_time, info)
            return base_ext
    else:
        print("\nBase extraction coverage: 0/0 — running LLM batches to discover fields.")

    # ── Phase 1: header extraction batches ───────────────────────────────────
    for batch_num, strategy_keys in enumerate(BATCHES, 1):
        print(f"\n{'='*60}")
        print(f"Batch {batch_num} — Phase 1 header extraction "
              f"(plans: {', '.join(k.upper() for k in strategy_keys)})")
        print(f"{'='*60}")

        batch_ptok = batch_ctok = 0
        batch_time = 0.0
        new_plans: dict = {}

        for s_key in strategy_keys:
            strat  = ALL_STRATEGIES[s_key]
            prompt = build_prompt_plus(
                tokens_text=header_tokens_text,
                ref_plan_b=ref_plan_b,
                strategy_key=s_key,
                strategy_name=strat["name"],
                strategy_instructions=strat["instructions"],
                doc_stem=doc_stem,
                plan_label=strat["label"],
                info=info,
            )
            print(f"  Plan {s_key.upper()} ({strat['name']}) — "
                  f"~{len(prompt)//4} tok ...", end=" ", flush=True)
            try:
                raw, pt, ct, t = llm_call(prompt, model=model)
                batch_ptok += pt; batch_ctok += ct; batch_time += t
                new_plans[s_key] = extract_json(raw)
                print(f"{t:.1f}s  ({pt}p/{ct}c)")
            except Exception as e:
                print(f"FAILED: {e}")
                new_plans[s_key] = None

            plan_file = out_dir / f"{doc_stem}_{strat['label']}.json"
            plan_file.write_text(
                json.dumps(new_plans.get(s_key) or {}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        n_added = add_plans_to_merged(merged, new_plans, base_ext, overridden)
        print(f"\n  Merged: {n_added} new field overrides  "
              f"({len(merged['layouts'])} total layouts)")

        print("  Extracting ...", end=" ", flush=True)
        t0 = time.perf_counter()
        ext = run_extract(merged, str(tokens_path), str(ROOT))
        t_ext = time.perf_counter() - t0
        _clean_parens(ext)
        _dedup_records(ext)

        # Signal 1: filter spurious fields post-extraction
        if ext.get("fields"):
            before = sum(1 for v in ext["fields"].values() if v)
            ext["fields"] = filter_spurious_fields(ext.get("fields") or {}, info)
            after = sum(1 for v in ext["fields"].values() if v)
            if before != after:
                print(f" [Signal 1: -{before-after} spurious]", end="")

        print(f"{t_ext:.1f}s")
        last_ext = ext

        (out_dir / f"extraction_batch{batch_num}.json").write_text(
            json.dumps(ext, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        just_discovered = not required_fields
        if just_discovered:
            required_fields = discover_fields(ext)
            print(f"  Discovered {len(required_fields)} header fields from batch {batch_num}: "
                  f"{required_fields}")

        matched, total, sufficient = check_sufficient(
            ext, required_fields, n_added, ignore_matched=just_discovered
        )
        nr  = len(ext.get("records") or [])
        nir = sum(len(r.get("invoice_rows") or []) for r in ext.get("records") or [])
        nli = sum(len(r.get("line_items")  or []) for r in ext.get("records") or [])

        cum_ptok += batch_ptok; cum_ctok += batch_ctok
        cum_time += batch_time + t_ext

        report = {
            "batch":          batch_num,
            "strategies":     [k.upper() for k in strategy_keys],
            "batch_ptok":     batch_ptok,
            "batch_ctok":     batch_ctok,
            "batch_time_s":   round(batch_time, 1),
            "extract_time_s": round(t_ext, 1),
            "headers":        f"{matched}/{total}",
            "records":        nr,
            "invoice_rows":   nir,
            "line_items":     nli,
            "n_added":        n_added,
            "sufficient":     sufficient,
        }
        batch_reports.append(report)

        reason = ("all non-null" if matched == total else "no new overrides") if sufficient else ""
        print(f"\n  Headers: {matched}/{total}  records: {nr}  rows: {nir}  items: {nli}")
        print(f"  Tokens : batch p={batch_ptok} c={batch_ctok}  "
              f"cumul p={cum_ptok} c={cum_ctok}")
        print(f"  Time   : LLM {batch_time:.1f}s + extract {t_ext:.1f}s  "
              f"cumul {cum_time:.1f}s")

        if sufficient:
            print(f"\n  OK Sufficient — stopping after Batch {batch_num} ({reason}).")
            break
        elif batch_num < len(BATCHES):
            print(f"\n  XX Not sufficient — escalating to Batch {batch_num + 1}.")
        else:
            print(f"\n  XX All batches exhausted. Best: {matched}/{total}.")

    # ── Phase 2: targeted record extraction ───────────────────────────────────
    effective_min_tables  = (min_tables  if min_tables  > 0
                             else (1 if _has_empty_records(last_ext) else 0))
    effective_min_records = (min_records if min_records > 0
                             else (1 if _has_empty_records(last_ext) else 0))

    if effective_min_tables > 0 or effective_min_records > 0:
        cur_tables = _count_tables(last_ext)
        cur_rows   = _count_rows(last_ext)
        need_tables = effective_min_tables  > 0 and cur_tables < effective_min_tables
        need_rows   = effective_min_records > 0 and cur_rows   < effective_min_records

        if need_tables or need_rows:
            print(f"\n{'='*60}")
            print(f"Phase 2 — record targeting "
                  f"(need: {effective_min_tables} tables / {effective_min_records} rows  "
                  f"have: {cur_tables} / {cur_rows})")
            print(f"{'='*60}")
            merged, rec_ext, rpt, rct, relapsed = run_record_step_plus(
                merged, tokens_obj, str(tokens_path), doc_stem,
                effective_min_tables, effective_min_records, model, out_dir, info,
            )
            cum_ptok += rpt; cum_ctok += rct; cum_time += relapsed
            if rec_ext:
                new_tables = _count_tables(rec_ext)
                new_rows   = _count_rows(rec_ext)
                merged_result: dict = {
                    "profile_id": last_ext.get("profile_id") or rec_ext.get("profile_id"),
                    "fields":     {**(last_ext.get("fields") or {}),
                                   **(rec_ext.get("fields") or {})},
                    "records":    rec_ext.get("records") or last_ext.get("records") or [],
                }
                last_ext = merged_result
                (out_dir / "extraction_records.json").write_text(
                    json.dumps(last_ext, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                ok_t = "OK" if new_tables >= effective_min_tables  else "XX"
                ok_r = "OK" if new_rows   >= effective_min_records else "XX"
                print(f"  [{ok_t}] tables: {cur_tables} -> {new_tables} "
                      f"(need {effective_min_tables})")
                print(f"  [{ok_r}] rows  : {cur_rows}   -> {new_rows}   "
                      f"(need {effective_min_records})")
        else:
            print(f"\nRecord requirements already met: "
                  f"{cur_tables} tables, {cur_rows} rows")
            (out_dir / "extraction_records.json").write_text(
                json.dumps(last_ext, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    # Always write final output
    (out_dir / "extraction_records.json").write_text(
        json.dumps(last_ext, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if save_merged_plan:
        save_merged_plan.write_text(
            json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n  Merged plan -> {save_merged_plan}")

    summary = {
        "batches":       batch_reports,
        "batches_run":   len(batch_reports),
        "plans_skipped": (len(BATCHES) - len(batch_reports)) * 2,
        "total_ptok":    cum_ptok,
        "total_ctok":    cum_ctok,
        "total_time_s":  round(cum_time, 1),
        "signals": {
            "table_start_y":    info.table_start_y,
            "modal_row_gap":    info.modal_row_gap,
            "colon_count":      len(info.colon_tokens),
            "table_word_count": len(info.table_words),
            "col_type_hints":   len(info.col_type_hints),
        },
    }
    (out_dir / "genericplus_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _print_summary(last_ext, batch_reports, cum_ptok, cum_ctok, cum_time, info)
    return last_ext


def _print_summary(
    ext: dict,
    batch_reports: list,
    ptok: int,
    ctok: int,
    elapsed: float,
    info: Optional[StructureInfo] = None,
) -> None:
    print(f"\n{'='*60}")
    print("GENERICPLUS PIPELINE RESULT")
    print(f"{'='*60}")

    fields   = ext.get("fields") or {}
    records  = ext.get("records") or []
    non_null = {k: v for k, v in fields.items() if v}
    missing  = [k for k, v in fields.items() if not v]

    print(f"\nHeader fields  ({len(non_null)}/{len(fields)} non-null):")
    for k, v in fields.items():
        mark = "OK" if v else "--"
        print(f"  [{mark}]  {k}: {v if v else '(null)'}")

    total_rows = _count_rows({"records": records})
    print(f"\nRecords       : {len(records)}")
    print(f"Total sub-rows: {total_rows}")

    if missing:
        print(f"\nStill missing : {missing}")
    else:
        print("\nAll fields extracted successfully.")

    if info:
        print(f"\nSignal summary:")
        print(f"  Signal 3 — table at y={info.table_start_y}")
        print(f"  Signal 2 — {len(info.colon_tokens)} colon labels")
        print(f"  Signal 1 — {len(info.table_words)} repeated tokens")
        print(f"  Signal 5 — modal gap: {info.modal_row_gap}px ({info.table_row_count} rows)")
        print(f"  Signal 4 — {len(info.col_type_hints)} col type hints")

    print(f"\nBatches run   : {len(batch_reports)}/{len(BATCHES)}")
    if batch_reports:
        plans_skipped = (len(BATCHES) - len(batch_reports)) * 2
        tok_saved = plans_skipped * 1780
        print(f"Plans skipped : {plans_skipped}  (~{tok_saved:,} prompt tokens saved)")
    print(f"Prompt tokens : {ptok:,}")
    print(f"Total tokens  : {ptok + ctok:,}")
    print(f"Total time    : {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="GenericPlus — 5-signal adaptive extraction pipeline."
    )
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pdf",    help="Path to any invoice PDF")
    grp.add_argument("--tokens", help="Path to existing tokens.json")

    ap.add_argument("--base-plan",        default="")
    ap.add_argument("--base-extraction",  default="")
    ap.add_argument("--ref-plan",         default="")
    ap.add_argument("--out-dir",          default="")
    ap.add_argument("--save-merged-plan", default="")
    ap.add_argument("--min-tables",  type=int, default=0)
    ap.add_argument("--min-records", type=int, default=0)
    ap.add_argument("--model",       default=LLM_MODEL)
    args = ap.parse_args()

    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY in environment.", file=sys.stderr)
        return 1

    if args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
            return 1
        default_out = pdf_path.parent / f"results_genericplus_{pdf_path.stem}"
        out_dir = Path(args.out_dir) if args.out_dir else default_out
        run_genericplus(
            pdf_path=pdf_path,
            out_dir=out_dir,
            ref_plan_path=Path(args.ref_plan) if args.ref_plan else None,
            model=args.model,
            save_merged_plan=Path(args.save_merged_plan) if args.save_merged_plan else None,
            min_tables=args.min_tables,
            min_records=args.min_records,
        )
    else:
        for flag, val in [("--base-plan", args.base_plan),
                          ("--base-extraction", args.base_extraction)]:
            if not val:
                print(f"ERROR: {flag} is required when using --tokens", file=sys.stderr)
                return 1
        tokens_p = Path(args.tokens)
        out_dir  = (Path(args.out_dir) if args.out_dir
                    else tokens_p.parent / "results_genericplus")
        run_genericplus(
            pdf_path=None,
            out_dir=out_dir,
            tokens_path=tokens_p,
            base_plan_path=Path(args.base_plan),
            base_ext_path=Path(args.base_extraction),
            ref_plan_path=Path(args.ref_plan) if args.ref_plan else None,
            model=args.model,
            save_merged_plan=Path(args.save_merged_plan) if args.save_merged_plan else None,
            min_tables=args.min_tables,
            min_records=args.min_records,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
