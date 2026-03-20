#!/usr/bin/env python3
"""
stat_agent.py

Given a PDF (or pre-built tokens.json), generates 3 diverse plan JSON files
that together maximise extraction coverage. Each plan uses a distinct anchoring
and picking strategy so that when one plan fails, the other two still extract
the fields correctly.

Usage:
    python stat_agent.py --pdf path/to/doc.pdf  --out_dir template
    python stat_agent.py --tokens path/to/tokens.json --out_dir template

Requires GROQ_API_KEY (or OPENAI_API_KEY + OPENAI_BASE_URL) in environment or .env

Output:
    template/<stem>_plan_a.json   (anchor-right strategy)
    template/<stem>_plan_b.json   (anchor-below strategy)
    template/<stem>_plan_c.json   (spatial-zone strategy)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    print("ERROR: install requests:  pip install requests", file=sys.stderr)
    raise

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

GROQ_API_KEY  = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY", "")
GROQ_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL     = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS    = 8192
TEMPERATURE   = 0.2
MAX_TOKEN_ROWS = 600


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def llm_call(prompt: str, model: str = LLM_MODEL) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
    }
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers=headers,
        json=body,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Token loading
# ---------------------------------------------------------------------------

def load_tokens(tokens_path: str) -> dict:
    with open(tokens_path, encoding="utf-8") as f:
        return json.load(f)


def format_tokens_for_prompt(tokens_obj: dict, max_rows: int = MAX_TOKEN_ROWS) -> str:
    """
    Show tokens from multiple pages rather than just the first N rows.
    Strategy:
      - Page 1: up to 150 rows (document header / summary fields)
      - Remaining pages: up to 30 rows per page (enough to see block boundaries
        like 'PURCHASE ORDER #:' and repeating table headers)
    Total is capped at max_rows overall.
    """
    lines = []
    total = 0
    pages = tokens_obj.get("pages", [])
    n_pages = len(pages)

    for page_idx, page in enumerate(pages):
        pg    = page.get("page", "?")
        img_w = page.get("image_w", "?")
        img_h = page.get("image_h", "?")
        lines.append(f"\n--- PAGE {pg}  (image {img_w}x{img_h} px, coords normalised 0-1000) ---")

        # First page: more tokens for header fields
        # Subsequent pages: fewer but enough to reveal block structure
        page_limit = 150 if page_idx == 0 else 30
        page_count = 0

        for word, box in zip(page.get("words", []), page.get("boxes", [])):
            if len(box) == 4:
                lines.append(f"  {str(word):40s}  x={box[0]:4d}-{box[2]:4d}  y={box[1]:4d}-{box[3]:4d}")
                total += 1
                page_count += 1
                if page_count >= page_limit:
                    remaining = len(page.get("words", [])) - page_count
                    if remaining > 0:
                        lines.append(f"  ... (+{remaining} more tokens on this page)")
                    break
                if total >= max_rows:
                    lines.append(f"  ... (token budget reached after {max_rows} rows)")
                    return "\n".join(lines)

    lines.append(f"\n(Showed {total} tokens across {n_pages} pages)")
    return "\n".join(lines)


def load_reference_plan(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

SYSTEM_CONTEXT = """
You are an expert document extraction engineer. You write plan JSON files that
instruct a spatial token extractor (extract.py) to pull fields from PDF documents.

=== PLAN FORMAT (exact schema) ===

{
  "profile_id": "<unique_id>",
  "layouts": [
    {
      "name": "<section_name>",
      "page_scope": { "pages": [1] },
      "fields": {
        "<field_name>": {
          "anchor": {
            "words": ["WORD1", "WORD2"],
            "x_range": [x1, x2],
            "any_y": true
          },
          "pick": {
            "type": "<pick_type>",
            "x_range": [x1, x2],
            "y_tolerance": 6,
            "max_words_right": 2,
            "max_rows_below": 4,
            "stop_words": ["STOP"],
            "max_words": 5,
            "join": " "
          },
          "validate": { "regex": "^pattern$" }
        }
      },
      "records": {
        "type": "block_repeat",
        "block_start": {
          "anchor": { "words": [...], "x_range": [...], "any_y": true },
          "field": "<block_id_field>",
          "pick": { "type": "first_match_right_of_anchor", "y_tolerance": 5, "max_words_right": 2 }
        },
        "block_end": {
          "anchor": { "words": [...], "x_range": [...], "any_y": true }
        },
        "subrecords": {
          "<list_name>": {
            "type": "spatial_table_repeat",
            "header_anchor": { "words": [...], "x_range": [0, 1000] },
            "data_rows_below_header": {
              "max_rows": 30,
              "min_non_null_cols": 2,
              "stop_when_row_contains": { "words": [...], "x_range": [...] }
            },
            "columns": [
              { "name": "<col>", "x_range": [x1, x2], "validate": { "regex": "..." } },
              { "name": "<col>", "x_range": [x1, x2], "type": "join_all_in_range" }
            ]
          }
        },
        "fields": { "<field>": { ... } }
      }
    }
  ]
}

=== PICK TYPES ===
- first_match_right_of_anchor
- first_match_below_anchor
- first_match_left_of_anchor
- collect_same_row_until_word
- collect_same_row_right_matching
- collect_until_anchor_word

=== COORDINATE SYSTEM ===
All coordinates are normalised 0-1000.
Add ~10-20px padding around actual token positions in x_range.

=== RULES ===
1. Every anchor must use words that actually appear in the token list.
2. x_range must capture the value without capturing neighbouring tokens.
3. validate.regex must tightly match the expected value format.
4. Output ONLY valid JSON. No markdown fences. No explanation text.
"""


def build_prompt(tokens_text, ref_plan_a, ref_plan_b,
                 strategy_name, strategy_instructions, doc_stem, plan_label,
                 field_categories: dict | None = None,
                 ref_records_json: str = ""):
    # Fix C — categorised required fields section
    fields_section = ""
    if field_categories:
        lines = ["=== REQUIRED FIELDS — place each field in the correct location ===\n"]
        lines.append("HEADER fields  →  layouts[].fields  (extracted once per document):")
        for f in field_categories.get("header", []):
            lines.append(f"  - {f}")
        lines.append("\nRECORD fields  →  records.fields  (use collect_all: true, extracted once per block):")
        for f in field_categories.get("record", []):
            lines.append(f"  - {f}")
        for subname, cols in field_categories.get("subrecords", {}).items():
            lines.append(f"\nSUBRECORD columns  →  records.subrecords.{subname}.columns  (one row per table row):")
            for f in cols:
                lines.append(f"  - {f}")
        fields_section = "\n".join(lines)

    # Fix B — full reference records structure
    records_section = ""
    if ref_records_json:
        records_section = f"""
=== REFERENCE RECORDS STRUCTURE (copy this block_repeat pattern, adapt anchors/x_ranges to this document) ===
{ref_records_json}
"""

    return textwrap.dedent(f"""
{SYSTEM_CONTEXT}

=== REFERENCE PLAN A (commercial invoice style — header fields example) ===
{ref_plan_a[:2000]}

=== REFERENCE PLAN B (summary bill style — header fields example) ===
{ref_plan_b[:2000]}
{records_section}
=== DOCUMENT TOKENS ===
{tokens_text}

{fields_section}

=== YOUR TASK ===
Write a complete plan JSON for the document whose tokens are shown above.

Strategy ({strategy_name}):
{strategy_instructions}

Rules:
- profile_id must be "{doc_stem}_{plan_label}"
- Place every HEADER field in layouts[].fields.
- Place every RECORD field in records.fields with collect_all: true.
- Place every SUBRECORD column in records.subrecords.<name>.columns with correct x_range.
- records.type MUST be "block_repeat" with block_start anchor on the repeating block marker
  and block_end anchor on the block terminator (copy the pattern from REFERENCE RECORDS STRUCTURE above).
- Every anchor word must appear verbatim in the token list above.
- All x_range coordinates must match actual token positions from the token list.
- Add validate.regex wherever the value format is predictable.
- Output ONLY the raw JSON object. No explanation. No markdown.
""").strip()


STRATEGIES = [
    {
        "name": "anchor-right",
        "label": "plan_a",
        "instructions": textwrap.dedent("""
            Use 'first_match_right_of_anchor' for all header fields.
            Anchor on the LABEL token(s) immediately LEFT of the value.
            Use tight x_range on the pick to capture only the value column.
            Prefer multi-word anchors (2-3 words) for uniqueness.
            Keep y_tolerance at 5-8.
            For repeating blocks use block_repeat with spatial_table_repeat subrecords.
        """).strip(),
    },
    {
        "name": "anchor-below",
        "label": "plan_b",
        "instructions": textwrap.dedent("""
            Use 'first_match_below_anchor' wherever the value is on the ROW BELOW the label.
            Anchor on the COLUMN HEADER token(s) above the value.
            Use x_range on the pick to stay within the column band.
            Use max_rows_below: 2-3.
            For same-line values fall back to collect_same_row_until_word.
            Choose DIFFERENT anchor words than Plan A wherever possible.
            For repeating blocks use block_repeat with spatial_table_repeat subrecords.
        """).strip(),
    },
    {
        "name": "spatial-zone",
        "label": "plan_c",
        "instructions": textwrap.dedent("""
            Identify values purely by their spatial ZONE (x_range + page).
            Anchor on a STRUCTURAL marker near the top of each section
            (e.g. section title, page header, document type label).
            Pick using first_match_below_anchor with SPECIFIC x_range bands
            matching exact column positions of values.
            Use wider x_range tolerances (+-20px) but tighter validate.regex.
            For repeating tables define header_anchor from the column header row
            then define columns purely by x_range bands.
            Choose DIFFERENT structural anchors than Plan A and Plan B.
        """).strip(),
    },
]


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object in LLM response")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("Incomplete JSON in LLM response")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _count_fields(plan: Any) -> int:
    count = 0
    if not isinstance(plan, dict):
        return 0
    for layout in plan.get("layouts", []):
        count += len(layout.get("fields", {}))
        records = layout.get("records", {})
        count += len(records.get("fields", {}))
        for sub in records.get("subrecords", {}).values():
            count += len(sub.get("columns", []))
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 3 diverse extraction plans for a PDF")
    ap.add_argument("--pdf",    help="Path to input PDF")
    ap.add_argument("--tokens", help="Path to pre-built tokens.json")
    ap.add_argument("--out_dir", default="template")
    ap.add_argument("--model",  default=LLM_MODEL)
    ap.add_argument("--normalize-script", default="normalize_pdf.py")
    args = ap.parse_args()

    if not args.pdf and not args.tokens:
        ap.error("Provide either --pdf or --tokens")

    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY in environment or .env", file=sys.stderr)
        return 1

    model = args.model

    # Step 1: get tokens
    if args.tokens:
        tokens_path = args.tokens
        stem = Path(tokens_path).stem
        doc_stem = stem if stem != "tokens" else Path(tokens_path).parent.name
    else:
        pdf_path = args.pdf
        doc_stem = Path(pdf_path).stem.replace(" ", "_").replace(".", "_")
        tokens_dir = os.path.join(args.out_dir, f"{doc_stem}_tokens")
        os.makedirs(tokens_dir, exist_ok=True)
        tokens_path = os.path.join(tokens_dir, "tokens.json")
        print(f"[1/4] Converting PDF to tokens: {pdf_path}")
        result = subprocess.run(
            [sys.executable, args.normalize_script, pdf_path, "--out_dir", tokens_dir],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"ERROR: {result.stderr}", file=sys.stderr)
            return 1
        print(f"      Tokens: {tokens_path}")

    tokens_obj = load_tokens(tokens_path)
    pages = tokens_obj.get("pages", [])
    total_words = sum(len(p.get("words", [])) for p in pages)
    print(f"[2/4] Tokens loaded — {len(pages)} page(s), {total_words} words")
    tokens_text = format_tokens_for_prompt(tokens_obj)

    # Step 2: reference plans + extract required field names from ref_b (grainger.json)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ref_a_path = os.path.join(script_dir, "template", "gp.json")
    ref_b_path = os.path.join(script_dir, "template", "grainger.json")
    ref_plan_a = load_reference_plan(ref_a_path) if os.path.exists(ref_a_path) else ""
    ref_plan_b = load_reference_plan(ref_b_path) if os.path.exists(ref_b_path) else ""

    # Fix B + C: extract categorised fields and full records block from reference plan
    field_categories: dict = {"header": [], "record": [], "subrecords": {}}
    ref_records_json: str = ""
    if os.path.exists(ref_b_path):
        try:
            ref_obj = json.loads(ref_plan_b)
            seen: set[str] = set()
            for layout in ref_obj.get("layouts", []):
                for fname in layout.get("fields", {}):
                    if not fname.startswith("_") and fname not in seen:
                        field_categories["header"].append(fname)
                        seen.add(fname)
                records = layout.get("records", {})
                # Fix B — serialize the full records block
                if records and not ref_records_json:
                    ref_records_json = json.dumps(records, indent=2)
                for fname in records.get("fields", {}):
                    if not fname.startswith("_") and fname not in seen:
                        field_categories["record"].append(fname)
                        seen.add(fname)
                for subname, sub in records.get("subrecords", {}).items():
                    cols = []
                    for col in sub.get("columns", []):
                        cname = col.get("name", "")
                        if cname and not cname.startswith("_") and cname not in seen:
                            cols.append(cname)
                            seen.add(cname)
                    if cols:
                        field_categories["subrecords"][subname] = cols
        except Exception:
            pass
    print(f"[2/4] Header fields  : {field_categories['header']}")
    print(f"[2/4] Record fields  : {field_categories['record']}")
    print(f"[2/4] Subrecords     : { {k: v for k, v in field_categories['subrecords'].items()} }")
    print(f"[2/4] Records JSON   : {len(ref_records_json)} chars")

    # Step 3: generate 3 plans
    os.makedirs(args.out_dir, exist_ok=True)
    output_paths = []

    for idx, strategy in enumerate(STRATEGIES, 1):
        print(f"[3/4] Generating plan {idx}/3 — strategy: {strategy['name']} ...")
        prompt = build_prompt(
            tokens_text=tokens_text,
            ref_plan_a=ref_plan_a,
            ref_plan_b=ref_plan_b,
            strategy_name=strategy["name"],
            strategy_instructions=strategy["instructions"],
            doc_stem=doc_stem,
            plan_label=strategy["label"],
            field_categories=field_categories if any(field_categories.values()) else None,
            ref_records_json=ref_records_json,
        )
        try:
            raw = llm_call(prompt, model=model)
        except Exception as e:
            print(f"   LLM call failed: {e}", file=sys.stderr)
            continue

        try:
            plan = extract_json(raw)
        except Exception as e:
            print(f"   JSON parse failed: {e}", file=sys.stderr)
            raw_path = os.path.join(args.out_dir, f"{doc_stem}_{strategy['label']}_raw.txt")
            Path(raw_path).write_text(raw, encoding="utf-8")
            print(f"   Raw response saved: {raw_path}")
            continue

        out_path = os.path.join(args.out_dir, f"{doc_stem}_{strategy['label']}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2, ensure_ascii=False)
        output_paths.append(out_path)
        print(f"   Saved: {out_path}  ({_count_fields(plan)} fields)")

    # Step 4: summary
    print(f"\n[4/4] Done — {len(output_paths)}/3 plans generated:")
    for p in output_paths:
        print(f"      {p}")
    if len(output_paths) == 3:
        print("\nRun each plan:")
        for s in STRATEGIES:
            print(f"  python extract.py --plan {args.out_dir}/{doc_stem}_{s['label']}.json "
                  f"--tokens {tokens_path}")

    return 0 if len(output_paths) == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
