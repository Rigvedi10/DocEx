#!/usr/bin/env python3
"""
statistics_agent/six_tokenreduce.py

Token-reduced variant of stat_agent_six.py.  Three changes vs the original:

  1. Page-1-only tokens  — header fields live on page 1; sending all 31 pages
     fills the 300-row cap with record-page tokens that are useless for header
     plans.  Filtering to page 1 (130 words) saves ~3,100 prompt tokens / plan.

  2. Single reference plan — ref_plan_a (commercial invoice) is irrelevant for
     Grainger-style documents.  Only ref_plan_b (Grainger) is included, saving
     ~750 prompt tokens / plan.

  3. Halved reference truncation — ref_plan_b truncated at 1 500 chars instead
     of 3 000; the header-layout section fits in the first ~1 000 chars anyway,
     saving a further ~375 prompt tokens / plan.

Total expected saving: ~4 200 prompt tokens per plan (~48 % reduction).

Usage (identical to stat_agent_six.py):
    python statistics_agent/six_tokenreduce.py \
        --tokens path/to/tokens.json --out_dir path/to/out --strategies d,e,f
"""

from __future__ import annotations

import argparse
import json
import os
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

MAX_TOKEN_ROWS = 300

# Change 3: halved truncation limit for the single reference plan
REF_PLAN_CHARS = 1500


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


# Change 1: filter tokens to page 1 only before building the prompt text
def page1_tokens(tokens_obj: dict) -> dict:
    """Return a tokens object containing only the first page."""
    pages = [p for p in tokens_obj.get("pages", []) if p.get("page") == 1]
    return {**tokens_obj, "pages": pages}


def format_tokens_for_prompt(tokens_obj: dict, max_rows: int = MAX_TOKEN_ROWS) -> str:
    lines = []
    total = 0
    for page in tokens_obj.get("pages", []):
        pg    = page.get("page", "?")
        img_w = page.get("image_w", "?")
        img_h = page.get("image_h", "?")
        lines.append(f"\n--- PAGE {pg}  (image {img_w}x{img_h} px, coords 0-1000) ---")
        for word, box in zip(page.get("words", []), page.get("boxes", [])):
            if len(box) == 4:
                lines.append(f"  {str(word):40s}  x={box[0]:4d}-{box[2]:4d}  y={box[1]:4d}-{box[3]:4d}")
                total += 1
                if total >= max_rows:
                    lines.append(f"  ... (+more tokens, showing first {max_rows})")
                    return "\n".join(lines)
    return "\n".join(lines)


def load_reference_plan(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Schema / system context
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
            "max_words_right": 3
          },
          "validate": { "regex": "^pattern$" }
        }
      },
      "records": {
        "type": "block_repeat",
        "block_start": {
          "anchor": { "words": [...], "x_range": [...], "any_y": true },
          "field": "<id_field>",
          "pick": { "type": "first_match_right_of_anchor", "y_tolerance": 5 }
        },
        "block_end": { "anchor": { "words": [...], "x_range": [...], "any_y": true } },
        "subrecords": {
          "<list_name>": {
            "type": "spatial_table_repeat",
            "header_anchor": { "words": [...], "x_range": [0, 1000] },
            "data_rows_below_header": { "max_rows": 30, "min_non_null_cols": 2,
              "stop_when_row_contains": { "words": [...], "x_range": [...] } },
            "columns": [
              { "name": "<col>", "x_range": [x1, x2] },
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
- first_match_right_of_anchor   : first token right of anchor on same row
- first_match_below_anchor      : first matching token in x_range strictly below anchor
- first_match_left_of_anchor    : first token left of anchor on same row
- collect_same_row_until_word   : collect tokens right of anchor until stop_words
- collect_same_row_right_matching : collect tokens matching word_regex right of anchor
- collect_until_anchor_word     : collect tokens across rows until stop_words

=== COORDINATE SYSTEM ===
0 = left/top edge,  1000 = right/bottom edge.
Provide x_range with ~10-20px padding around actual token positions.

=== RULES ===
1. Every anchor must use words that ACTUALLY APPEAR verbatim in the token list.
2. x_range and y_tolerance must capture the value without neighbouring tokens.
3. Add validate.regex ONLY when the format is highly predictable; omit otherwise.
4. Output ONLY valid JSON — no markdown, no explanation.
"""


# ---------------------------------------------------------------------------
# Strategies (A-F) — identical to stat_agent_six.py
# ---------------------------------------------------------------------------

STRATEGY_A = {
    "name": "anchor-right",
    "label": "plan_a",
    "instructions": textwrap.dedent("""
        PRIMARY: Use 'first_match_right_of_anchor' for all header fields.
        - Anchor on the LABEL token(s) immediately LEFT of the value.
        - Use tight x_range on the pick to capture only the value column.
        - For repeating blocks, use block_repeat with spatial_table_repeat subrecords.
        - Prefer multi-word anchors (2-3 words) for uniqueness.
        - Keep y_tolerance at 5-8.
    """).strip(),
}

STRATEGY_B = {
    "name": "anchor-below",
    "label": "plan_b",
    "instructions": textwrap.dedent("""
        PRIMARY: Use 'first_match_below_anchor' for header fields wherever
        the value appears on the ROW BELOW the column header label.
        - Anchor on the COLUMN HEADER token(s) above the value.
        - Use x_range on the pick to stay within the column band.
        - Use max_rows_below: 2-3.
        - For rows where the value IS on the same line as the label,
          fall back to collect_same_row_until_word.
        - For repeating blocks, use block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plan A wherever possible.
    """).strip(),
}

STRATEGY_C = {
    "name": "spatial-zone",
    "label": "plan_c",
    "instructions": textwrap.dedent("""
        PRIMARY: Identify values purely by their spatial ZONE (x_range + page).
        - Anchor on a STRUCTURAL marker near the top/left of each section.
        - Pick using first_match_below_anchor with SPECIFIC x_range bands.
        - Use wider x_range tolerances (+-20px) on picks but tighter validate.regex.
        - For collect fields, use collect_same_row_until_word with stop_words.
        - For repeating tables, define header_anchor using the column header row,
          then define columns purely by x_range bands.
        - Choose DIFFERENT structural anchors than Plan A and Plan B.
    """).strip(),
}

STRATEGY_D = {
    "name": "multi-word-phrase-anchor",
    "label": "plan_d",
    "instructions": textwrap.dedent("""
        PRIMARY: Use 2-4 consecutive tokens from the SAME label row as a
        multi-word anchor sequence, rather than a single word.

        Why this helps:
        - Single-word anchors are often ambiguous (the same word appears on
          multiple rows).  A 2-4 word sequence from the label row is usually
          unique and resolves the right occurrence.
        - When a label token contains special characters (dots, dashes, colons,
          ellipses appended to the end), prefer the CLEAN alphabetic words that
          sit alongside it on the same row as the anchor instead.

        Rules for this plan:
        - For each header field, inspect the label row in the token list and
          choose 2-3 consecutive pure-alphabetic tokens as the anchor words.
        - pick.type = "first_match_right_of_anchor" with x_range covering the
          right portion of the page (roughly the right 40%).
        - y_tolerance = 8-10 to handle slight vertical misalignment.
        - Omit validate.regex for any amount or total field — regex checks on
          labels with special-char tokens are unreliable.
        - For fields whose values appear BELOW the label (column-header style),
          use the multi-word column header as the anchor and
          pick.type = "first_match_below_anchor" with a column-band x_range.
        - For repeating record blocks: use block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, and C.
    """).strip(),
}

STRATEGY_E = {
    "name": "address-block-extraction",
    "label": "plan_e",
    "instructions": textwrap.dedent("""
        PRIMARY: Extract values that live inside structured address or
        payment-section blocks rather than in labelled key-value rows.

        Why this helps:
        - Some fields (IDs, account numbers, reference codes) are embedded in
          payment/remittance address blocks alongside company name, department
          label, PO box, city/state/zip — not next to a plain "KEY: value" label.
        - Other occurrences of the same field name may appear in instruction
          sentences but with different formatting (e.g. wrapped in parentheses).
          The cleanest value is usually in the address block.

        Rules for this plan:
        - Identify any structured address block on the header page (lines with
          company name, department abbreviation, postal address pattern).
        - For each value inside such a block, anchor on the SHORT label token
          that immediately precedes it on the same line (e.g. department
          abbreviation, section code, or abbreviated label like "Dept." / "Acct.").
        - pick.type = "first_match_right_of_anchor", tight x_range.
        - For fields NOT in address blocks, fall back to
          collect_same_row_until_word with appropriate stop_words.
        - For column-header fields (dates, period labels) above value rows,
          use first_match_below_anchor with column-band x_range.
        - Omit validate.regex for ID/code fields whose format is uncertain.
        - For repeating record blocks: use block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, C, and D.
    """).strip(),
}

STRATEGY_F = {
    "name": "right-half-zone-pick",
    "label": "plan_f",
    "instructions": textwrap.dedent("""
        PRIMARY: For fields where the value is far to the right of its label
        (amounts, totals, account codes in wide layouts), anchor on the
        first 1-2 clean words of the label row and use a wide pick x_range
        covering only the right half of the page.

        Why this helps:
        - Plans A/B/C often use narrow x_ranges that miss values sitting in a
          far-right column (x > 600).
        - For label rows that contain a mix of clean words and tokens with
          special characters, anchoring on the opening clean words and picking
          with a wide rightward zone is more robust than trying to match the
          special-character token directly.

        Rules for this plan:
        - For each header amount or total field: anchor on the first 1-2
          alphabetic words of its label row, pick.type = "first_match_right_of_anchor",
          pick.x_range = [500, 1000] (the entire right half).
        - y_tolerance = 8 to absorb minor row drift.
        - Do NOT add validate.regex for amount or total fields.
        - For date or period fields with column-header labels: anchor on the
          column header words, pick.type = "first_match_below_anchor",
          pick.x_range = column band, max_rows_below = 2.
        - For ID/reference fields: anchor on 2-3 label words,
          pick.type = "first_match_right_of_anchor", pick.x_range = [400, 1000].
        - For repeating record blocks: use block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, C, D, and E.
    """).strip(),
}

ALL_STRATEGIES = {
    "a": STRATEGY_A,
    "b": STRATEGY_B,
    "c": STRATEGY_C,
    "d": STRATEGY_D,
    "e": STRATEGY_E,
    "f": STRATEGY_F,
}


# ---------------------------------------------------------------------------
# Prompt builder
# Change 2: ref_plan_a removed — only the single relevant reference is included.
# Change 3: ref_plan_b capped at REF_PLAN_CHARS (1500) instead of 3000.
# ---------------------------------------------------------------------------

def build_prompt(
    tokens_text: str,
    ref_plan_b: str,
    strategy_name: str,
    strategy_instructions: str,
    doc_stem: str,
    plan_label: str,
) -> str:
    return textwrap.dedent(f"""
{SYSTEM_CONTEXT}

=== REFERENCE PLAN (summary bill style — grainger.json) ===
{ref_plan_b[:REF_PLAN_CHARS]}

=== DOCUMENT TOKENS (page 1 only) ===
{tokens_text}

=== YOUR TASK ===
Write a complete plan JSON for the document whose tokens appear above.

Strategy you MUST follow for this plan ({strategy_name}):
{strategy_instructions}

Rules:
- profile_id must be "{doc_stem}_{plan_label}"
- Identify ALL fields: header fields (dates, amounts, IDs) AND repeating records.
- Every field anchor must use words verbatim from the token list.
- All coordinates must match actual token positions shown above.
- Add validate.regex where the value format is predictable; omit otherwise.
- Output ONLY the raw JSON object — no markdown fences, no explanation.
""").strip()


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    import re
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM response")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("Incomplete JSON object in LLM response")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Token-reduced variant of stat_agent_six — generates plans A-F "
                    "using page-1-only tokens and a single reference plan."
    )
    ap.add_argument("--pdf",    help="Path to input PDF")
    ap.add_argument("--tokens", help="Path to pre-built tokens.json")
    ap.add_argument("--out_dir", default="template", help="Directory to write plan files")
    ap.add_argument("--model",   default=LLM_MODEL)
    ap.add_argument(
        "--strategies",
        default="d,e,f",
        help="Comma-separated list of strategies to run (a,b,c,d,e,f). Default: d,e,f",
    )
    ap.add_argument("--normalize-script", default="normalize_pdf.py")
    args = ap.parse_args()

    if not args.pdf and not args.tokens:
        ap.error("Provide either --pdf or --tokens")

    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY (or OPENAI_API_KEY) in environment.", file=sys.stderr)
        return 1

    selected = [s.strip().lower() for s in args.strategies.split(",") if s.strip()]
    if not selected:
        print("ERROR: --strategies cannot be empty.", file=sys.stderr)
        return 1
    unknown = [s for s in selected if s not in ALL_STRATEGIES]
    if unknown:
        print(f"ERROR: Unknown strategy letters: {unknown}", file=sys.stderr)
        return 1

    model = args.model

    # Step 1: get tokens
    if args.tokens:
        tokens_path = args.tokens
        doc_stem = Path(tokens_path).stem.replace("tokens", "doc")
    else:
        pdf_path = args.pdf
        doc_stem = Path(pdf_path).stem.replace(" ", "_").replace(".", "_")
        tokens_dir = os.path.join(args.out_dir, f"{doc_stem}_tokens")
        os.makedirs(tokens_dir, exist_ok=True)
        tokens_path = os.path.join(tokens_dir, "tokens.json")
        print(f"[1] Converting PDF → tokens: {pdf_path}")
        result = subprocess.run(
            [sys.executable, args.normalize_script, pdf_path, "--out_dir", tokens_dir],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"ERROR running {args.normalize_script}:\n{result.stderr}", file=sys.stderr)
            return 1

    tokens_obj  = load_tokens(tokens_path)
    pages       = tokens_obj.get("pages", [])
    total_words = sum(len(p.get("words", [])) for p in pages)
    p1_words    = sum(len(p.get("words", [])) for p in pages if p.get("page") == 1)
    print(f"Loaded tokens — {len(pages)} page(s), {total_words} words total, {p1_words} on page 1")

    # Change 1: restrict token text to page 1 only
    tokens_text = format_tokens_for_prompt(page1_tokens(tokens_obj))

    # Step 2: load single reference plan (Change 2: only ref_plan_b)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ref_b_candidates = [
        os.path.join(script_dir, "template", "grainger.json"),
        os.path.join(os.path.dirname(script_dir), "template", "grainger.json"),
    ]
    ref_plan_b = ""
    for candidate in ref_b_candidates:
        if os.path.exists(candidate):
            ref_plan_b = load_reference_plan(candidate)
            break

    # Step 3: generate selected plans
    os.makedirs(args.out_dir, exist_ok=True)
    output_paths: list[str] = []
    strategies_to_run = [ALL_STRATEGIES[s] for s in selected]

    for idx, strategy in enumerate(strategies_to_run, 1):
        label = strategy["label"]
        name  = strategy["name"]
        print(f"\n[{idx}/{len(strategies_to_run)}] Generating plan_{label.upper()} — strategy: {name} ...")

        prompt = build_prompt(
            tokens_text=tokens_text,
            ref_plan_b=ref_plan_b,
            strategy_name=name,
            strategy_instructions=strategy["instructions"],
            doc_stem=doc_stem,
            plan_label=label,
        )
        print(f"   Prompt size: {len(prompt)} chars (~{len(prompt)//4} tokens)")

        # Save prompt for inspection
        prompt_path = os.path.join(args.out_dir, f"{doc_stem}_{label}_prompt.txt")
        Path(prompt_path).write_text(prompt, encoding="utf-8")

        try:
            raw = llm_call(prompt, model=model)
        except Exception as e:
            print(f"   LLM call failed: {e}", file=sys.stderr)
            continue

        try:
            plan = extract_json(raw)
        except Exception as e:
            print(f"   JSON parse failed: {e}", file=sys.stderr)
            raw_path = os.path.join(args.out_dir, f"{doc_stem}_{label}_raw.txt")
            Path(raw_path).write_text(raw, encoding="utf-8")
            print(f"   Raw LLM response saved to: {raw_path}")
            continue

        out_path = os.path.join(args.out_dir, f"{doc_stem}_{label}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2, ensure_ascii=False)

        output_paths.append(out_path)
        fc = _count_fields(plan)
        print(f"   Saved: {out_path}  ({fc} fields)")

    print(f"\nDone — {len(output_paths)}/{len(strategies_to_run)} plans generated:")
    for p in output_paths:
        print(f"  {p}")

    return 0 if len(output_paths) == len(strategies_to_run) else 1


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


if __name__ == "__main__":
    sys.exit(main())
