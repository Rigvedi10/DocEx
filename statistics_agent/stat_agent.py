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

GROQ_API_KEY   = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY", "")
GROQ_BASE_URL  = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL      = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS     = 8192
TEMPERATURE    = 0.2

# How many tokens to show in the prompt (keeps prompt size manageable)
MAX_TOKEN_ROWS = 300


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
    """Return a compact text table of words+boxes for the LLM."""
    lines = []
    total = 0
    for page in tokens_obj.get("pages", []):
        pg = page.get("page", "?")
        img_w = page.get("image_w", "?")
        img_h = page.get("image_h", "?")
        lines.append(f"\n--- PAGE {pg}  (image {img_w}x{img_h} px, coords normalised 0-1000) ---")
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
# Prompt builders — one per strategy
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
      "page_scope": { "pages": [1] },          // or "2.." for page 2+
      "fields": {
        "<field_name>": {
          "anchor": {
            "words": ["WORD1", "WORD2"],         // sequence of tokens to find
            "x_range": [x1, x2],                // optional: only match in this x band
            "any_y": true                        // optional: search all rows
          },
          "pick": {
            "type": "<pick_type>",              // see pick types below
            "x_range": [x1, x2],               // spatial zone for value
            "y_tolerance": 6,                   // px — same-row tolerance
            "max_words_right": 2,
            "max_rows_below": 4,
            "stop_words": ["STOP"],
            "max_words": 5,
            "join": " "
          },
          "validate": { "regex": "^pattern$" }  // optional value check
        }
      },
      "records": {                               // optional repeating blocks
        "type": "block_repeat",
        "block_start": {
          "anchor": { "words": [...], "x_range": [...], "any_y": true },
          "field": "<field_name_of_block_id>",
          "pick": { "type": "first_match_right_of_anchor", "y_tolerance": 5, "max_words_right": 2 }
        },
        "block_end": {
          "anchor": { "words": [...], "x_range": [...], "any_y": true }
        },
        "subrecords": {
          "<list_name>": {
            "type": "spatial_table_repeat",
            "header_anchor": { "words": [...], "x_range": [0, 1000] },
            "data_rows_below_header": { "max_rows": 30, "min_non_null_cols": 2,
              "stop_when_row_contains": { "words": [...], "x_range": [...] } },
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
- first_match_right_of_anchor   : first token right of anchor on same row
- first_match_below_anchor      : first matching token in x_range below anchor
- first_match_left_of_anchor    : first token left of anchor on same row
- collect_same_row_until_word   : collect tokens right of anchor until stop_words
- collect_same_row_right_matching : collect tokens matching word_regex right of anchor
- collect_until_anchor_word     : collect tokens across rows until stop_words

=== COORDINATE SYSTEM ===
All coordinates (x_range, y values) are normalised 0-1000 where:
  0   = left/top edge of the page image
  1000 = right/bottom edge of the page image
Provide x_range with ~10-20px padding around actual token positions.

=== RULES ===
1. Every anchor must use words that actually appear in the token list.
2. x_range and y_tolerance must be sized to capture the value without
   capturing neighbouring unrelated tokens.
3. validate.regex should tightly match the expected value format.
4. Output ONLY valid JSON — no markdown, no explanation outside the JSON.
"""


def build_prompt(
    tokens_text: str,
    ref_plan_a: str,
    ref_plan_b: str,
    strategy_name: str,
    strategy_instructions: str,
    doc_stem: str,
    plan_label: str,
) -> str:
    return textwrap.dedent(f"""
{SYSTEM_CONTEXT}

=== REFERENCE PLAN A (commercial invoice style — gp.json) ===
{ref_plan_a[:3000]}

=== REFERENCE PLAN B (summary bill style — grainger.json) ===
{ref_plan_b[:3000]}

=== DOCUMENT TOKENS (word  x1-x2  y1-y2, normalised 0-1000) ===
{tokens_text}

=== YOUR TASK ===
Write a complete plan JSON for the document whose tokens are above.

Strategy you MUST follow for this plan ({strategy_name}):
{strategy_instructions}

Rules:
- profile_id must be "{doc_stem}_{plan_label}"
- Identify ALL fields that can be extracted: header fields (dates, amounts,
  totals, IDs) AND repeating record fields (line items, PO blocks, etc.)
- Every field must have an anchor whose words appear verbatim in the token list.
- All coordinates must match actual token positions shown above.
- Add validate.regex for every field where the value format is predictable.
- Output ONLY the raw JSON object — no markdown fences, no explanation.
""").strip()


STRATEGY_A = {
    "name": "anchor-right",
    "label": "plan_a",
    "instructions": textwrap.dedent("""
        PRIMARY: Use 'first_match_right_of_anchor' for all header fields.
        - Anchor on the LABEL token(s) that appear immediately LEFT of the value.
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
        - Anchor on a STRUCTURAL marker near the top/left of each section
          (e.g. a section title, page header, or document type label).
        - Pick using first_match_below_anchor with SPECIFIC x_range bands
          that correspond to exact column positions of values.
        - Use wider x_range tolerances (±20px) on picks but tighter validate.regex.
        - For collect fields, use collect_same_row_until_word with stop_words.
        - For repeating tables, define header_anchor using the column header row,
          then define columns purely by their x_range bands — no word matching.
        - Choose DIFFERENT structural anchors than Plan A and Plan B.
    """).strip(),
}

STRATEGIES = [STRATEGY_A, STRATEGY_B, STRATEGY_C]


# ---------------------------------------------------------------------------
# JSON extraction from LLM response
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    """Pull the first complete JSON object out of an LLM response."""
    import re
    # Strip markdown code fences
    text = re.sub(r"```(?:json)?", "", text).strip()
    # Find outermost { ... }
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
    ap = argparse.ArgumentParser(description="Generate 3 diverse extraction plans for a PDF")
    ap.add_argument("--pdf",    help="Path to input PDF")
    ap.add_argument("--tokens", help="Path to pre-built tokens.json (skip PDF conversion)")
    ap.add_argument("--out_dir", default="template", help="Directory to write plan files")
    ap.add_argument("--model",  default=LLM_MODEL, help="LLM model name")
    ap.add_argument("--normalize-script", default="normalize_pdf.py",
                    help="Script to convert PDF to tokens.json")
    args = ap.parse_args()

    if not args.pdf and not args.tokens:
        ap.error("Provide either --pdf or --tokens")

    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY (or OPENAI_API_KEY) in environment or .env", file=sys.stderr)
        return 1

    # Override model if specified
    model = args.model

    # ── Step 1: get tokens ────────────────────────────────────────────────────
    if args.tokens:
        tokens_path = args.tokens
        doc_stem = Path(tokens_path).stem.replace("tokens", "doc")
    else:
        pdf_path = args.pdf
        doc_stem = Path(pdf_path).stem.replace(" ", "_").replace(".", "_")
        tokens_dir = os.path.join(args.out_dir, f"{doc_stem}_tokens")
        os.makedirs(tokens_dir, exist_ok=True)
        tokens_path = os.path.join(tokens_dir, "tokens.json")
        print(f"[1/4] Converting PDF → tokens: {pdf_path}")
        result = subprocess.run(
            [sys.executable, args.normalize_script, pdf_path, "--out_dir", tokens_dir],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"ERROR running {args.normalize_script}:\n{result.stderr}", file=sys.stderr)
            return 1
        print(f"      Tokens saved to: {tokens_path}")

    tokens_obj = load_tokens(tokens_path)
    pages = tokens_obj.get("pages", [])
    total_words = sum(len(p.get("words", [])) for p in pages)
    print(f"[2/4] Loaded tokens — {len(pages)} page(s), {total_words} words")

    tokens_text = format_tokens_for_prompt(tokens_obj)

    # ── Step 2: load reference plans ─────────────────────────────────────────
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ref_a_path = os.path.join(script_dir, "template", "gp.json")
    ref_b_path = os.path.join(script_dir, "template", "grainger.json")

    ref_plan_a = load_reference_plan(ref_a_path) if os.path.exists(ref_a_path) else ""
    ref_plan_b = load_reference_plan(ref_b_path) if os.path.exists(ref_b_path) else ""

    # ── Step 3: generate 3 plans ──────────────────────────────────────────────
    os.makedirs(args.out_dir, exist_ok=True)
    output_paths = []

    for idx, strategy in enumerate(STRATEGIES, 1):
        print(f"[3/4] Generating plan {idx}/3 — strategy: {strategy['name']} …")

        prompt = build_prompt(
            tokens_text=tokens_text,
            ref_plan_a=ref_plan_a,
            ref_plan_b=ref_plan_b,
            strategy_name=strategy["name"],
            strategy_instructions=strategy["instructions"],
            doc_stem=doc_stem,
            plan_label=strategy["label"],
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
            # Save raw response for debugging
            raw_path = os.path.join(args.out_dir, f"{doc_stem}_{strategy['label']}_raw.txt")
            Path(raw_path).write_text(raw, encoding="utf-8")
            print(f"   Raw LLM response saved to: {raw_path}")
            continue

        out_path = os.path.join(args.out_dir, f"{doc_stem}_{strategy['label']}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2, ensure_ascii=False)

        output_paths.append(out_path)
        fields_count = _count_fields(plan)
        print(f"   ✓ Saved: {out_path}  ({fields_count} fields defined)")

    # ── Step 4: summary ───────────────────────────────────────────────────────
    print(f"\n[4/4] Done — {len(output_paths)}/3 plans generated:")
    for p in output_paths:
        print(f"      {p}")

    if len(output_paths) == 3:
        print("\nTip: run each plan through extract.py and compare coverage:")
        stem = doc_stem
        print(f"  python extract.py --plan template/{stem}_plan_a.json --tokens {tokens_path}")
        print(f"  python extract.py --plan template/{stem}_plan_b.json --tokens {tokens_path}")
        print(f"  python extract.py --plan template/{stem}_plan_c.json --tokens {tokens_path}")

    return 0 if len(output_paths) == 3 else 1


def _count_fields(plan: Any) -> int:
    """Count total fields defined across all layouts."""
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
