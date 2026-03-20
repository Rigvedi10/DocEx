#!/usr/bin/env python3
"""
statistics_agent/token_reduceb.py

Builds on six_tokenreduce.py (changes 1-3) with all four additional reductions:

  Change 1 — Compact token format
      Per-token notation trimmed to bare minimum: word followed by
      comma-separated x1,y1,x2,y2 on the same line.

  Change 2 — Rules-only SYSTEM_CONTEXT
      Full nested JSON schema example removed; only pick-type list + 4 rules kept.

  Change 3 — No reference plan for strategies D, E, F
      D/E/F have explicit instructions; no example plan needed. Saves ~375
      tokens each.

  Change 4 — Row-grouped token format
      Tokens on the same line grouped together, y shown once per row.

  Changes 1 + 4 combined:
      Row-grouped layout where each token within a row is shown as
      "WORD[x1-x2]" (y is already given once for the row), maximising
      compression while keeping the spatial information fully readable:
          y~ 263:  ACCOUNTS[45-128]  PAYABLE[134-198]  Dept.[210-235]  804433613[240-310]

Usage:
    python statistics_agent/token_reduceb.py \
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

REF_PLAN_CHARS    = 1500
NO_REF_STRATEGIES = {"d", "e", "f"}   # change 3
ROW_Y_TOLERANCE   = 5                  # change 4


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def llm_call(prompt: str, model: str = LLM_MODEL) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }
    body = {
        "model":       model,
        "messages":    [{"role": "user", "content": prompt}],
        "max_tokens":  MAX_TOKENS,
        "temperature": TEMPERATURE,
    }
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers=headers, json=body, timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def load_tokens(tokens_path: str) -> dict:
    with open(tokens_path, encoding="utf-8") as f:
        return json.load(f)


def page1_tokens(tokens_obj: dict) -> dict:
    """Return tokens object containing only page 1 (change 1, from six_tokenreduce)."""
    pages = [p for p in tokens_obj.get("pages", []) if p.get("page") == 1]
    return {**tokens_obj, "pages": pages}


# Changes 1 + 4 combined: row-grouped with compact per-token notation
def format_tokens_compact_grouped(tokens_obj: dict, y_tol: int = ROW_Y_TOLERANCE) -> str:
    """
    Group tokens by horizontal line (y-midpoint within y_tol px).
    Within each group show y once, then each token as WORD[x1-x2].
    This combines the row-grouping of change 4 with the compact notation
    of change 1 (y shown once per group, x1/x2 inline per token).

    Example output:
        PAGE 1  (792x1024 px, coords 0-1000)
        y~ 100:  GRAINGER[28-186]  Summary[200-271]  Bill[278-306]
        y~ 263:  ACCOUNTS[45-128]  PAYABLE[134-198]  Dept.[210-235]  804433613[240-310]
    """
    output: list[str] = []
    for page in tokens_obj.get("pages", []):
        pg    = page.get("page", "?")
        img_w = page.get("image_w", "?")
        img_h = page.get("image_h", "?")
        output.append(f"\nPAGE {pg}  ({img_w}x{img_h} px, coords 0-1000)")

        groups: dict[int, list[tuple[str, list[int]]]] = {}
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
            # Change 1 applied within each group: WORD[x1-x2] (y already on row label)
            tok_strs = "  ".join(f"{w}[{b[0]}-{b[2]}]" for w, b in row)
            output.append(f"y~{gy:4d}:  {tok_strs}")

    return "\n".join(output)


def load_reference_plan(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Change 2: rules-only SYSTEM_CONTEXT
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


# ---------------------------------------------------------------------------
# Strategies A-F
# ---------------------------------------------------------------------------

STRATEGY_A = {
    "name": "anchor-right", "label": "plan_a",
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
    "name": "anchor-below", "label": "plan_b",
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
    "name": "spatial-zone", "label": "plan_c",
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
    "name": "multi-word-phrase-anchor", "label": "plan_d",
    "instructions": textwrap.dedent("""
        PRIMARY: Use 2-4 consecutive tokens from the SAME label row as a
        multi-word anchor sequence, rather than a single word.
        - Single-word anchors are often ambiguous; a 2-4 word sequence is unique.
        - When a label token has special characters, prefer clean alphabetic words
          on the same row as the anchor instead.
        - pick.type = "first_match_right_of_anchor", x_range = right 40% of page.
        - y_tolerance = 8-10. Omit validate.regex for amount/total fields.
        - Column-header fields: first_match_below_anchor with column-band x_range.
        - Repeating records: block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, C.
    """).strip(),
}

STRATEGY_E = {
    "name": "address-block-extraction", "label": "plan_e",
    "instructions": textwrap.dedent("""
        PRIMARY: Extract values inside structured address/payment-section blocks.
        - IDs, account numbers, codes may be in remittance blocks (company name,
          dept label, PO box, city/state/zip) not in plain KEY: value rows.
        - Anchor on the SHORT label token immediately before the value on the same
          line (dept abbreviation, section code, "Dept." / "Acct.").
        - pick.type = "first_match_right_of_anchor", tight x_range.
        - Non-block fields: collect_same_row_until_word with stop_words.
        - Column-header date/period fields: first_match_below_anchor.
        - Omit validate.regex for ID/code fields.
        - Repeating records: block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, C, D.
    """).strip(),
}

STRATEGY_F = {
    "name": "right-half-zone-pick", "label": "plan_f",
    "instructions": textwrap.dedent("""
        PRIMARY: For values far right of their label (amounts, totals, wide
        layouts), anchor on the first 1-2 clean label words and use a wide
        pick x_range covering the right half of the page.
        - Amount/total fields: pick.x_range = [500, 1000]. y_tolerance = 8.
          Do NOT add validate.regex.
        - Date/period column-header fields: first_match_below_anchor,
          pick.x_range = column band, max_rows_below = 2.
        - ID/reference fields: pick.x_range = [400, 1000].
        - Repeating records: block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, C, D, E.
    """).strip(),
}

ALL_STRATEGIES = {
    "a": STRATEGY_A, "b": STRATEGY_B, "c": STRATEGY_C,
    "d": STRATEGY_D, "e": STRATEGY_E, "f": STRATEGY_F,
}


# ---------------------------------------------------------------------------
# Prompt builder (all four changes applied)
# ---------------------------------------------------------------------------

def build_prompt(
    tokens_text: str,
    ref_plan_b: str,
    strategy_key: str,
    strategy_name: str,
    strategy_instructions: str,
    doc_stem: str,
    plan_label: str,
) -> str:
    # Change 3: omit reference plan for D/E/F
    ref_section = (
        f"\n=== REFERENCE PLAN (summary bill style) ===\n{ref_plan_b[:REF_PLAN_CHARS]}\n"
        if strategy_key not in NO_REF_STRATEGIES else ""
    )
    return textwrap.dedent(f"""
{SYSTEM_CONTEXT}
{ref_section}
=== DOCUMENT TOKENS (page 1, row-grouped compact) ===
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
    text  = re.sub(r"```(?:json)?", "", text).strip()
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
        description="Token-reduced variant B: all four changes (1-4)."
    )
    ap.add_argument("--pdf",    help="Path to input PDF")
    ap.add_argument("--tokens", help="Path to pre-built tokens.json")
    ap.add_argument("--out_dir",  default="template")
    ap.add_argument("--model",    default=LLM_MODEL)
    ap.add_argument("--strategies", default="d,e,f")
    ap.add_argument("--normalize-script", default="normalize_pdf.py")
    args = ap.parse_args()

    if not args.pdf and not args.tokens:
        ap.error("Provide either --pdf or --tokens")
    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY in environment.", file=sys.stderr)
        return 1

    selected = [s.strip().lower() for s in args.strategies.split(",") if s.strip()]
    unknown  = [s for s in selected if s not in ALL_STRATEGIES]
    if unknown:
        print(f"ERROR: Unknown strategy letters: {unknown}", file=sys.stderr)
        return 1

    if args.tokens:
        tokens_path = args.tokens
        doc_stem    = Path(tokens_path).stem.replace("tokens", "doc")
    else:
        pdf_path    = args.pdf
        doc_stem    = Path(pdf_path).stem.replace(" ", "_").replace(".", "_")
        tokens_dir  = os.path.join(args.out_dir, f"{doc_stem}_tokens")
        os.makedirs(tokens_dir, exist_ok=True)
        tokens_path = os.path.join(tokens_dir, "tokens.json")
        result = subprocess.run(
            [sys.executable, args.normalize_script, pdf_path, "--out_dir", tokens_dir],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"ERROR: {result.stderr}", file=sys.stderr)
            return 1

    tokens_obj  = load_tokens(tokens_path)
    pages       = tokens_obj.get("pages", [])
    p1_words    = sum(len(p.get("words", [])) for p in pages if p.get("page") == 1)
    print(f"Loaded tokens — {len(pages)} page(s), {p1_words} words on page 1")

    # Change 1 (from six_tokenreduce): page-1 only
    # Changes 1 + 4: compact row-grouped format
    p1_obj      = {**tokens_obj, "pages": [p for p in pages if p.get("page") == 1]}
    tokens_text = format_tokens_compact_grouped(p1_obj)
    print(f"Tokens text: {len(tokens_text)} chars (~{len(tokens_text)//4} tokens, compact+grouped)")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ref_plan_b = ""
    for candidate in [
        os.path.join(script_dir, "template", "grainger.json"),
        os.path.join(os.path.dirname(script_dir), "template", "grainger.json"),
    ]:
        if os.path.exists(candidate):
            ref_plan_b = load_reference_plan(candidate)
            break

    os.makedirs(args.out_dir, exist_ok=True)
    output_paths: list[str] = []

    for idx, s_key in enumerate(selected, 1):
        strategy  = ALL_STRATEGIES[s_key]
        label     = strategy["label"]
        name      = strategy["name"]
        using_ref = s_key not in NO_REF_STRATEGIES
        print(f"\n[{idx}/{len(selected)}] Plan {s_key.upper()} ({name}) "
              f"[ref={'yes' if using_ref else 'no'}] ...")

        prompt = build_prompt(
            tokens_text=tokens_text,
            ref_plan_b=ref_plan_b,
            strategy_key=s_key,
            strategy_name=name,
            strategy_instructions=strategy["instructions"],
            doc_stem=doc_stem,
            plan_label=label,
        )
        print(f"   Prompt: {len(prompt)} chars (~{len(prompt)//4} tokens)")

        Path(os.path.join(args.out_dir, f"{doc_stem}_{label}_prompt.txt")).write_text(
            prompt, encoding="utf-8"
        )

        try:
            raw = llm_call(prompt, model=args.model)
        except Exception as e:
            print(f"   LLM call failed: {e}", file=sys.stderr)
            continue

        try:
            plan = extract_json(raw)
        except Exception as e:
            print(f"   JSON parse failed: {e}", file=sys.stderr)
            Path(os.path.join(args.out_dir, f"{doc_stem}_{label}_raw.txt")).write_text(
                raw, encoding="utf-8"
            )
            continue

        out_path = os.path.join(args.out_dir, f"{doc_stem}_{label}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2, ensure_ascii=False)
        output_paths.append(out_path)
        print(f"   Saved: {out_path}  ({_count_fields(plan)} fields)")

    print(f"\nDone — {len(output_paths)}/{len(selected)} plans generated")
    return 0 if len(output_paths) == len(selected) else 1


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
