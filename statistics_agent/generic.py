#!/usr/bin/env python3
"""
statistics_agent/generic.py

Generic adaptive extraction pipeline for ANY invoice PDF.
No hardcoded field names — discovers document structure dynamically.

Pipeline:
  1. chunkedplusa.py  -> combined_plan.json + extraction.json  (boundary-aware)
  2. Adaptive batches (A+B -> C+D -> E+F)  using consecutive logic
     - Required fields are DISCOVERED from the chunkedplusa extraction
     - Stops when all discovered header fields are non-null
       OR when a batch adds zero new field overrides (nothing left to fix)
  3. Prints final extraction summary

Usage:
    python statistics_agent/generic.py --pdf path/to/invoice.pdf
    python statistics_agent/generic.py --pdf invoice_13.pdf --out-dir results/inv13
    python statistics_agent/generic.py --tokens tokens.json \
        --base-plan combined_plan.json --base-extraction extraction.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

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
ROOT = Path(__file__).resolve().parent.parent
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


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def llm_call(prompt: str, model: str = LLM_MODEL):
    t0 = time.perf_counter()
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_API_KEY}"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE},
        timeout=180,
    )
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    d = resp.json()
    u = d.get("usage", {})
    return d["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0), elapsed


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def load_tokens(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def page1_only(tokens_obj: dict) -> dict:
    return {**tokens_obj, "pages": [p for p in tokens_obj.get("pages", []) if p.get("page") == 1]}


def format_tokens_compact_grouped(tokens_obj: dict, y_tol: int = ROW_Y_TOLERANCE) -> str:
    output: list[str] = []
    for page in tokens_obj.get("pages", []):
        pg, img_w, img_h = page.get("page", "?"), page.get("image_w", "?"), page.get("image_h", "?")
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
            output.append("y~{:4d}:  {}".format(gy, "  ".join(f"{w}[{b[0]}-{b[2]}]" for w, b in row)))
    return "\n".join(output)


# ---------------------------------------------------------------------------
# System context + strategies  (same as consecutive.py)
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
    "a": {"name": "anchor-right",               "label": "plan_a", "instructions": textwrap.dedent("""
        PRIMARY: Use 'first_match_right_of_anchor' for all header fields.
        - Anchor on the LABEL token(s) immediately LEFT of the value.
        - Use tight x_range on the pick to capture only the value column.
        - For repeating blocks, use block_repeat with spatial_table_repeat subrecords.
        - Prefer multi-word anchors (2-3 words) for uniqueness.
        - Keep y_tolerance at 5-8.
    """).strip()},
    "b": {"name": "anchor-below",               "label": "plan_b", "instructions": textwrap.dedent("""
        PRIMARY: Use 'first_match_below_anchor' for header fields wherever
        the value appears on the ROW BELOW the column header label.
        - Anchor on the COLUMN HEADER token(s) above the value.
        - Use x_range on the pick to stay within the column band.
        - Use max_rows_below: 2-3.
        - For rows where the value IS on the same line as the label,
          fall back to collect_same_row_until_word.
        - For repeating blocks, use block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plan A wherever possible.
    """).strip()},
    "c": {"name": "spatial-zone",               "label": "plan_c", "instructions": textwrap.dedent("""
        PRIMARY: Identify values purely by their spatial ZONE (x_range + page).
        - Anchor on a STRUCTURAL marker near the top/left of each section.
        - Pick using first_match_below_anchor with SPECIFIC x_range bands.
        - Use wider x_range tolerances (+-20px) on picks but tighter validate.regex.
        - For collect fields, use collect_same_row_until_word with stop_words.
        - For repeating tables, define header_anchor using the column header row,
          then define columns purely by x_range bands.
        - Choose DIFFERENT structural anchors than Plan A and Plan B.
    """).strip()},
    "d": {"name": "multi-word-phrase-anchor",    "label": "plan_d", "instructions": textwrap.dedent("""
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
    """).strip()},
    "e": {"name": "address-block-extraction",    "label": "plan_e", "instructions": textwrap.dedent("""
        PRIMARY: Extract values inside structured address/payment-section blocks.
        - IDs, account numbers, codes may be in remittance blocks not in KEY: value rows.
        - Anchor on the SHORT label token immediately before the value on the same
          line (dept abbreviation, section code, "Dept." / "Acct.").
        - pick.type = "first_match_right_of_anchor", tight x_range.
        - Non-block fields: collect_same_row_until_word with stop_words.
        - Column-header date/period fields: first_match_below_anchor.
        - Omit validate.regex for ID/code fields.
        - Repeating records: block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, C, D.
    """).strip()},
    "f": {"name": "right-half-zone-pick",        "label": "plan_f", "instructions": textwrap.dedent("""
        PRIMARY: For values far right of their label (amounts, totals),
        anchor on the first 1-2 clean label words and use a wide x_range
        covering the right half of the page.
        - Amount/total: pick.x_range = [500, 1000]. y_tolerance = 8. No regex.
        - Date/period column headers: first_match_below_anchor, column band.
        - ID/reference: pick.x_range = [400, 1000].
        - Repeating records: block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, C, D, E.
    """).strip()},
}


def build_prompt(tokens_text, ref_plan_b, strategy_key, strategy_name,
                 strategy_instructions, doc_stem, plan_label) -> str:
    ref_section = (
        f"\n=== REFERENCE PLAN (summary bill style) ===\n{ref_plan_b[:REF_PLAN_CHARS]}\n"
        if strategy_key not in NO_REF_STRATEGIES and ref_plan_b else ""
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
# JSON / extraction helpers
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    import re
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
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(merged_plan, tf)
        plan_tmp = tf.name
    out_tmp = plan_tmp.replace(".json", "_out.json")
    try:
        subprocess.run(
            [sys.executable, str(EXTRACT_PY), "--plan", plan_tmp, "--tokens", tokens_path, "--out", out_tmp],
            capture_output=True, text=True, timeout=60, cwd=cwd,
        )
        return json.loads(Path(out_tmp).read_text(encoding="utf-8")) if Path(out_tmp).exists() else {}
    finally:
        for p in (plan_tmp, out_tmp):
            try:
                os.unlink(p)
            except OSError:
                pass


def add_plans_to_merged(merged: dict, new_plans: dict, base_ext: dict, overridden: set) -> int:
    """
    Merge header field overrides from LLM plans into the merged plan.
    Only adds fields that are null/missing in base_ext.
    Records blocks are intentionally excluded — strategies A-F generate poor
    table specs (non-generalising anchors). Use run_record_step() for tables.
    """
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


# ---------------------------------------------------------------------------
# Generic sufficiency check  (no hardcoded field names)
# ---------------------------------------------------------------------------

def discover_fields(extraction: dict) -> list[str]:
    """Return all header field names present in the extraction (null or not)."""
    return list((extraction.get("fields") or {}).keys())


def check_sufficient(
    extraction: dict,
    required_fields: list[str],
    n_added: int,
    ignore_matched: bool = False,
) -> tuple[int, int, bool]:
    """
    sufficient = all required fields non-null  OR  batch added nothing new.
    ignore_matched: skip the matched==total check (used when required_fields
                    was just discovered from this same extraction — they are
                    always all non-null by definition, so the check is meaningless).
    Returns (matched, total, sufficient).
    """
    ext_f   = extraction.get("fields") or {}
    matched = sum(1 for k in required_fields if ext_f.get(k))
    total   = len(required_fields)
    sufficient = (not ignore_matched and matched == total) or (n_added == 0)
    return matched, total, sufficient


def _has_empty_records(ext: dict) -> bool:
    """True when extraction has no records, or all records are empty dicts."""
    records = ext.get("records") or []
    return len(records) == 0 or all(not r for r in records)


# ---------------------------------------------------------------------------
# Record counting helpers
# ---------------------------------------------------------------------------

def _count_tables(ext: dict) -> int:
    """Number of non-empty top-level records."""
    return sum(1 for r in (ext.get("records") or []) if r)


def _count_rows(ext: dict) -> int:
    """Total sub-rows (any list-of-dict value) across all records."""
    total = 0
    for rec in (ext.get("records") or []):
        for v in rec.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                total += len(v)
    return total


# ---------------------------------------------------------------------------
# Targeted record extraction
# ---------------------------------------------------------------------------

def build_record_prompt(tokens_text: str, doc_stem: str, min_tables: int, min_records: int) -> str:
    max_rows = max(min_records, 50)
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

CRITICAL rules for the JSON structure — the extractor will silently return [] if these are wrong:
- "page_scope" MUST be {{"pages": [N]}} — a dict with a pages list, NOT a string like "all"
- "records.type" MUST be "block_repeat" at the TOP level of the records object (not nested)
- "records.block_start.anchor.words" MUST contain EXACTLY ONE word — the FIRST column header token
  (e.g. ["Item"] not ["Item", "Description", ...]). This is critical: using multiple words causes the
  anchor to resolve to the LAST matched word, which excludes earlier header tokens from the block.
- "records.block_end.anchor.words" = a single token that marks the END of the table (e.g. ["Subtotal"])
- "records.subrecords" is a dict; each value MUST have "type": "spatial_table_repeat"
- "subrecords.ITEMNAME.header_anchor.words" MUST also be a single word — the FIRST column header token
  (same as block_start.anchor.words)
- "subrecords.ITEMNAME.columns" is a LIST of objects with "name" and "x_range"
- x_range values come from the column header token's x1/x2 coordinates (add ~10px padding each side)
- "data_rows_below_header.max_rows" should be large enough to capture all data rows
- If the table spans pages 1 and 2, set "pages": [1, 2]

=== DOCUMENT TOKENS (all pages, row-grouped compact) ===
{tokens_text}

=== YOUR TASK ===
Find the repeating table(s) in this document (at least {min_tables} table with {min_records} data rows).

Steps:
1. Locate the column header row (a row with label tokens like Item, Description, Qty, Price, Amount).
2. Set block_start.anchor.words to ["FIRST_HEADER_TOKEN"] — use ONLY the first column header token.
3. Set header_anchor.words to the SAME single token as block_start.
4. Find a footer row below the table (e.g. "Subtotal") and set block_end.anchor.words to ["Subtotal"].
5. For EACH column, measure x1 and x2 from the header token coordinates in the token list.
   Set x_range = [x1-10, x2+10]. Name each column after what it contains.
6. Set page_scope.pages to include all pages where data rows appear.

Output ONLY the raw JSON object — no markdown fences, no explanation.
profile_id must be "{doc_stem}_records"
""").strip()


def run_record_step(
    merged: dict,
    tokens_obj: dict,
    tokens_path: str,
    doc_stem: str,
    min_tables: int,
    min_records: int,
    model: str,
    out_dir: Path,
) -> tuple[dict, dict, int, int, float]:
    """
    Targeted LLM call to extract repeating table records.
    Uses ALL pages (not just page 1) so tables spanning multiple pages are captured.
    Returns (updated_merged, extraction, ptok, ctok, elapsed_s).
    """
    tokens_text_all = format_tokens_compact_grouped(tokens_obj)  # all pages
    prompt = build_record_prompt(tokens_text_all, doc_stem, min_tables, min_records)

    print(f"  Record targeting prompt: ~{len(prompt)//4} tok ...", end=" ", flush=True)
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

    # Merge record layouts into a copy of the merged plan (all pages, not page-1-only)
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
# Step 1+2: chunkedplusa (normalize + plan generation)
# ---------------------------------------------------------------------------

def run_chunkedplusa(pdf_path: Path, out_dir: Path, ref_plan: Path | None = None) -> tuple[Path, Path]:
    """
    Run chunkedplusa.py on the PDF. Returns (combined_plan_path, extraction_path).
    """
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
        print(f"  WARNING: chunkedplusa exited with code {result.returncode}", file=sys.stderr)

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

def run_generic(
    pdf_path: Path | None,
    out_dir: Path,
    tokens_path: Path | None = None,
    base_plan_path: Path | None = None,
    base_ext_path: Path | None = None,
    ref_plan_path: Path | None = None,
    model: str = LLM_MODEL,
    save_merged_plan: Path | None = None,
    min_tables: int = 0,
    min_records: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1+2: generate plan and base extraction if not supplied
    if pdf_path is not None:
        base_plan_path, base_ext_path = run_chunkedplusa(pdf_path, out_dir, ref_plan_path)
        # tokens.json is produced by chunkedplusa inside a sub-dir
        if tokens_path is None:
            stem = pdf_path.stem.replace(" ", "_").replace(".", "_")
            tokens_path = out_dir / f"{stem}_tokens" / "tokens.json"
            if not tokens_path.exists():
                # fallback: search for tokens.json in out_dir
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

    # Discover required fields from base extraction (generic — no hardcoding)
    required_fields = discover_fields(base_ext)
    n_base_non_null = sum(1 for k in required_fields if (base_ext.get("fields") or {}).get(k))
    if required_fields:
        print(f"\nDiscovered {len(required_fields)} header fields from base extraction "
              f"({n_base_non_null} non-null): {required_fields}")
    else:
        print("\nBase extraction has no header fields — will discover from first LLM batch.")

    # Load reference plan for prompt context (optional)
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

    # Build page-1 compact tokens text
    tokens_obj  = load_tokens(str(tokens_path))
    p1_obj      = page1_only(tokens_obj)
    tokens_text = format_tokens_compact_grouped(p1_obj)
    doc_stem    = tokens_path.parent.stem.replace("_tokens", "") or "doc"

    print(f"Page-1 tokens: {len(tokens_text)} chars (~{len(tokens_text)//4} estimated tokens)")

    # Merged plan accumulates across batches
    merged     = copy.deepcopy(base_plan)
    overridden: set[str] = set()
    cum_ptok = cum_ctok = 0
    cum_time = 0.0
    batch_reports: list[dict] = []
    last_ext = base_ext  # track best extraction

    # Check if base extraction is already sufficient (only when fields were discovered)
    if required_fields:
        matched, total, sufficient = check_sufficient(base_ext, required_fields, n_added=1)
        print(f"\nBase extraction coverage: {matched}/{total} header fields non-null")
        if sufficient and matched == total:
            print("  All fields already non-null after chunkedplusa — skipping LLM batches.")
            if save_merged_plan:
                save_merged_plan.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
            (out_dir / "extraction_records.json").write_text(
                json.dumps(base_ext, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            _print_summary(base_ext, batch_reports, cum_ptok, cum_ctok, cum_time)
            return base_ext
    else:
        print("\nBase extraction coverage: 0/0 — running LLM batches to discover fields.")

    for batch_num, strategy_keys in enumerate(BATCHES, 1):
        print(f"\n{'='*60}")
        print(f"Batch {batch_num} — plans: {', '.join(k.upper() for k in strategy_keys)}")
        print(f"{'='*60}")

        batch_ptok = batch_ctok = 0
        batch_time = 0.0
        new_plans: dict[str, dict] = {}

        for s_key in strategy_keys:
            strat  = ALL_STRATEGIES[s_key]
            prompt = build_prompt(
                tokens_text=tokens_text,
                ref_plan_b=ref_plan_b,
                strategy_key=s_key,
                strategy_name=strat["name"],
                strategy_instructions=strat["instructions"],
                doc_stem=doc_stem,
                plan_label=strat["label"],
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

            # Save individual plan JSON
            plan_file = out_dir / f"{doc_stem}_{strat['label']}.json"
            plan_file.write_text(
                json.dumps(new_plans.get(s_key) or {}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        n_added = add_plans_to_merged(merged, new_plans, base_ext, overridden)
        print(f"\n  Merged: {n_added} new field overrides  ({len(merged['layouts'])} total layouts)")

        print("  Extracting ...", end=" ", flush=True)
        t0 = time.perf_counter()
        ext = run_extract(merged, str(tokens_path), str(ROOT))
        t_ext = time.perf_counter() - t0
        _clean_parens(ext)
        _dedup_records(ext)
        print(f"{t_ext:.1f}s")
        last_ext = ext

        (out_dir / f"extraction_batch{batch_num}.json").write_text(
            json.dumps(ext, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Discover required_fields from this batch if still unknown.
        # Set ignore_matched=True so we don't stop just because the fields we
        # just discovered happen to all be non-null — run at least one more batch.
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
        print(f"  Tokens : batch p={batch_ptok} c={batch_ctok}  cumul p={cum_ptok} c={cum_ctok}")
        print(f"  Time   : LLM {batch_time:.1f}s + extract {t_ext:.1f}s  cumul {cum_time:.1f}s")

        if sufficient:
            print(f"\n  OK Sufficient — stopping after Batch {batch_num} ({reason}).")
            break
        elif batch_num < len(BATCHES):
            print(f"\n  XX Not sufficient — escalating to Batch {batch_num + 1}.")
        else:
            print(f"\n  XX All batches exhausted. Best: {matched}/{total}.")

    # --- Targeted record extraction ---
    # Always auto-trigger when records are empty (even if user didn't set min_tables/min_records).
    effective_min_tables  = min_tables  if min_tables  > 0 else (1 if _has_empty_records(last_ext) else 0)
    effective_min_records = min_records if min_records > 0 else (1 if _has_empty_records(last_ext) else 0)

    if effective_min_tables > 0 or effective_min_records > 0:
        cur_tables = _count_tables(last_ext)
        cur_rows   = _count_rows(last_ext)
        need_tables = effective_min_tables  > 0 and cur_tables < effective_min_tables
        need_rows   = effective_min_records > 0 and cur_rows   < effective_min_records

        if need_tables or need_rows:
            print(f"\n{'='*60}")
            print(f"Record targeting — need: {effective_min_tables} tables / {effective_min_records} rows  "
                  f"have: {cur_tables} / {cur_rows}")
            print(f"{'='*60}")
            merged, rec_ext, rpt, rct, relapsed = run_record_step(
                merged, tokens_obj, str(tokens_path), doc_stem,
                effective_min_tables, effective_min_records, model, out_dir,
            )
            cum_ptok += rpt; cum_ctok += rct; cum_time += relapsed
            if rec_ext:
                new_tables = _count_tables(rec_ext)
                new_rows   = _count_rows(rec_ext)
                # Merge: keep header fields from the batch phase; take records from
                # the record step (better table specs). Never discard good header data.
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
                print(f"  [{ok_t}] tables: {cur_tables} -> {new_tables} (need {effective_min_tables})")
                print(f"  [{ok_r}] rows  : {cur_rows}   -> {new_rows}   (need {effective_min_records})")
        else:
            print(f"\nRecord requirements already met: {cur_tables} tables, {cur_rows} rows")
            # Still write the final extraction so there's always an output file
            (out_dir / "extraction_records.json").write_text(
                json.dumps(last_ext, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    # Always write the final extraction output
    (out_dir / "extraction_records.json").write_text(
        json.dumps(last_ext, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Save merged plan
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
    }
    (out_dir / "generic_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _print_summary(last_ext, batch_reports, cum_ptok, cum_ctok, cum_time)
    return last_ext


def _print_summary(ext: dict, batch_reports: list[dict], ptok: int, ctok: int, elapsed: float) -> None:
    print(f"\n{'='*60}")
    print("GENERIC PIPELINE RESULT")
    print(f"{'='*60}")

    fields = ext.get("fields") or {}
    records = ext.get("records") or []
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
        description="Generic adaptive extraction pipeline — no hardcoded field names."
    )
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pdf",    help="Path to any invoice PDF (runs chunkedplusa internally)")
    grp.add_argument("--tokens", help="Path to existing tokens.json (skip normalize)")

    ap.add_argument("--base-plan",       default="", help="combined_plan.json (required with --tokens)")
    ap.add_argument("--base-extraction", default="", help="extraction.json    (required with --tokens)")
    ap.add_argument("--ref-plan",        default="", help="Optional reference plan JSON for prompt context")
    ap.add_argument("--out-dir",         default="", help="Output directory (default: next to input)")
    ap.add_argument("--save-merged-plan",default="", help="Save final merged plan here (for orchestrator)")
    ap.add_argument("--min-tables",  type=int, default=0, help="Minimum number of record groups expected (0=skip)")
    ap.add_argument("--min-records", type=int, default=0, help="Minimum total sub-rows expected (0=skip)")
    ap.add_argument("--model",           default=LLM_MODEL)
    args = ap.parse_args()

    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY in environment.", file=sys.stderr)
        return 1

    if args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
            return 1
        default_out = pdf_path.parent / f"results_generic_{pdf_path.stem}"
        out_dir = Path(args.out_dir) if args.out_dir else default_out
        run_generic(
            pdf_path=pdf_path,
            out_dir=out_dir,
            ref_plan_path=Path(args.ref_plan) if args.ref_plan else None,
            model=args.model,
            save_merged_plan=Path(args.save_merged_plan) if args.save_merged_plan else None,
            min_tables=args.min_tables,
            min_records=args.min_records,
        )
    else:
        # --tokens mode: all three paths must be provided
        for flag, val in [("--base-plan", args.base_plan), ("--base-extraction", args.base_extraction)]:
            if not val:
                print(f"ERROR: {flag} is required when using --tokens", file=sys.stderr)
                return 1
        tokens_p  = Path(args.tokens)
        out_dir   = Path(args.out_dir) if args.out_dir else tokens_p.parent / "results_generic"
        run_generic(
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
