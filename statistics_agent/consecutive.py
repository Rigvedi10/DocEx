#!/usr/bin/env python3
"""
statistics_agent/consecutive.py

Adaptive consecutive plan pipeline with all four token-reduction changes:

  Token reductions (from token_reduceb.py):
    1. Page-1-only tokens
    2. Rules-only SYSTEM_CONTEXT (schema JSON example removed)
    3. No reference plan for strategies D, E, F
    4. Row-grouped compact token format  (WORD[x1-x2] per line group)

  Adaptive batching:
    Batch 1 — generate plans A + B, merge into chunkedplusa base, extract.
              If header accuracy is sufficient -> STOP (saves 4 LLM calls).
    Batch 2 — generate plans C + D, add to merged plan, re-extract.
              If now sufficient -> STOP (saves 2 LLM calls).
    Batch 3 — generate plans E + F, add to merged plan, re-extract.

  "Sufficient" is defined as: all required header fields are non-null AND
  (when --ref is supplied) every field matches the reference exactly.
  Without --ref the threshold is fully-non-null required fields.

Usage:
    python statistics_agent/consecutive.py \
        --tokens  path/to/tokens.json         \
        --extract path/to/extract.py          \
        --base-plan        path/to/combined_plan.json     \
        --base-extraction  path/to/extraction_base.json  \
        [--ref  path/to/result_grainger.json]

Output: printed report + optional --out-dir for JSON/txt artefacts.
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

# Fields that must be non-null for "sufficient" coverage (no-reference mode)
REQUIRED_FIELDS = [
    "account_number", "tax", "shipping_charges", "date_to",
    "total_due", "date_from", "due_date", "net_invoice_amount",
]

# Adaptive batch groups — escalate only if previous batch is insufficient
BATCHES = [
    ["a", "b"],
    ["c", "d"],
    ["e", "f"],
]


# ---------------------------------------------------------------------------
# LLM call (timed, returns token counts)
# ---------------------------------------------------------------------------

def llm_call(prompt: str, model: str = LLM_MODEL):
    """Return (content, prompt_tokens, completion_tokens, elapsed_s)."""
    t0 = time.perf_counter()
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}",
        },
        json={
            "model":       model,
            "messages":    [{"role": "user", "content": prompt}],
            "max_tokens":  MAX_TOKENS,
            "temperature": TEMPERATURE,
        },
        timeout=180,
    )
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    d = resp.json()
    u = d.get("usage", {})
    return (
        d["choices"][0]["message"]["content"],
        u.get("prompt_tokens", 0),
        u.get("completion_tokens", 0),
        elapsed,
    )


# ---------------------------------------------------------------------------
# Token helpers  (change 1 + change 4)
# ---------------------------------------------------------------------------

def load_tokens(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def page1_only(tokens_obj: dict) -> dict:
    """Change 1: restrict to page 1."""
    return {**tokens_obj, "pages": [p for p in tokens_obj.get("pages", []) if p.get("page") == 1]}


def format_tokens_compact_grouped(tokens_obj: dict, y_tol: int = ROW_Y_TOLERANCE) -> str:
    """Changes 1+4: row-grouped, compact WORD[x1-x2] notation."""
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
        - IDs, account numbers, codes may be in remittance blocks not in KEY: value rows.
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
        PRIMARY: For values far right of their label (amounts, totals),
        anchor on the first 1-2 clean label words and use a wide x_range
        covering the right half of the page.
        - Amount/total: pick.x_range = [500, 1000]. y_tolerance = 8. No regex.
        - Date/period column headers: first_match_below_anchor, column band.
        - ID/reference: pick.x_range = [400, 1000].
        - Repeating records: block_repeat with spatial_table_repeat.
        - Choose DIFFERENT anchor words than Plans A, B, C, D, E.
    """).strip(),
}

ALL_STRATEGIES = {
    "a": STRATEGY_A, "b": STRATEGY_B, "c": STRATEGY_C,
    "d": STRATEGY_D, "e": STRATEGY_E, "f": STRATEGY_F,
}


# ---------------------------------------------------------------------------
# Prompt builder  (changes 2 + 3 applied)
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
# JSON extraction helper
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
# Extraction pipeline helpers
# ---------------------------------------------------------------------------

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
        k  = str(rec.get("po_number", ""))
        sc = (sum(1 for v in rec.values() if v not in (None, "")) +
              sum(len(v) for v in rec.values() if isinstance(v, list)))
        if k not in seen:
            seen[k] = True; order[k] = len(order); best[k] = (sc, rec)
        elif sc > best[k][0]:
            best[k] = (sc, rec)
    extraction["records"] = [best[k][1] for k in sorted(order, key=lambda x: order[x])]


def run_extract(merged_plan: dict, tokens_path: str, extract_py: str, cwd: str) -> dict:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(merged_plan, tf)
        plan_tmp = tf.name
    out_tmp = plan_tmp.replace(".json", "_out.json")
    try:
        subprocess.run(
            [sys.executable, extract_py, "--plan", plan_tmp, "--tokens", tokens_path, "--out", out_tmp],
            capture_output=True, text=True, timeout=60, cwd=cwd,
        )
        return json.loads(Path(out_tmp).read_text(encoding="utf-8")) if Path(out_tmp).exists() else {}
    finally:
        for p in (plan_tmp, out_tmp):
            try:
                os.unlink(p)
            except OSError:
                pass


def add_plans_to_merged(merged: dict, new_plans: dict[str, dict], base_ext: dict, overridden: set[str]) -> int:
    """Append layouts from new_plans for fields still null in base_ext. Returns count added."""
    added = 0
    for s_key, plan in new_plans.items():
        if not isinstance(plan, dict):
            continue
        for layout in plan.get("layouts", []):
            if not isinstance(layout, dict):
                continue
            if 1 not in (layout.get("page_scope") or {}).get("pages", []):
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
# Accuracy check
# ---------------------------------------------------------------------------

def check_accuracy(
    extraction: dict,
    required_fields: list[str],
    ref_fields: dict | None,
) -> tuple[int, int, bool]:
    """
    Returns (matched, total, sufficient).
    - Without ref: sufficient = all required fields non-null.
    - With ref: sufficient = all ref fields match exactly.
    """
    ext_f = extraction.get("fields") or {}
    if ref_fields:
        matched = sum(
            1 for k, rv in ref_fields.items()
            if str(rv).strip() == str(ext_f.get(k, "")).strip()
        )
        total     = len(ref_fields)
        sufficient = matched == total
    else:
        matched   = sum(1 for k in required_fields if ext_f.get(k))
        total     = len(required_fields)
        sufficient = matched == total
    return matched, total, sufficient


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Adaptive consecutive plan pipeline with all token-reduction changes."
    )
    ap.add_argument("--tokens",           required=True, help="Path to tokens.json")
    ap.add_argument("--extract",          required=True, help="Path to extract.py")
    ap.add_argument("--base-plan",        required=True, help="Path to chunkedplusa combined_plan.json")
    ap.add_argument("--base-extraction",  required=True, help="Path to chunkedplusa extraction_base.json")
    ap.add_argument("--ref",              default="",    help="Path to reference result JSON (optional)")
    ap.add_argument("--ref-plan",         default="",    help="Path to grainger.json reference plan")
    ap.add_argument("--out-dir",          default="",    help="Write artefacts here (optional)")
    ap.add_argument("--save-merged-plan", default="",    help="Path to save final merged plan JSON (for orchestrator)")
    ap.add_argument("--model",            default=LLM_MODEL)
    args = ap.parse_args()

    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY in environment.", file=sys.stderr)
        return 1

    extract_py = args.extract
    cwd        = str(Path(extract_py).parent)
    out_dir    = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Load inputs
    tokens_obj = load_tokens(args.tokens)
    base_plan  = json.loads(Path(args.base_plan).read_text(encoding="utf-8"))
    base_ext   = json.loads(Path(args.base_extraction).read_text(encoding="utf-8"))
    _clean_parens(base_ext)

    ref_fields: dict | None = None
    if args.ref and Path(args.ref).exists():
        ref_data   = json.loads(Path(args.ref).read_text(encoding="utf-8"))
        ref_fields = {k: ref_data["fields"][k] for k in REQUIRED_FIELDS if k in ref_data.get("fields", {})}

    ref_plan_b = ""
    if args.ref_plan and Path(args.ref_plan).exists():
        ref_plan_b = load_reference_plan(args.ref_plan)
    else:
        script_dir = Path(__file__).parent
        for candidate in [
            script_dir / "template" / "grainger.json",
            script_dir.parent / "template" / "grainger.json",
        ]:
            if candidate.exists():
                ref_plan_b = load_reference_plan(str(candidate))
                break

    # Build page-1-only compact grouped tokens text (changes 1 + 4)
    p1_obj     = page1_only(tokens_obj)
    tokens_text = format_tokens_compact_grouped(p1_obj)
    doc_stem    = Path(args.tokens).stem.replace("tokens", "doc")

    print(f"Tokens: {len(tokens_obj.get('pages', []))} pages, "
          f"page-1 only -> {len(tokens_text)} chars (~{len(tokens_text)//4} tok)")

    # Merged plan and overridden-field set accumulate across batches
    merged    = copy.deepcopy(base_plan)
    overridden: set[str] = set()
    cumulative_ptok = 0
    cumulative_ctok = 0
    cumulative_time = 0.0
    batch_reports: list[dict] = []

    for batch_num, strategy_keys in enumerate(BATCHES, 1):
        print(f"\n{'='*60}")
        print(f"Batch {batch_num} — generating plans: {', '.join(k.upper() for k in strategy_keys)}")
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
                  f"prompt {len(prompt)} chars (~{len(prompt)//4} tok) ...", end=" ", flush=True)
            try:
                raw, pt, ct, t = llm_call(prompt, model=args.model)
                batch_ptok += pt; batch_ctok += ct; batch_time += t
                new_plans[s_key] = extract_json(raw)
                print(f"{t:.1f}s  ({pt}p/{ct}c)")
            except Exception as e:
                print(f"FAILED: {e}")
                new_plans[s_key] = None

            if out_dir:
                Path(out_dir / f"{doc_stem}_{strat['label']}.json").write_text(
                    json.dumps(new_plans[s_key], indent=2, ensure_ascii=False)
                    if new_plans[s_key] else "{}", encoding="utf-8"
                )

        # Add new plans' field specs to merged plan
        n_added = add_plans_to_merged(merged, new_plans, base_ext, overridden)
        print(f"\n  Merged: {n_added} new field overrides added "
              f"({len(merged['layouts'])} total layouts)")

        # Extract
        print("  Extracting ...", end=" ", flush=True)
        t_ext0 = time.perf_counter()
        ext = run_extract(merged, args.tokens, extract_py, cwd)
        t_ext = time.perf_counter() - t_ext0
        _clean_parens(ext)
        _dedup_records(ext)
        print(f"{t_ext:.1f}s")

        if out_dir:
            Path(out_dir / f"extraction_batch{batch_num}.json").write_text(
                json.dumps(ext, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        # Score
        matched, total, sufficient = check_accuracy(ext, REQUIRED_FIELDS, ref_fields)
        nr  = len(ext.get("records") or [])
        nir = sum(len(r.get("invoice_rows") or []) for r in (ext.get("records") or []))
        nli = sum(len(r.get("line_items")  or []) for r in (ext.get("records") or []))

        cumulative_ptok += batch_ptok
        cumulative_ctok += batch_ctok
        cumulative_time += batch_time + t_ext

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
            "sufficient":     sufficient,
        }
        batch_reports.append(report)

        mode = "ref-match" if ref_fields else "non-null"
        print(f"\n  Result  : headers {matched}/{total} ({mode})  "
              f"records {nr}  rows {nir}  items {nli}")
        print(f"  Tokens  : batch p={batch_ptok} c={batch_ctok}  "
              f"cumulative p={cumulative_ptok} c={cumulative_ctok}")
        print(f"  Time    : batch LLM {batch_time:.1f}s + extract {t_ext:.1f}s  "
              f"cumulative {cumulative_time:.1f}s")

        if sufficient:
            print(f"\n  OK Sufficient accuracy reached after Batch {batch_num} — stopping.")
            break
        elif batch_num < len(BATCHES):
            print(f"\n  XX Not yet sufficient — escalating to Batch {batch_num + 1}.")
        else:
            print(f"\n  XX All batches exhausted. Best result: {matched}/{total}.")

    # Final summary
    print(f"\n{'='*60}")
    print("ADAPTIVE PIPELINE SUMMARY")
    print(f"{'='*60}")
    for br in batch_reports:
        stop_mark = " [STOPPED]" if br["sufficient"] else ""
        print(f"  Batch {br['batch']} ({'+'.join(br['strategies'])}): "
              f"headers={br['headers']}  "
              f"p_tok={br['batch_ptok']}  "
              f"time={br['batch_time_s']+br['extract_time_s']:.1f}s"
              f"{stop_mark}")

    batches_run = len(batch_reports)
    batches_saved = len(BATCHES) - batches_run
    plans_saved   = batches_saved * 2
    tok_saved_est = plans_saved * 1780   # ~1780 p_tok / plan at these settings

    print(f"\n  Batches run    : {batches_run}/{len(BATCHES)}")
    print(f"  Plans skipped  : {plans_saved}  (~{tok_saved_est:,} prompt tokens saved)")
    print(f"  Total p_tokens : {cumulative_ptok:,}")
    print(f"  Total tokens   : {cumulative_ptok + cumulative_ctok:,}")
    print(f"  Total time     : {cumulative_time:.1f}s")

    if args.save_merged_plan:
        Path(args.save_merged_plan).write_text(
            json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n  Merged plan saved to: {args.save_merged_plan}")

    if out_dir:
        summary = {
            "batches":          batch_reports,
            "batches_run":      batches_run,
            "plans_skipped":    plans_saved,
            "total_ptok":       cumulative_ptok,
            "total_ctok":       cumulative_ctok,
            "total_time_s":     round(cumulative_time, 1),
        }
        (out_dir / "consecutive_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n  Artefacts written to: {out_dir}")

    return 0




if __name__ == "__main__":
    sys.exit(main())
