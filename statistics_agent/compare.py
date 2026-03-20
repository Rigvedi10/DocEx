#!/usr/bin/env python3
"""
statistics_agent/compare.py

Benchmarks all 6 extraction plans (A-F) end-to-end:
  - Times the LLM call for each plan
  - Records prompt / completion token counts from the API response
  - Runs extract.py for each plan individually and reports per-plan header coverage
  - Runs the full merged pipeline (chunkedplusa + D/E/F overrides) and reports final coverage

Usage:
    python statistics_agent/compare.py \
        --tokens  <path/to/tokens.json> \
        --extract <path/to/extract.py> \
        --ref     <path/to/result_grainger.json> \
        --out-dir <path/to/final_output>

Output:
    <out-dir>/comparison_report.txt   (human-readable table)
    <out-dir>/comparison_report.json  (machine-readable data)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("ERROR: pip install requests", file=sys.stderr)
    raise

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Config (mirrors stat_agent_six.py)
# ---------------------------------------------------------------------------

GROQ_API_KEY  = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY", "")
GROQ_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL     = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS    = 8192
TEMPERATURE   = 0.2
MAX_TOKEN_ROWS = 300

# Reference header fields we care about
REF_FIELDS = [
    "account_number", "tax", "shipping_charges", "date_to",
    "total_due", "date_from", "due_date", "net_invoice_amount",
]

# ---------------------------------------------------------------------------
# Helpers imported / duplicated from stat_agent_six
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).parent))
from stat_agent_six import (
    STRATEGY_A, STRATEGY_B, STRATEGY_C,
    STRATEGY_D, STRATEGY_E, STRATEGY_F,
    load_tokens, format_tokens_for_prompt, load_reference_plan,
    build_prompt, extract_json, _count_fields,
)

ALL_STRATEGIES = {
    "a": STRATEGY_A,
    "b": STRATEGY_B,
    "c": STRATEGY_C,
    "d": STRATEGY_D,
    "e": STRATEGY_E,
    "f": STRATEGY_F,
}


# ---------------------------------------------------------------------------
# LLM call — returns (content, prompt_tokens, completion_tokens, elapsed_s)
# ---------------------------------------------------------------------------

def llm_call_timed(prompt: str, model: str = LLM_MODEL):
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
    t0 = time.perf_counter()
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers=headers,
        json=body,
        timeout=180,
    )
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    content       = data["choices"][0]["message"]["content"]
    usage         = data.get("usage", {})
    prompt_tok    = usage.get("prompt_tokens", 0)
    completion_tok = usage.get("completion_tokens", 0)
    return content, prompt_tok, completion_tok, elapsed


# ---------------------------------------------------------------------------
# Extract headers using a plan file
# ---------------------------------------------------------------------------

def extract_with_plan(plan_dict: dict, tokens_path: str, extract_py: str) -> dict:
    """Run extract.py with plan_dict (written to a temp file) and return extraction."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False,
                                     encoding="utf-8") as tf:
        json.dump(plan_dict, tf, indent=2, ensure_ascii=False)
        plan_tmp = tf.name
    out_tmp = plan_tmp.replace(".json", "_out.json")
    try:
        result = subprocess.run(
            [sys.executable, extract_py,
             "--plan",   plan_tmp,
             "--tokens", tokens_path,
             "--out",    out_tmp],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0 or not Path(out_tmp).exists():
            return {}
        return json.loads(Path(out_tmp).read_text(encoding="utf-8"))
    except Exception:
        return {}
    finally:
        for p in (plan_tmp, out_tmp):
            try:
                os.unlink(p)
            except OSError:
                pass


def score_headers(extraction: dict, ref_fields: dict) -> tuple[int, int, dict]:
    """Return (matched, total, {field: extracted_value})."""
    ext = extraction.get("fields") or {}
    # strip outer parens
    cleaned = {}
    for k, v in ext.items():
        if v is None:
            cleaned[k] = v
        else:
            s = str(v).strip()
            cleaned[k] = s[1:-1].strip() if (s.startswith("(") and s.endswith(")") and len(s) > 2) else s
    matched = 0
    values  = {}
    for k, rv in ref_fields.items():
        ev = cleaned.get(k)
        ok = (str(rv).strip() == str(ev).strip()) if (rv is not None and ev is not None) else (rv == ev)
        if ok:
            matched += 1
        values[k] = ev
    return matched, len(ref_fields), values


# ---------------------------------------------------------------------------
# Paren cleanup (mirrors streamlit_app_four)
# ---------------------------------------------------------------------------

def _clean_paren_fields(extraction: dict) -> None:
    for fname, v in list((extraction.get("fields") or {}).items()):
        if v is None:
            continue
        s = str(v).strip()
        if s.startswith("(") and s.endswith(")") and len(s) > 2:
            extraction["fields"][fname] = s[1:-1].strip()


# ---------------------------------------------------------------------------
# Merge helper (mirrors streamlit_app_four)
# ---------------------------------------------------------------------------

def merge_stat_into_base(base_plan: dict, stat_plans: list[dict],
                          base_extraction: dict) -> tuple[dict, int]:
    base_fields = (base_extraction.get("fields") or {})
    merged  = copy.deepcopy(base_plan)
    overridden: set[str] = set()
    added = 0
    for plan in stat_plans:
        for layout in plan.get("layouts", []):
            if 1 not in layout.get("page_scope", {}).get("pages", []):
                continue
            fields_to_add = {}
            for fname, fspec in layout.get("fields", {}).items():
                if fname in overridden:
                    continue
                bv = base_fields.get(fname)
                if bv is None or bv == "":
                    fields_to_add[fname] = fspec
            if fields_to_add:
                merged["layouts"].append({
                    "name": f"statfix_{plan.get('profile_id', 'stat')}",
                    "page_scope": {"pages": [1]},
                    "fields": fields_to_add,
                })
                overridden.update(fields_to_add.keys())
                added += len(fields_to_add)
    return merged, added


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def fmt_time(s: float) -> str:
    return f"{s:.1f}s"

def fmt_num(n: int | None) -> str:
    return str(n) if n is not None else "—"

def _bar(matched: int, total: int) -> str:
    filled = int(round(matched / total * 10)) if total else 0
    return "[" + "#" * filled + "." * (10 - filled) + f"] {matched}/{total}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark all 6 extraction plans A-F")
    ap.add_argument("--tokens",  required=True, help="Path to tokens.json")
    ap.add_argument("--extract", required=True, help="Path to extract.py")
    ap.add_argument("--ref",     required=True, help="Path to reference result JSON")
    ap.add_argument("--base-plan", help="Path to chunkedplusa combined_plan.json (for merged pipeline step)")
    ap.add_argument("--base-extraction", help="Path to chunkedplusa extraction.json (for merged pipeline step)")
    ap.add_argument("--out-dir", default=".", help="Directory to write report files")
    ap.add_argument("--model",   default=LLM_MODEL)
    ap.add_argument("--strategies", default="a,b,c,d,e,f",
                    help="Comma-separated strategies to benchmark (default: a,b,c,d,e,f)")
    args = ap.parse_args()

    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY in environment.", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load inputs
    ref_data   = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    ref_fields = {k: ref_data["fields"][k] for k in REF_FIELDS if k in ref_data.get("fields", {})}

    tokens_path = args.tokens
    tokens_obj  = load_tokens(tokens_path)
    tokens_text = format_tokens_for_prompt(tokens_obj)
    doc_stem    = Path(tokens_path).stem.replace("tokens", "doc")

    script_dir = Path(__file__).parent
    ref_a_path = script_dir / "template" / "gp.json"
    ref_b_path = script_dir.parent / "template" / "grainger.json"
    # fall back to root template/
    if not ref_b_path.exists():
        ref_b_path = script_dir / "template" / "grainger.json"
    ref_plan_a = load_reference_plan(str(ref_a_path)) if ref_a_path.exists() else ""
    ref_plan_b = load_reference_plan(str(ref_b_path)) if ref_b_path.exists() else ""

    selected = [s.strip().lower() for s in args.strategies.split(",") if s.strip()]

    # ── Per-plan benchmarks ──────────────────────────────────────────────────
    plan_results: list[dict] = []
    generated_plans: dict[str, dict] = {}  # strategy_key -> plan_dict

    print(f"\nBenchmarking {len(selected)} strategies: {', '.join(s.upper() for s in selected)}\n")

    for s_key in selected:
        strategy = ALL_STRATEGIES[s_key]
        label    = strategy["label"]
        name     = strategy["name"]
        print(f"  Plan {s_key.upper()} ({name}) ...", end=" ", flush=True)

        prompt = build_prompt(
            tokens_text=tokens_text,
            ref_plan_a=ref_plan_a,
            ref_plan_b=ref_plan_b,
            strategy_name=name,
            strategy_instructions=strategy["instructions"],
            doc_stem=doc_stem,
            plan_label=label,
        )
        prompt_chars = len(prompt)

        # LLM call with timing
        try:
            raw, prompt_tok, completion_tok, elapsed = llm_call_timed(prompt, model=args.model)
        except Exception as e:
            print(f"FAILED ({e})")
            plan_results.append({
                "strategy": s_key.upper(), "name": name,
                "prompt_chars": prompt_chars,
                "prompt_tokens": None, "completion_tokens": None,
                "llm_elapsed_s": None,
                "plan_fields": None, "matched": 0, "total": len(ref_fields),
                "field_values": {}, "error": str(e),
            })
            continue

        print(f"{fmt_time(elapsed)}  ({prompt_tok}p / {completion_tok}c tokens)", end=" ", flush=True)

        # Parse plan
        try:
            plan = extract_json(raw)
        except Exception as e:
            print(f"  parse error: {e}")
            plan_results.append({
                "strategy": s_key.upper(), "name": name,
                "prompt_chars": prompt_chars,
                "prompt_tokens": prompt_tok, "completion_tokens": completion_tok,
                "llm_elapsed_s": round(elapsed, 2),
                "plan_fields": None, "matched": 0, "total": len(ref_fields),
                "field_values": {}, "error": f"JSON parse: {e}",
            })
            continue

        # Save generated plan
        plan_path = out_dir / f"compare_{s_key}_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        generated_plans[s_key] = plan
        n_plan_fields = _count_fields(plan)

        # Extract and score headers
        t_ext0 = time.perf_counter()
        extraction = extract_with_plan(plan, tokens_path, args.extract)
        t_ext = time.perf_counter() - t_ext0
        matched, total, field_vals = score_headers(extraction, ref_fields)

        print(f"  extract {fmt_time(t_ext)}  headers {matched}/{total}")

        plan_results.append({
            "strategy":          s_key.upper(),
            "name":              name,
            "prompt_chars":      prompt_chars,
            "prompt_tokens":     prompt_tok,
            "completion_tokens": completion_tok,
            "llm_elapsed_s":     round(elapsed, 2),
            "extract_elapsed_s": round(t_ext, 2),
            "plan_fields":       n_plan_fields,
            "matched":           matched,
            "total":             total,
            "field_values":      field_vals,
            "error":             None,
        })

    # ── Merged pipeline (chunkedplusa base + D/E/F stat overrides) ───────────
    merged_result: dict | None = None
    if args.base_plan and args.base_extraction:
        base_plan = json.loads(Path(args.base_plan).read_text(encoding="utf-8"))
        base_ext  = json.loads(Path(args.base_extraction).read_text(encoding="utf-8"))
        _clean_paren_fields(base_ext)

        stat_plans = [generated_plans[k] for k in ("d", "e", "f") if k in generated_plans]
        merged_plan, n_added = merge_stat_into_base(base_plan, stat_plans, base_ext)

        print(f"\n  Merged pipeline: {n_added} stat overrides added, re-extracting ...", end=" ", flush=True)
        t_m0 = time.perf_counter()
        merged_ext = extract_with_plan(merged_plan, tokens_path, args.extract)
        t_m = time.perf_counter() - t_m0
        _clean_paren_fields(merged_ext)
        matched_m, total_m, vals_m = score_headers(merged_ext, ref_fields)
        n_records   = len(merged_ext.get("records") or [])
        n_inv_rows  = sum(len(r.get("invoice_rows") or []) for r in (merged_ext.get("records") or []))
        n_line_items = sum(len(r.get("line_items") or []) for r in (merged_ext.get("records") or []))
        ref_records = len(ref_data.get("records") or [])
        ref_inv_rows = sum(len(r.get("invoice_rows") or []) for r in (ref_data.get("records") or []))
        ref_line_items = sum(len(r.get("line_items") or []) for r in (ref_data.get("records") or []))
        print(f"{fmt_time(t_m)}  headers {matched_m}/{total_m}")
        merged_result = {
            "n_overrides":       n_added,
            "extract_elapsed_s": round(t_m, 2),
            "matched":           matched_m,
            "total":             total_m,
            "field_values":      vals_m,
            "records":           n_records,
            "ref_records":       ref_records,
            "invoice_rows":      n_inv_rows,
            "ref_invoice_rows":  ref_inv_rows,
            "line_items":        n_line_items,
            "ref_line_items":    ref_line_items,
        }

    # ── Build report ─────────────────────────────────────────────────────────
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("  EXTRACTION PLAN BENCHMARK REPORT")
    lines.append(f"  Model : {args.model}")
    lines.append(f"  Tokens: {tokens_path}")
    lines.append("=" * 72)

    # Per-plan summary table
    lines.append("")
    lines.append("PER-PLAN SUMMARY")
    lines.append("-" * 72)
    header_row = (
        f"{'Plan':<6} {'Strategy':<28} {'LLM(s)':>7} {'p_tok':>6} {'c_tok':>6}"
        f" {'ext(s)':>6} {'headers':>9}"
    )
    lines.append(header_row)
    lines.append("-" * 72)

    for r in plan_results:
        if r.get("error") and r["llm_elapsed_s"] is None:
            lines.append(f"  {r['strategy']:<5} {r['name']:<28}  ERROR: {r['error']}")
            continue
        lines.append(
            f"  {r['strategy']:<5} {r['name']:<28}"
            f" {fmt_num(r['llm_elapsed_s']):>7}"
            f" {fmt_num(r['prompt_tokens']):>6}"
            f" {fmt_num(r['completion_tokens']):>6}"
            f" {fmt_num(r.get('extract_elapsed_s')):>6}"
            f"  {_bar(r['matched'], r['total'])}"
        )

    lines.append("-" * 72)

    # Totals
    total_llm  = sum(r["llm_elapsed_s"] for r in plan_results if r.get("llm_elapsed_s"))
    total_ptok = sum(r["prompt_tokens"] for r in plan_results if r.get("prompt_tokens"))
    total_ctok = sum(r["completion_tokens"] for r in plan_results if r.get("completion_tokens"))
    lines.append(
        f"  {'TOTAL':<34}"
        f" {fmt_time(total_llm):>7}"
        f" {fmt_num(total_ptok):>6}"
        f" {fmt_num(total_ctok):>6}"
    )
    lines.append("")

    # Per-plan field detail
    lines.append("PER-PLAN FIELD DETAIL")
    lines.append("-" * 72)
    field_col_w = max(len(k) for k in ref_fields) + 2

    # header
    cols = ["Field".ljust(field_col_w)] + [r["strategy"].center(6) for r in plan_results]
    lines.append("  " + "  ".join(cols))
    lines.append("  " + "-" * (field_col_w + 9 * len(plan_results)))

    ref_vals = ref_fields
    for fk in ref_fields:
        row = [fk.ljust(field_col_w)]
        for r in plan_results:
            ev = r["field_values"].get(fk)
            rv = str(ref_vals[fk]).strip() if ref_vals.get(fk) is not None else ""
            if ev is None:
                row.append("  —   ")
            elif str(ev).strip() == rv:
                row.append("  OK  ")
            else:
                row.append("  XX  ")
        lines.append("  " + "  ".join(row))
    lines.append("")

    # Merged pipeline result
    if merged_result:
        lines.append("MERGED PIPELINE (chunkedplusa + D/E/F overrides)")
        lines.append("-" * 72)
        lines.append(f"  Stat overrides added : {merged_result['n_overrides']}")
        lines.append(f"  Extract elapsed      : {fmt_time(merged_result['extract_elapsed_s'])}")
        lines.append(f"  Header fields        : {_bar(merged_result['matched'], merged_result['total'])}")
        lines.append(f"  Records              : {merged_result['records']} / {merged_result['ref_records']}")
        lines.append(f"  Invoice rows         : {merged_result['invoice_rows']} / {merged_result['ref_invoice_rows']}")
        lines.append(f"  Line items           : {merged_result['line_items']} / {merged_result['ref_line_items']}")
        lines.append("")
        lines.append("  Field-by-field (merged):")
        for fk, rv in ref_fields.items():
            ev = merged_result["field_values"].get(fk)
            ok = (str(rv).strip() == str(ev).strip()) if (rv and ev) else (rv == ev)
            mark = "OK" if ok else "XX"
            lines.append(f"    [{mark}] {fk:<22}  extracted={repr(ev):25}  ref={repr(rv)}")
        lines.append("")

    # Timing breakdown
    lines.append("TIMING BREAKDOWN")
    lines.append("-" * 72)
    for r in plan_results:
        if r.get("llm_elapsed_s") is None:
            continue
        ext_s = r.get("extract_elapsed_s", 0) or 0
        total_s = r["llm_elapsed_s"] + ext_s
        lines.append(
            f"  Plan {r['strategy']}: LLM={fmt_time(r['llm_elapsed_s'])} "
            f"+ extract={fmt_time(ext_s)} = {fmt_time(total_s)}"
        )
    if merged_result:
        lines.append(
            f"  Merged extract: {fmt_time(merged_result['extract_elapsed_s'])}"
        )
    lines.append(f"\n  Total LLM time  : {fmt_time(total_llm)}")
    lines.append(f"  Total p_tokens  : {total_ptok:,}")
    lines.append(f"  Total c_tokens  : {total_ctok:,}")
    lines.append(f"  Total tokens    : {total_ptok + total_ctok:,}")
    lines.append("")
    lines.append("=" * 72)

    report_text = "\n".join(lines)
    print("\n" + report_text)

    # Write text report
    txt_path = out_dir / "comparison_report.txt"
    txt_path.write_text(report_text, encoding="utf-8")
    print(f"\nReport written to: {txt_path}")

    # Write JSON data
    json_path = out_dir / "comparison_report.json"
    json_path.write_text(
        json.dumps({
            "model":       args.model,
            "tokens_path": tokens_path,
            "strategies":  plan_results,
            "merged":      merged_result,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Data written to  : {json_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
