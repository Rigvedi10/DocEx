#!/usr/bin/env python3
"""
statistics_agent/final_output/run_pipeline.py

Full pipeline:
  1. Run stat_agent.py on grainger.pdf -> tokens + 3 plan JSONs
  2. Run orchestrator.py on each plan with those tokens (3 independent runs)
  3. Merge all 3 extraction results into one combined output
  4. Save per-plan results + merged output under statistics_agent/final_output/results/

Usage:
    cd c:/Users/anees/Desktop/Final_pdf_planer
    python statistics_agent/final_output/run_pipeline.py

    # Skip re-generating plans if already done:
    python statistics_agent/final_output/run_pipeline.py --skip-stat-agent

    # Custom PDF:
    python statistics_agent/final_output/run_pipeline.py --pdf path/to/other.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ── paths ────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent.parent   # project root
STAT_AGENT    = ROOT / "stat_agent.py"
ORCHESTRATOR  = ROOT / "orchestrator.py"
PLANS_DIR     = ROOT / "template"
RESULTS_DIR   = Path(__file__).resolve().parent / "results"

DEFAULT_PDF      = ROOT / "grainger.pdf"
REFERENCE_RESULT = ROOT / "result_grainger.json"

# Orchestrator settings (all can be overridden by .env)
MAX_ROUNDS    = int(os.getenv("MAX_ROUNDS", "3"))
MIN_COVERAGE  = float(os.getenv("MIN_COVERAGE", "0.95"))
LLM_PROVIDER  = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL     = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
OPENAI_KEY    = os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY", "")
OPENAI_URL    = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

PLAN_LABELS   = ("plan_a", "plan_b", "plan_c")


# ============================================================================
# Helpers
# ============================================================================

def banner(msg: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n  {msg}\n{line}")


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def derive_doc_stem(pdf_path: Path) -> str:
    """Mirror stat_agent.py's doc_stem derivation from a PDF path."""
    return pdf_path.stem.replace(" ", "_").replace(".", "_")


def derive_tokens_path(pdf_path: Path, out_dir: Path) -> Path:
    """Mirror stat_agent.py's tokens path derivation."""
    doc_stem = derive_doc_stem(pdf_path)
    return out_dir / f"{doc_stem}_tokens" / "tokens.json"


# ============================================================================
# Step 1 — stat_agent: generate tokens + 3 plans
# ============================================================================

def run_stat_agent(pdf_path: Path, tokens_path: Path) -> tuple[Path, list[Path]]:
    """
    Run stat_agent.py on the PDF (or reuse cached tokens).
    Returns (tokens_path, [plan_a_path, plan_b_path, plan_c_path]).
    """
    if tokens_path.exists():
        # Mirror stat_agent.py: when using tokens, stem is the tokens parent dir name
        stem = tokens_path.stem
        doc_stem = stem if stem != "tokens" else tokens_path.parent.name
        cmd = [sys.executable, str(STAT_AGENT),
               "--tokens", str(tokens_path),
               "--out_dir", str(PLANS_DIR)]
        print(f"[1/3] stat_agent: using cached tokens ({tokens_path.name})")
    else:
        doc_stem = derive_doc_stem(pdf_path)
        cmd = [sys.executable, str(STAT_AGENT),
               "--pdf", str(pdf_path),
               "--out_dir", str(PLANS_DIR)]
        print(f"[1/3] stat_agent: converting PDF + generating plans ({pdf_path.name})")

    print(f"      doc_stem = {doc_stem!r}")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode not in (0, 1):
        print(f"WARNING: stat_agent exited with code {result.returncode}")

    plans = []
    for label in PLAN_LABELS:
        p = PLANS_DIR / f"{doc_stem}_{label}.json"
        if p.exists():
            plans.append(p)
            print(f"      Plan found: {p.name}")
        else:
            print(f"WARNING: plan not found: {p.name}")

    if not tokens_path.exists():
        print(f"WARNING: tokens still not found at {tokens_path}")

    return tokens_path, plans


# ============================================================================
# Step 2 — orchestrator: run each plan
# ============================================================================

def run_orchestrator(plan_path: Path, tokens_path: Path, label: str) -> tuple[Path, Path]:
    """
    Run orchestrator.py for one plan. Returns (extraction_path, coverage_path).
    """
    plan_results_dir = RESULTS_DIR / label
    plan_results_dir.mkdir(parents=True, exist_ok=True)

    extraction_path = plan_results_dir / "extraction.json"
    coverage_path   = plan_results_dir / "coverage.json"
    stages_dir      = plan_results_dir / "stages"

    cmd = [
        sys.executable, str(ORCHESTRATOR),
        "--plan",            str(plan_path),
        "--tokens",          str(tokens_path),
        "--out",             str(extraction_path),
        "--report-out",      str(coverage_path),
        "--stages-dir",      str(stages_dir),
        "--max-rounds",      str(MAX_ROUNDS),
        "--min-coverage",    str(MIN_COVERAGE),
        "--llm-provider",    LLM_PROVIDER,
        "--llm-model",       LLM_MODEL,
        "--openai-api-key",  OPENAI_KEY,
        "--openai-base-url", OPENAI_URL,
    ]

    print(f"\n  Running orchestrator for {label} ...")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode not in (0, 1):
        print(f"  WARNING: orchestrator exited with code {result.returncode}")

    return extraction_path, coverage_path


# ============================================================================
# Step 3 — merge all 3 extraction results
# ============================================================================

def _is_empty(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    if isinstance(v, (list, dict)) and len(v) == 0:
        return True
    return False


def merge_extractions(extractions: list[tuple[str, dict]]) -> dict:
    """
    Merge 3 extraction dicts into one best-of-all result.

    Strategy:
    - Header fields: first non-empty value across plans wins.
    - Records list:  take from the plan with the most records; then for each
      record index, fill missing scalar fields from the same index in other plans.
    - Any top-level key not in 'fields'/'records': first non-empty wins.
    """
    merged: dict = {"fields": {}, "records": [], "_sources": {}}

    # ── header fields ────────────────────────────────────────────────────────
    all_field_keys: set[str] = set()
    for _, ext in extractions:
        all_field_keys.update(ext.get("fields", {}).keys())

    for key in sorted(all_field_keys):
        for label, ext in extractions:
            val = ext.get("fields", {}).get(key)
            if not _is_empty(val):
                merged["fields"][key] = val
                merged["_sources"][key] = label
                break

    # ── records ──────────────────────────────────────────────────────────────
    # Pick the plan with the most records as the base
    base_label, base_records = max(
        extractions,
        key=lambda le: len(le[1].get("records", []) or []),
    )
    base_records = base_records.get("records", []) or []
    merged["_sources"]["records_base"] = base_label

    # Build merged records: fill missing fields from other plans (same index)
    merged_records = []
    for i, base_rec in enumerate(base_records):
        rec = dict(base_rec)
        for label, ext in extractions:
            if label == base_label:
                continue
            other_records = ext.get("records", []) or []
            if i >= len(other_records):
                continue
            other_rec = other_records[i]
            for k, v in other_rec.items():
                if k not in rec or _is_empty(rec.get(k)):
                    rec[k] = v

            # Also merge nested list-of-dict (e.g. line_items, columns)
            for k, v in other_rec.items():
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    base_list = rec.get(k, []) or []
                    if _is_empty(base_list):
                        rec[k] = v
                    elif len(v) > len(base_list):
                        # Other plan has more rows — use it as base, fill blanks
                        merged_list = list(v)
                        for j, row in enumerate(merged_list):
                            if j < len(base_list):
                                for col, val in base_list[j].items():
                                    if col not in row or _is_empty(row.get(col)):
                                        row[col] = val
                        rec[k] = merged_list
        merged_records.append(rec)

    merged["records"] = merged_records

    # ── other top-level keys (e.g. profile_id) ───────────────────────────────
    all_keys: set[str] = set()
    for _, ext in extractions:
        all_keys.update(ext.keys())
    for key in all_keys - {"fields", "records", "_sources"}:
        for label, ext in extractions:
            val = ext.get(key)
            if not _is_empty(val):
                merged[key] = val
                break

    return merged


# ============================================================================
# Step 4 — summary report
# ============================================================================

def build_summary(
    extractions: list[tuple[str, dict]],
    coverages: list[tuple[str, dict]],
    merged: dict,
) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("  PIPELINE SUMMARY")
    lines.append("=" * 72)

    for label, ext in extractions:
        fields   = ext.get("fields", {}) or {}
        records  = ext.get("records", []) or []
        non_null = sum(1 for v in fields.values() if not _is_empty(v))
        lines.append(f"\n  {label}:")
        lines.append(f"    Header fields extracted : {non_null}/{len(fields)}")
        lines.append(f"    Records                 : {len(records)}")

        # Coverage summary
        cov = next((c for lbl, c in coverages if lbl == label), {})
        if cov:
            rds = cov.get("rounds", [])
            if rds:
                last = rds[-1]
                sat   = last.get("satisfied_count", last.get("satisfied", "?"))
                total = last.get("total_fields",    last.get("total",     "?"))
                lines.append(f"    Coverage (final round)  : {sat}/{total}")

    # Merged summary
    m_fields  = merged.get("fields", {}) or {}
    m_records = merged.get("records", []) or []
    m_non_null = sum(1 for v in m_fields.values() if not _is_empty(v))
    lines.append(f"\n  MERGED result:")
    lines.append(f"    Header fields           : {m_non_null}/{len(m_fields)}")
    lines.append(f"    Records                 : {len(m_records)}")

    # Field sources
    sources = merged.get("_sources", {})
    if sources:
        lines.append(f"\n  Field sources (which plan contributed each header field):")
        for k, v in sorted(sources.items()):
            if k != "records_base":
                lines.append(f"    {k:<35} <- {v}")
        lines.append(f"    records base plan               <- {sources.get('records_base', '?')}")

    lines.append("\n" + "=" * 72)
    return "\n".join(lines)


# ============================================================================
# Step 5 — compare against reference results_grainger.json
# ============================================================================

def _normalise(v: Any) -> str:
    """Lowercase, strip whitespace for loose string comparison."""
    return str(v).strip().lower() if v is not None else ""


def _collect_all_fields(obj: dict) -> dict[str, Any]:
    """
    Flatten an extraction result into {field_name: value} covering:
    - obj["fields"]
    - scalar keys in each record
    - all columns of nested list-of-dict sub-tables (first row only, for header matching)
    """
    out: dict[str, Any] = {}
    out.update(obj.get("fields", {}) or {})
    for rec in (obj.get("records", []) or []):
        for k, v in rec.items():
            if k.startswith("_"):
                continue
            if not isinstance(v, (list, dict)):
                if k not in out or _is_empty(out.get(k)):
                    out[k] = v
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                # take column names from first row
                for col_k, col_v in v[0].items():
                    if col_k.startswith("_"):
                        continue
                    if col_k not in out or _is_empty(out.get(col_k)):
                        out[col_k] = col_v
    return out


def _collect_ref_fields(ref: dict) -> dict[str, Any]:
    """Same flattening for the reference JSON (same structure)."""
    return _collect_all_fields(ref)


def compare_to_reference(
    ref: dict,
    extractions: list[tuple[str, dict]],
    merged: dict,
) -> str:
    """
    Compare each per-plan extraction + the merged result against ref.
    Returns a human-readable report string.
    """
    sep = "=" * 72
    lines = [sep, "  COMPARISON vs results_grainger.json", sep]

    ref_fields = _collect_ref_fields(ref)
    all_labels = [lbl for lbl, _ in extractions] + ["MERGED"]
    all_extractions = extractions + [("MERGED", merged)]

    # ── 1. Header field match table ──────────────────────────────────────────
    lines.append("\n1. HEADER FIELD VALUES (reference vs extracted)")
    lines.append("-" * 72)
    col_w = 14
    header_row = f"  {'Field':<28} {'Reference':>{col_w}}" + "".join(
        f"  {lbl:>{col_w}}" for lbl in all_labels
    )
    lines.append(header_row)
    lines.append("  " + "-" * (len(header_row) - 2))

    ref_header_fields = ref.get("fields", {}) or {}
    has_any_ref_value = any(v is not None for v in ref_header_fields.values())

    match_counts: dict[str, int] = {lbl: 0 for lbl in all_labels}
    extracted_counts: dict[str, int] = {lbl: 0 for lbl in all_labels}
    total_ref_header = len(ref_header_fields)

    for fname in sorted(ref_header_fields.keys()):
        ref_val = ref_header_fields.get(fname)
        ref_display = _normalise(ref_val)[:col_w] if ref_val is not None else "(empty)"
        row = f"  {fname:<28} {ref_display:>{col_w}}"
        for lbl, ext in all_extractions:
            ext_fields = _collect_all_fields(ext)
            ext_val = ext_fields.get(fname)
            if _is_empty(ext_val):
                cell = "MISSING"
            else:
                extracted_counts[lbl] += 1
                ext_display = _normalise(ext_val)[:col_w]
                if ref_val is None:
                    cell = ext_display   # no ref value to compare against
                elif _normalise(ref_val) == _normalise(ext_val):
                    cell = "MATCH"
                    match_counts[lbl] += 1
                else:
                    cell = ext_display   # show what was extracted
            row += f"  {cell:>{col_w}}"
        lines.append(row)

    lines.append("  " + "-" * (len(header_row) - 2))

    # Totals row
    totals_row = f"  {'Extracted / ref':28} {total_ref_header:>{col_w}}"
    for lbl in all_labels:
        totals_row += f"  {extracted_counts[lbl]:>{col_w-3}}/{total_ref_header:<3}"
    lines.append(totals_row)

    if has_any_ref_value:
        match_row = f"  {'Exact matches':28} {'':{col_w}}"
        for lbl in all_labels:
            match_row += f"  {match_counts[lbl]:>{col_w-3}}/{total_ref_header:<3}"
        lines.append(match_row)
    else:
        lines.append("\n  NOTE: results_grainger.json has no reference values yet.")
        lines.append("  Fill in the expected values to enable exact-match scoring.")

    # ── 2. Column field presence (subrecord fields) ───────────────────────────
    ref_all = _collect_ref_fields(ref)
    ref_subfields = {k: v for k, v in ref_all.items() if k not in ref_header_fields}

    if ref_subfields:
        lines.append("\n\n2. RECORD / SUBRECORD FIELD PRESENCE")
        lines.append("-" * 72)
        header_row2 = f"  {'Field':<28} {'In ref?':>10}" + "".join(
            f"  {'In ' + lbl:>14}" for lbl in all_labels
        )
        lines.append(header_row2)
        lines.append("  " + "-" * (len(header_row2) - 2))
        for fname in sorted(ref_subfields.keys()):
            row = f"  {fname:<28} {'YES':>10}"
            for lbl, ext in all_extractions:
                ext_all = _collect_all_fields(ext)
                present = "YES" if not _is_empty(ext_all.get(fname)) else "NO"
                row += f"  {present:>14}"
            lines.append(row)

    # ── 3. Record count comparison ────────────────────────────────────────────
    lines.append("\n\n3. RECORD COUNT")
    lines.append("-" * 72)
    ref_rec_count = len(ref.get("records", []) or [])
    row = f"  {'Records':<28} {ref_rec_count:>10}"
    for lbl, ext in all_extractions:
        cnt = len(ext.get("records", []) or [])
        match_str = f"{cnt}" + (" (match)" if cnt == ref_rec_count else "")
        row += f"  {match_str:>14}"
    lines.append(row)

    # Sub-table row counts (line_items etc.)
    ref_subtable_counts: dict[str, int] = {}
    for rec in (ref.get("records", []) or []):
        for k, v in rec.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                ref_subtable_counts[k] = ref_subtable_counts.get(k, 0) + len(v)

    for tname, ref_cnt in sorted(ref_subtable_counts.items()):
        row = f"  {tname + ' rows':<28} {ref_cnt:>10}"
        for lbl, ext in all_extractions:
            ext_cnt = sum(
                len(rec.get(tname, []) or [])
                for rec in (ext.get("records", []) or [])
            )
            match_str = f"{ext_cnt}" + (" (match)" if ext_cnt == ref_cnt else "")
            row += f"  {match_str:>14}"
        lines.append(row)

    # ── 4. Extra fields not in reference ─────────────────────────────────────
    lines.append("\n\n4. EXTRA FIELDS (extracted but not in reference)")
    lines.append("-" * 72)
    any_extra = False
    ref_all_keys = set(_collect_ref_fields(ref).keys()) | {"_note", "_sources"}
    for lbl, ext in all_extractions:
        ext_all_keys = set(_collect_all_fields(ext).keys())
        extra = sorted(ext_all_keys - ref_all_keys)
        if extra:
            lines.append(f"  {lbl}: {extra}")
            any_extra = True
    if not any_extra:
        lines.append("  None — all extracted fields are present in the reference.")

    lines.append("\n" + sep)
    return "\n".join(lines)


# ============================================================================
# Entry point
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(
        description="stat_agent -> orchestrator pipeline for grainger.pdf"
    )
    ap.add_argument("--pdf", default=str(DEFAULT_PDF), help="Input PDF path")
    ap.add_argument(
        "--skip-stat-agent", action="store_true",
        help="Skip plan generation if plans already exist"
    )
    ap.add_argument(
        "--ref", default=str(REFERENCE_RESULT),
        help="Reference result JSON to compare against (default: results_grainger.json)"
    )
    args = ap.parse_args()

    pdf_path    = Path(args.pdf)
    tokens_path = derive_tokens_path(pdf_path, PLANS_DIR)
    doc_stem    = derive_doc_stem(pdf_path)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    banner(f"Pipeline: {pdf_path.name} -> stat_agent -> orchestrator x3")

    # ── Step 1: stat_agent ───────────────────────────────────────────────────
    if args.skip_stat_agent:
        print("[1/3] Skipping stat_agent (--skip-stat-agent)")
        plan_paths = []
        for label in PLAN_LABELS:
            p = PLANS_DIR / f"{doc_stem}_{label}.json"
            if p.exists():
                plan_paths.append(p)
                print(f"      Plan found: {p.name}")
            else:
                print(f"      WARNING: plan not found: {p.name}")
        if not tokens_path.exists():
            print(f"ERROR: tokens not found at {tokens_path}", file=sys.stderr)
            return 1
    else:
        tokens_path, plan_paths = run_stat_agent(pdf_path, tokens_path)

    if not plan_paths:
        print("ERROR: No plans available. Aborting.", file=sys.stderr)
        return 1
    if not tokens_path.exists():
        print(f"ERROR: tokens not found at {tokens_path}", file=sys.stderr)
        return 1

    # ── Step 2: orchestrator x 3 ────────────────────────────────────────────
    banner("Running orchestrator on each plan")
    extraction_results: list[tuple[str, dict]] = []
    coverage_results:   list[tuple[str, dict]] = []

    for plan_path in plan_paths:
        # plan stem may be e.g. "grainger_tokens_plan_a" — extract just "plan_a"
        label = "_".join(plan_path.stem.rsplit("_", 2)[-2:])  # "plan_a"
        extraction_path, coverage_path = run_orchestrator(plan_path, tokens_path, label)

        if extraction_path.exists():
            ext = load_json(extraction_path)
            extraction_results.append((label, ext))
            print(f"  {label}: extraction saved -> {extraction_path.relative_to(ROOT)}")
        else:
            print(f"  {label}: WARNING — extraction file not found: {extraction_path}")

        if coverage_path.exists():
            cov = load_json(coverage_path)
            coverage_results.append((label, cov))

    if not extraction_results:
        print("ERROR: No extraction results produced.", file=sys.stderr)
        return 1

    # ── Step 3: merge ────────────────────────────────────────────────────────
    banner("Merging results")
    merged = merge_extractions(extraction_results)
    merged_path = RESULTS_DIR / "merged.json"
    save_json(merged_path, merged)
    print(f"  Merged result saved -> {merged_path.relative_to(ROOT)}")

    # ── Step 4: summary ──────────────────────────────────────────────────────
    summary = build_summary(extraction_results, coverage_results, merged)
    print(summary)
    summary_path = RESULTS_DIR / "summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    print(f"  Summary saved -> {summary_path.relative_to(ROOT)}")

    # ── Step 5: compare to reference ─────────────────────────────────────────
    ref_path = Path(args.ref)
    if ref_path.exists():
        banner("Comparing to reference: " + ref_path.name)
        ref = load_json(ref_path)
        comparison = compare_to_reference(ref, extraction_results, merged)
        print(comparison)
        comparison_path = RESULTS_DIR / "comparison.txt"
        comparison_path.write_text(comparison, encoding="utf-8")
        print(f"\n  Comparison saved -> {comparison_path.relative_to(ROOT)}")
    else:
        print(f"\n[5/5] Reference file not found at {ref_path} — skipping comparison.")
        print("      Create results_grainger.json with expected values to enable this step.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
