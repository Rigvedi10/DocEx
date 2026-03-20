#!/usr/bin/env python3
"""
statistics_agent/check.py

Runs stat_agent.py on grainger.pdf to generate 3 plan documents, then
compares each generated plan against the reference grainger.json across
multiple dimensions:

  1. Field coverage          — which reference fields appear in each plan
  2. Anchor diversity        — do the 3 plans use different anchor words
  3. Pick type distribution  — spread of pick strategies per plan
  4. Validate coverage       — % of fields with a regex validator
  5. x_range accuracy        — how close generated column bands are to reference
  6. Cross-plan redundancy   — for every reference field, how many plans cover it

Usage:
    cd c:/Users/anees/Desktop/Final_pdf_planer
    python statistics_agent/check.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# ── paths (relative to the project root) ────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent
STAT_AGENT    = ROOT / "stat_agent.py"
GRAINGER_PDF  = ROOT / "grainger.pdf"
GRAINGER_REF  = ROOT / "template" / "grainger.json"
TOKENS_PATH   = ROOT / "grainger_out" / "tokens.json"
OUT_DIR       = ROOT / "template"


# ============================================================================
# Plan introspection helpers
# ============================================================================

def iter_fields(plan: dict):
    """
    Yield (field_name, spec_dict) for every field defined in a plan,
    including header fields, record-level fields, and subrecord columns.
    """
    for layout in plan.get("layouts", []):
        for name, spec in layout.get("fields", {}).items():
            if not name.startswith("_"):
                yield name, spec

        records = layout.get("records", {})
        for name, spec in records.get("fields", {}).items():
            if not name.startswith("_"):
                yield name, spec

        # block_start field
        bs = records.get("block_start", {})
        if bs.get("field"):
            yield bs["field"], bs

        for sub in records.get("subrecords", {}).values():
            for col in sub.get("columns", []):
                yield col.get("name", "?"), col


def get_anchor_words(spec: dict) -> list[str]:
    anchor = spec.get("anchor", {})
    if isinstance(anchor, dict):
        return anchor.get("words", [])
    return []


def get_pick_type(spec: dict) -> str:
    pick = spec.get("pick", {})
    if isinstance(pick, dict):
        return pick.get("type", "column_x_range")
    return "column_x_range"


def get_x_range(spec: dict) -> tuple[int, int] | None:
    pick = spec.get("pick", {})
    if isinstance(pick, dict) and "x_range" in pick:
        r = pick["x_range"]
        return (r[0], r[1])
    if "x_range" in spec:
        r = spec["x_range"]
        return (r[0], r[1])
    return None


def has_validate(spec: dict) -> bool:
    return bool(spec.get("validate", {}).get("regex"))


def load_plan(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def all_field_names(plan: dict) -> set[str]:
    return {name for name, _ in iter_fields(plan)}


# ============================================================================
# Step 1 — run stat_agent.py
# ============================================================================

def run_stat_agent() -> list[Path]:
    """Run stat_agent.py on grainger.pdf (or cached tokens) and return plan paths."""

    # Compute doc_stem exactly as stat_agent.py does
    if TOKENS_PATH.exists():
        stem = TOKENS_PATH.stem
        doc_stem = stem if stem != "tokens" else TOKENS_PATH.parent.name
        cmd = [sys.executable, str(STAT_AGENT),
               "--tokens", str(TOKENS_PATH),
               "--out_dir", str(OUT_DIR)]
        print(f"[stat_agent] Using cached tokens: {TOKENS_PATH}")
    else:
        doc_stem = GRAINGER_PDF.stem.replace(" ", "_").replace(".", "_")
        cmd = [sys.executable, str(STAT_AGENT),
               "--pdf", str(GRAINGER_PDF),
               "--out_dir", str(OUT_DIR)]
        print(f"[stat_agent] Converting PDF: {GRAINGER_PDF}")

    print(f"[stat_agent] doc_stem = {doc_stem!r}")
    print("[stat_agent] Running — this may take ~30 seconds …")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode not in (0, 1):
        print(f"[stat_agent] WARNING: exit code {result.returncode}")

    # Collect generated plans using exact filenames (no ambiguous glob)
    plans = []
    for label in ("plan_a", "plan_b", "plan_c"):
        candidate = OUT_DIR / f"{doc_stem}_{label}.json"
        if candidate.exists():
            plans.append(candidate)
        else:
            print(f"[stat_agent] WARNING: expected plan not found: {candidate.name}")

    if len(plans) < 3:
        print(f"[stat_agent] WARNING: expected 3 plans, found {len(plans)}")
    return plans


# ============================================================================
# Step 2 — comparison metrics
# ============================================================================

def compare_plans(ref_plan: dict, generated_plans: list[tuple[str, dict]]) -> None:

    ref_fields   = all_field_names(ref_plan)
    ref_field_map = dict(iter_fields(ref_plan))
    plan_labels  = [label for label, _ in generated_plans]

    sep = "=" * 72

    # ── 1. Field coverage ────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("1. FIELD COVERAGE  (reference grainger.json has these fields)")
    print(sep)
    header = f"{'Field':<35}" + "".join(f"{lbl:>12}" for lbl in plan_labels)
    print(header)
    print("-" * len(header))

    coverage_counts = defaultdict(int)   # plan_label -> # reference fields found
    for fname in sorted(ref_fields):
        row = f"{fname:<35}"
        for label, plan in generated_plans:
            gen_fields = all_field_names(plan)
            found = fname in gen_fields
            if found:
                coverage_counts[label] += 1
            row += f"{'YES':>12}" if found else f"{'NO':>12}"
        print(row)

    print("-" * len(header))
    total_ref = len(ref_fields)
    row = f"{'TOTAL COVERED':<35}"
    for label in plan_labels:
        row += f"{coverage_counts[label]:>10}/{total_ref:}"
    print(row)

    # ── 2. Extra fields (generated has fields not in reference) ───────────────
    print(f"\n{sep}")
    print("2. EXTRA FIELDS  (fields in generated plan NOT in reference)")
    print(sep)
    any_extra = False
    for label, plan in generated_plans:
        gen_fields = all_field_names(plan)
        extra = gen_fields - ref_fields
        if extra:
            print(f"  {label}: {sorted(extra)}")
            any_extra = True
    if not any_extra:
        print("  None — all generated fields are in the reference.")

    # ── 3. Anchor diversity ───────────────────────────────────────────────────
    print(f"\n{sep}")
    print("3. ANCHOR DIVERSITY  (anchor words per field per plan)")
    print(sep)
    # Only show fields present in at least 2 plans
    common_fields = set()
    for fname in ref_fields:
        count = sum(1 for _, plan in generated_plans if fname in all_field_names(plan))
        if count >= 2:
            common_fields.add(fname)

    header = f"{'Field':<30}" + "".join(f"{lbl:>22}" for lbl in plan_labels)
    print(header)
    print("-" * len(header))
    for fname in sorted(common_fields):
        row = f"{fname:<30}"
        for label, plan in generated_plans:
            field_map = dict(iter_fields(plan))
            spec = field_map.get(fname, {})
            words = get_anchor_words(spec)
            cell = " ".join(words)[:20] if words else "—"
            row += f"{cell:>22}"
        print(row)

    # anchor uniqueness score
    print(f"\n  Anchor uniqueness: for each field, how many plans use DIFFERENT anchors?")
    unique_counts = []
    for fname in sorted(common_fields):
        anchors = []
        for _, plan in generated_plans:
            fm = dict(iter_fields(plan))
            spec = fm.get(fname, {})
            anchors.append(tuple(get_anchor_words(spec)))
        unique = len(set(anchors))
        unique_counts.append(unique)
        print(f"    {fname:<30} {unique}/{len(generated_plans)} unique anchors")
    if unique_counts:
        avg = sum(unique_counts) / len(unique_counts)
        print(f"\n  Average anchor uniqueness: {avg:.2f}/{len(generated_plans)}  "
              f"(3.0 = all plans use different anchors)")

    # ── 4. Pick type distribution ─────────────────────────────────────────────
    print(f"\n{sep}")
    print("4. PICK TYPE DISTRIBUTION")
    print(sep)
    for label, plan in [("reference (grainger.json)", ref_plan)] + generated_plans:
        type_counts: dict[str, int] = defaultdict(int)
        for _, spec in iter_fields(plan):
            type_counts[get_pick_type(spec)] += 1
        total = sum(type_counts.values())
        print(f"\n  {label}  ({total} fields):")
        for pt, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
            bar = "#" * cnt
            print(f"    {pt:<40} {cnt:3d}  {bar}")

    # ── 5. Validate coverage ──────────────────────────────────────────────────
    print(f"\n{sep}")
    print("5. VALIDATE REGEX COVERAGE  (% of fields with a validate.regex)")
    print(sep)
    for label, plan in [("reference (grainger.json)", ref_plan)] + generated_plans:
        fields_list = list(iter_fields(plan))
        with_val = sum(1 for _, spec in fields_list if has_validate(spec))
        total = len(fields_list) or 1
        pct = 100 * with_val / total
        bar = "#" * int(pct / 5)
        print(f"  {label:<35}  {with_val:3d}/{total:3d}  ({pct:.0f}%)  {bar}")

    # ── 6. x_range accuracy (for shared fields with x_ranges) ────────────────
    print(f"\n{sep}")
    print("6. x_range ACCURACY  (generated vs reference, for fields with x_range)")
    print(sep)
    print(f"  {'Field':<30} {'Ref x_range':>14}" +
          "".join(f"{lbl:>18}" for lbl in plan_labels))
    print("  " + "-" * (30 + 14 + 18 * len(generated_plans)))

    for fname in sorted(ref_fields):
        ref_xr = get_x_range(ref_field_map.get(fname, {}))
        if ref_xr is None:
            continue
        row = f"  {fname:<30} {str(list(ref_xr)):>14}"
        for label, plan in generated_plans:
            fm = dict(iter_fields(plan))
            spec = fm.get(fname, {})
            gen_xr = get_x_range(spec)
            if gen_xr is None:
                row += f"{'—':>18}"
            else:
                # closeness: average absolute difference of endpoints
                diff = (abs(gen_xr[0] - ref_xr[0]) + abs(gen_xr[1] - ref_xr[1])) / 2
                row += f"{str(list(gen_xr)):>14} d{diff:>2.0f}"
        print(row)

    # ── 7. Cross-plan redundancy ──────────────────────────────────────────────
    print(f"\n{sep}")
    print("7. CROSS-PLAN REDUNDANCY  (how many plans cover each reference field)")
    print(sep)
    print("  Coverage = 3/3 means all plans can extract the field (best redundancy)")
    coverage_dist: dict[int, list[str]] = defaultdict(list)
    for fname in sorted(ref_fields):
        count = sum(1 for _, plan in generated_plans if fname in all_field_names(plan))
        coverage_dist[count].append(fname)

    for c in sorted(coverage_dist.keys(), reverse=True):
        fields_at_c = coverage_dist[c]
        label_str = f"{c}/{len(generated_plans)} plans"
        print(f"\n  {label_str} ({len(fields_at_c)} fields):")
        for f in fields_at_c:
            print(f"    • {f}")

    # Summary score
    total_ref_f = len(ref_fields)
    all_covered = len(coverage_dist.get(3, []))
    two_covered = len(coverage_dist.get(2, []))
    one_covered = len(coverage_dist.get(1, []))
    zero_covered = len(coverage_dist.get(0, []))
    print(f"\n  Redundancy summary ({total_ref_f} reference fields):")
    print(f"    All 3 plans cover:  {all_covered:3d} fields  ({100*all_covered/total_ref_f:.0f}%)")
    print(f"    2 of 3 plans cover: {two_covered:3d} fields  ({100*two_covered/total_ref_f:.0f}%)")
    print(f"    1 of 3 plans cover: {one_covered:3d} fields  ({100*one_covered/total_ref_f:.0f}%)")
    print(f"    No plan covers:     {zero_covered:3d} fields  ({100*zero_covered/total_ref_f:.0f}%)")
    combined = all_covered + two_covered + one_covered
    print(f"\n  Overall field coverage by at least 1 plan: "
          f"{combined}/{total_ref_f} ({100*combined/total_ref_f:.0f}%)")

    print(f"\n{sep}\n")


# ============================================================================
# Entry point
# ============================================================================

def main() -> int:
    print("=" * 72)
    print("  stat_agent check — grainger.pdf vs grainger.json")
    print("=" * 72)

    if not GRAINGER_PDF.exists():
        print(f"ERROR: grainger.pdf not found at {GRAINGER_PDF}", file=sys.stderr)
        return 1
    if not GRAINGER_REF.exists():
        print(f"ERROR: grainger.json not found at {GRAINGER_REF}", file=sys.stderr)
        return 1

    # Step 1: generate plans
    plan_paths = run_stat_agent()
    if not plan_paths:
        print("ERROR: stat_agent produced no plan files.", file=sys.stderr)
        return 1

    # Step 2: load plans
    ref_plan = load_plan(GRAINGER_REF)
    generated = []
    for path in plan_paths:
        label = path.stem   # e.g. "grainger_pdf_plan_a"
        try:
            plan = load_plan(path)
            generated.append((label, plan))
            print(f"[check] Loaded: {path.name}")
        except Exception as e:
            print(f"[check] Could not load {path.name}: {e}")

    if not generated:
        print("ERROR: No generated plans could be loaded.", file=sys.stderr)
        return 1

    # Step 3: compare
    compare_plans(ref_plan, generated)
    return 0


if __name__ == "__main__":
    sys.exit(main())
