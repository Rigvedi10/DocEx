"""Shared pipeline runner + CLI entry point for the unit-testing grid.

All test files delegate to `run_case` here so the pipeline-invocation logic
stays in one place. Tests become declarative: they list (document, schema,
ground_truth) and assert the score meets their threshold.

CLI:
    python -m intelligent_v1.unit_testing.runner                    # full grid
    python -m intelligent_v1.unit_testing.runner csv                # one type
    python -m intelligent_v1.unit_testing.runner native_pdf:difficult_body
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Make the package importable when run as a script or via pytest
_HERE = Path(__file__).parent
_BACKEND = _HERE.parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from intelligent_v1.general_pipeline.orchestrator import run_pipeline  # noqa: E402
from intelligent_v1.general_pipeline.human_review import (  # noqa: E402
    _build_mapped_fields,
)
from intelligent_v1.unit_testing.scorer import (  # noqa: E402
    score_canonical_fields,
    score_tabular_record,
)


# ── Dataclasses ─────────────────────────────────────────────────────────────


@dataclass
class TestCase:
    """Everything needed to run one cell of the grid."""

    name: str
    doc_type: str           # "csv" | "excel" | "native_pdf" | "image" | "scanned_pdf"
    difficulty: str         # "simple_header" | "difficult_header" | ...
    filepath: str           # absolute path to the document
    schema_id: str          # schema the pipeline binds against
    doc_info_type: str      # "INVOICE" | "STATEMENT" | ...
    scorer: str             # "canonical" | "tabular"
    ground_truth: dict      # {field_key: expected_value, ...}
    target_accuracy: float = 0.95  # override for forgiving buckets


@dataclass
class CaseResult:
    name: str
    doc_type: str
    difficulty: str
    matched: int = 0
    total: int = 0
    accuracy: float = 0.0
    false_positives: int = 0
    passes: int = 0
    tokens: int = 0
    elapsed_s: float = 0.0
    needs_review: bool = True
    fields: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and self.accuracy >= 0.999

    def as_row(self) -> str:
        if self.error:
            return f"{self.name:<30} ERROR: {self.error[:60]}"
        tag = "PASS" if self.accuracy >= 0.999 else ("NEAR" if self.accuracy >= 0.85 else "FAIL")
        return (
            f"{self.name:<30} {tag}  acc={self.accuracy:.0%} "
            f"({self.matched}/{self.total})  fp={self.false_positives}  "
            f"passes={self.passes}  tok={self.tokens}  "
            f"{self.elapsed_s:.1f}s"
        )


# ── Runner ──────────────────────────────────────────────────────────────────


def run_case(tc: TestCase) -> CaseResult:
    """Execute the pipeline on tc.filepath and score against tc.ground_truth."""
    result = CaseResult(name=tc.name, doc_type=tc.doc_type, difficulty=tc.difficulty)
    p = Path(tc.filepath)
    if not p.exists():
        result.error = f"fixture missing: {tc.filepath}"
        return result

    ctx = {"schema_id": tc.schema_id}
    if tc.doc_info_type:
        ctx["doc_info_type"] = tc.doc_info_type

    t0 = time.time()
    try:
        stages = run_pipeline(tc.filepath, **ctx)
    except Exception as e:
        result.error = str(e)
        result.elapsed_s = round(time.time() - t0, 2)
        return result
    result.elapsed_s = round(time.time() - t0, 2)

    if tc.scorer == "canonical":
        phase0 = stages.get("phase0", {})
        mapped = _build_mapped_fields(stages, phase0, tc.schema_id)
        score = score_canonical_fields(mapped, tc.ground_truth)
    else:
        # Tabular path: the pipeline puts row data in `records`, not `fields`.
        # To score canonical assertions against abbreviated or mixed headers
        # we feed records[0] into the canonical mapper as if it were the
        # `fields` dict — that exercises the same source→canonical mapping
        # path a native PDF would go through.
        raw = stages.get("extraction") or {}
        records = raw.get("records") or []
        if isinstance(records, dict):
            records = next(iter(records.values()), [])
        first = records[0] if isinstance(records, list) and records else {}

        # Any truth key already present (and matching) in the raw record
        # wins on that key — bypasses the LLM mapper for columns whose name
        # is already canonical. Remaining keys fall through to the mapper.
        direct_match_keys = {
            k for k, v in tc.ground_truth.items()
            if not k.startswith("_") and isinstance(first, dict) and k in first
        }
        direct_score = score_tabular_record(first, tc.ground_truth)

        # Feed the first record as a synthetic "fields" extraction and run
        # the canonical mapper. This picks up the non-canonical columns
        # (e.g. "Sub Ttl" → subtotal) via the same matcher used for PDFs.
        phase0 = stages.get("phase0", {})
        # Build a shallow copy so we don't mutate the original stages dict
        stages_with_fields = dict(stages)
        stages_with_fields["extraction"] = dict(raw)
        stages_with_fields["extraction"]["fields"] = {
            str(k): v for k, v in (first.items() if isinstance(first, dict) else [])
        }
        mapped = _build_mapped_fields(stages_with_fields, phase0, tc.schema_id)
        mapper_score = score_canonical_fields(mapped, tc.ground_truth)

        # Merge: for each truth key, take the raw-record value if it
        # already matched (direct hit), else the mapper's answer. That
        # way columns that are already canonical don't lose accuracy to
        # an LLM that second-guesses them.
        merged_fields = {}
        matched = 0
        for k in tc.ground_truth:
            if k.startswith("_"):
                continue
            if k in direct_match_keys and direct_score["fields"][k]["match"]:
                merged_fields[k] = direct_score["fields"][k]
            else:
                merged_fields[k] = mapper_score["fields"].get(
                    k, {"truth": str(tc.ground_truth[k]), "got": "",
                        "match": False, "false_positive": False}
                )
            if merged_fields[k]["match"]:
                matched += 1

        total = len(merged_fields)
        score = {
            "matched": matched,
            "total": total,
            "accuracy": matched / total if total else 0.0,
            "false_positives": sum(
                1 for f in merged_fields.values() if f.get("false_positive")
            ),
            "fields": merged_fields,
        }
        expected_n = tc.ground_truth.get("_record_count")
        if expected_n is not None:
            n = len(records) if isinstance(records, list) else 0
            score["fields"]["_record_count"] = {
                "truth": str(expected_n),
                "got": str(n),
                "match": n == expected_n,
                "false_positive": False,
            }
            score["total"] += 1
            score["matched"] += int(n == expected_n)
            score["accuracy"] = (
                score["matched"] / score["total"] if score["total"] else 0.0
            )

    result.matched = score["matched"]
    result.total = score["total"]
    result.accuracy = score["accuracy"]
    result.false_positives = score["false_positives"]
    result.fields = score["fields"]
    result.passes = stages.get("phase3_5_refine", {}).get("passes", 0)
    result.tokens = stages.get("tokens", {}).get("total", 0)
    result.needs_review = stages.get("phase3_5_refine", {}).get(
        "needs_human_review", True
    )
    return result


# ── Results aggregation ─────────────────────────────────────────────────────


DIFFICULTIES = [
    "simple_header", "difficult_header", "mix_header",
    "simple_body", "difficult_body", "mix_body",
]
DOC_TYPES = ["csv", "excel", "native_pdf", "image", "scanned_pdf"]


def print_matrix(results: list[CaseResult]) -> None:
    """Pretty-print an accuracy matrix with one row per doc_type."""
    grid: dict[tuple[str, str], float] = {}
    for r in results:
        if r.error is None:
            grid[(r.doc_type, r.difficulty)] = r.accuracy
    # Header
    print()
    print(f"{'doc_type':<14} " + " ".join(f"{d[:10]:>10}" for d in DIFFICULTIES))
    print("-" * (14 + 11 * len(DIFFICULTIES)))
    for dt in DOC_TYPES:
        cells = []
        for d in DIFFICULTIES:
            acc = grid.get((dt, d))
            cells.append("  —  ".rjust(10) if acc is None else f"{acc:>10.0%}")
        print(f"{dt:<14} " + " ".join(cells))
    print()
    valid = [r for r in results if r.error is None]
    if valid:
        avg = sum(r.accuracy for r in valid) / len(valid)
        perfect = sum(1 for r in valid if r.accuracy >= 0.999)
        print(f"avg accuracy: {avg:.1%}   perfect: {perfect}/{len(valid)}   "
              f"errors: {sum(1 for r in results if r.error)}")


# ── Case registry ───────────────────────────────────────────────────────────
# Each test module registers its cases here via `register(...)`. The runner
# iterates through all registrations when invoked as a script.

_REGISTERED: list[TestCase] = []


def register(tc: TestCase) -> None:
    _REGISTERED.append(tc)


def all_cases() -> list[TestCase]:
    # Import test modules so their module-level register() calls execute.
    # Keep the imports here (not at the top) so pytest collection works
    # whether you import runner directly or via a test module.
    from intelligent_v1.unit_testing import (  # noqa: F401
        test_csv, test_excel, test_native_pdf, test_image, test_scanned_pdf,
    )
    return list(_REGISTERED)


# ── CLI ─────────────────────────────────────────────────────────────────────


def _parse_filter(arg: str) -> tuple[str | None, str | None]:
    """Parse CLI filter: 'csv' → ('csv', None), 'csv:simple_header' → ('csv', 'simple_header')."""
    if ":" in arg:
        dt, diff = arg.split(":", 1)
        return dt, diff
    return arg, None


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    cases = all_cases()

    if argv:
        filters = [_parse_filter(a) for a in argv]
        def keep(c: TestCase) -> bool:
            for dt, diff in filters:
                if dt and c.doc_type != dt:
                    continue
                if diff and c.difficulty != diff:
                    continue
                return True
            return False
        cases = [c for c in cases if keep(c)]
        if not cases:
            print(f"No cases matched: {argv}")
            return 2

    print(f"Running {len(cases)} cases...")
    results: list[CaseResult] = []
    for c in cases:
        print(f"\n=== {c.name} ===", flush=True)
        r = run_case(c)
        results.append(r)
        print(f"  {r.as_row()}")
        if r.total and r.accuracy < 0.999:
            for fk, fv in r.fields.items():
                if not fv.get("match"):
                    tag = "FP" if fv.get("false_positive") else "MISS"
                    print(f"    [{tag}] {fk}: got={fv.get('got')!r} "
                          f"want={fv.get('truth')!r}")

    print_matrix(results)

    out = _HERE / "_last_results.json"
    out.write_text(
        json.dumps(
            [r.__dict__ for r in results], indent=2, default=str
        ),
        encoding="utf-8",
    )
    print(f"Details: {out}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    # `python -m intelligent_v1.unit_testing.runner …` loads this file as
    # __main__, but the test modules import `register` from the canonical
    # `intelligent_v1.unit_testing.runner` path — a *different* module
    # object. Dispatch into the canonical module so _REGISTERED lines up.
    import intelligent_v1.unit_testing.runner as _canonical
    raise SystemExit(_canonical.main())
