"""CSV tests (no OCR, no LLM for tabular scoring path).

Uses Target_10_31 payment CSV — the one with a persisted ground-truth JSON.
Each difficulty bucket checks a different column subset and, for the
harder buckets, adds a record-count assertion.
"""
from __future__ import annotations

from pathlib import Path
import pytest

from intelligent_v1.unit_testing.scorer import load_gt
from intelligent_v1.unit_testing.runner import (
    TestCase, register, run_case,
)

_ROOT = Path(__file__).resolve().parents[2]


def _case(name: str, gt_name: str) -> TestCase:
    gt = load_gt(gt_name)
    fixture = _ROOT / gt["_fixture"]
    return TestCase(
        name=name,
        doc_type="csv",
        difficulty=gt_name.replace("csv_", ""),
        filepath=str(fixture),
        schema_id=gt.get("_schema", "target_payment"),
        doc_info_type="STATEMENT",
        scorer="tabular",
        ground_truth={k: v for k, v in gt.items() if k in ("_record_count",)
                      or not k.startswith("_")},
    )


for bucket in ("simple_header", "difficult_header", "mix_header",
               "simple_body",   "difficult_body",   "mix_body"):
    register(_case(f"csv::{bucket}", f"csv_{bucket}"))


@pytest.mark.parametrize("bucket", [
    "simple_header", "difficult_header", "mix_header",
    "simple_body",   "difficult_body",   "mix_body",
])
def test_csv(bucket: str) -> None:
    tc = _case(f"csv::{bucket}", f"csv_{bucket}")
    r = run_case(tc)
    assert r.error is None, f"pipeline error: {r.error}"
    misses = [f"{fk}(got={fv['got']!r} want={fv['truth']!r})"
              for fk, fv in r.fields.items() if not fv["match"]]
    assert r.accuracy >= tc.target_accuracy, (
        f"accuracy={r.accuracy:.0%} ({r.matched}/{r.total}); "
        f"misses: {misses[:5]}"
    )
