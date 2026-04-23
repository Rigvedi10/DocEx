"""Scanned-PDF tests — OCR + rotation detection + multi-page refinement.

Uses graingerfive.pdf as the single fixture; difficulty buckets partition
the canonical field list so we get six focused assertions without running
the expensive OCR pipeline six extra times in a pytest CI run (pytest will
still call run_case six times — that cost is the nature of the grid).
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
        doc_type="scanned_pdf",
        difficulty=gt_name.replace("scanned_pdf_", ""),
        filepath=str(fixture),
        schema_id=gt.get("_schema", "grainger_invoice"),
        doc_info_type="INVOICE",
        scorer="canonical",
        ground_truth={k: v for k, v in gt.items() if not k.startswith("_")},
        target_accuracy=0.80,  # same OCR-noise caveat as test_image
    )


for bucket in ("simple_header", "difficult_header", "mix_header",
               "simple_body",   "difficult_body",   "mix_body"):
    register(_case(f"scanned_pdf::{bucket}", f"scanned_pdf_{bucket}"))


@pytest.mark.parametrize("bucket", [
    "simple_header", "difficult_header", "mix_header",
    "simple_body",   "difficult_body",   "mix_body",
])
def test_scanned_pdf(bucket: str) -> None:
    tc = _case(f"scanned_pdf::{bucket}", f"scanned_pdf_{bucket}")
    r = run_case(tc)
    assert r.error is None, f"pipeline error: {r.error}"
    misses = [f"{fk}(got={fv['got']!r} want={fv['truth']!r})"
              for fk, fv in r.fields.items() if not fv["match"]]
    assert r.accuracy >= tc.target_accuracy, (
        f"accuracy={r.accuracy:.0%} ({r.matched}/{r.total}); "
        f"misses: {misses[:5]}"
    )
