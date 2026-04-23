"""Native-PDF tests (text extractable via pdfplumber, no OCR needed).

Fixtures come from REALISTIC_SUPPLIER_INVOICE_DATASET/ whose ground truth
lives in the repo-root `ground_truth.json`. Each difficulty bucket uses a
different invoice or field subset to cover the assertion space.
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
        doc_type="native_pdf",
        difficulty=gt_name.replace("native_pdf_", ""),
        filepath=str(fixture),
        schema_id=gt.get("_schema", "supplier_invoice"),
        doc_info_type="INVOICE",
        scorer="canonical",
        ground_truth={k: v for k, v in gt.items() if not k.startswith("_")},
    )


# Register with the CLI runner
for bucket in ("simple_header", "difficult_header", "mix_header",
               "simple_body",   "difficult_body",   "mix_body"):
    register(_case(f"native_pdf::{bucket}", f"native_pdf_{bucket}"))


# ── Pytest integration ──
# One parametrized test function makes `pytest -k simple_header` work for
# slicing, and each bucket gets its own assertion with a clear failure msg.

@pytest.mark.parametrize("bucket", [
    "simple_header", "difficult_header", "mix_header",
    "simple_body",   "difficult_body",   "mix_body",
])
def test_native_pdf(bucket: str) -> None:
    tc = _case(f"native_pdf::{bucket}", f"native_pdf_{bucket}")
    r = run_case(tc)
    assert r.error is None, f"pipeline error: {r.error}"
    misses = [f"{fk}(got={fv['got']!r} want={fv['truth']!r})"
              for fk, fv in r.fields.items() if not fv["match"]]
    assert r.accuracy >= tc.target_accuracy, (
        f"accuracy={r.accuracy:.0%} ({r.matched}/{r.total}); "
        f"misses: {misses[:5]}"
    )
