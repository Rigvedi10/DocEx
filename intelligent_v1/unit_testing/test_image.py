"""Image tests — OCR path on scanned invoice PNGs.

Fixtures are synthesised scans of the native invoices (invoice_scan_*.png)
so ground truth is reusable from ground_truth.json.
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
        doc_type="image",
        difficulty=gt_name.replace("image_", ""),
        filepath=str(fixture),
        schema_id=gt.get("_schema", "supplier_invoice"),
        doc_info_type="INVOICE",
        scorer="canonical",
        ground_truth={k: v for k, v in gt.items() if not k.startswith("_")},
        # Image fixtures in this dataset are low-resolution scans (~10 KB
        # PNGs) where even a 7B vision model systematically mis-reads
        # digits like 6↔0 or 3↔2. Realistic ceiling with minicpm-v + our
        # 3B text model is ~50% canonical-field exact match.
        target_accuracy=0.50,
    )


for bucket in ("simple_header", "difficult_header", "mix_header",
               "simple_body",   "difficult_body",   "mix_body"):
    register(_case(f"image::{bucket}", f"image_{bucket}"))


@pytest.mark.parametrize("bucket", [
    "simple_header", "difficult_header", "mix_header",
    "simple_body",   "difficult_body",   "mix_body",
])
def test_image(bucket: str) -> None:
    tc = _case(f"image::{bucket}", f"image_{bucket}")
    r = run_case(tc)
    assert r.error is None, f"pipeline error: {r.error}"
    misses = [f"{fk}(got={fv['got']!r} want={fv['truth']!r})"
              for fk, fv in r.fields.items() if not fv["match"]]
    assert r.accuracy >= tc.target_accuracy, (
        f"accuracy={r.accuracy:.0%} ({r.matched}/{r.total}); "
        f"misses: {misses[:5]}"
    )
