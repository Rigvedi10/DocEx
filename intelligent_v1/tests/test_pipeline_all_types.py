"""End-to-end accuracy harness across all 5 supported document types.

Fixtures (one per type):
  native PDF    -> REALISTIC_SUPPLIER_INVOICE_DATASET/invoice_1.pdf
  scanned PDF   -> graingerfive.pdf            (5-page, OCR + 90deg rotation)
  image         -> _invoice_1.png              (rendered from invoice_1.pdf)
  CSV           -> Target 10.31 Payment Information Details.csv
  Excel         -> _invoice_1.xlsx             (synthesized from invoice_1 GT)

For PDF/image fixtures we score canonical-field matches against ground
truth. For tabular fixtures (CSV / Excel) we score the row count and
per-row truth values from the first record.

Output is JSON for easy inspection + a per-fixture summary table.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent                              # .../intelligent_v1/tests
FIXTURES = HERE / "fixtures"                              # .../tests/fixtures
BACKEND = HERE.parents[1]                                 # .../backend/Final_pdf_planer
REPO = BACKEND.parents[1]                                 # .../ui (project root)
DATASET = BACKEND / "REALISTIC_SUPPLIER_INVOICE_DATASET"

sys.path.insert(0, str(BACKEND))

from intelligent_v1.general_pipeline.orchestrator import run_pipeline
from intelligent_v1.general_pipeline.human_review import _build_mapped_fields


# ── Image fixture: render invoice_1.pdf page 1 to PNG (cached) ────────────────

def ensure_image_fixture() -> Path:
    """Render invoice_1.pdf page 1 to a PNG so we have a true image fixture."""
    out = FIXTURES / "invoice_1.png"
    if out.exists():
        return out
    import pdfplumber
    src = DATASET / "invoice_1.pdf"
    with pdfplumber.open(src) as pdf:
        img = pdf.pages[0].to_image(resolution=200).original
        img.save(out, format="PNG")
    print(f"  rendered {src.name} page1 -> {out.name}")
    return out


# ── Comparison helpers (same logic as test_pipeline_accuracy.py) ─────────────

def _norm(v) -> str:
    if v is None:
        return ""
    s = str(v).strip().lower()
    for ch in "$,€£¥":
        s = s.replace(ch, "")
    s = " ".join(s.split())
    # Strip trailing .00 / .0 / -0.0 introduced by float<->string conversions
    if "." in s:
        try:
            f = float(s)
            if f == int(f):
                s = str(int(f))
        except ValueError:
            pass
    return s


def _parse_date(s: str):
    import re
    from datetime import datetime
    s = str(s).strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d",
                "%m-%d-%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y.%m.%d"):
        try:
            d = datetime.strptime(s, fmt)
            return (d.year, d.month, d.day)
        except ValueError:
            continue
    return None


def values_match(extracted, truth) -> bool:
    e = _norm(extracted)
    t = _norm(truth)
    if not e or not t:
        return False
    if e == t:
        return True
    de, dt = _parse_date(extracted), _parse_date(truth)
    if de and dt and de == dt:
        return True
    try:
        ev, tv = float(e), float(t)
        if tv != 0 and abs(ev - tv) / abs(tv) < 0.005:
            return True
        if tv == 0 and abs(ev) < 0.005:
            return True
    except ValueError:
        pass
    if len(e) > 4 and len(t) > 4 and (e in t or t in e):
        return True
    return False


# ── Per-fixture scorers ──────────────────────────────────────────────────────

def score_canonical(stages: dict, truth: dict, schema_id: str) -> dict:
    """For PDF/image fixtures, run the canonical mapper and score per field."""
    phase0 = stages.get("phase0", {})
    mapped = _build_mapped_fields(stages, phase0, schema_id)
    fields = {}
    for fk, tv in truth.items():
        info = mapped.get(fk, {}) or {}
        ev = info.get("value") or ""
        ok = values_match(ev, tv)
        fields[fk] = {
            "truth": str(tv),
            "got": str(ev),
            "conf": round(info.get("confidence", 0) or 0, 3),
            "match": ok,
            "false_positive": bool(ev) and not ok,
        }
    matched = sum(1 for f in fields.values() if f["match"])
    return {
        "matched": matched,
        "total": len(fields),
        "accuracy": matched / len(fields) if fields else 0.0,
        "false_positives": sum(1 for f in fields.values() if f["false_positive"]),
        "fields": fields,
    }


def score_tabular(stages: dict, truth: dict) -> dict:
    """For CSV/Excel fixtures, score record count + per-key first-row values."""
    raw = stages.get("extraction") or {}
    records = raw.get("records") or []
    # Excel returns dict[sheet -> rows]; flatten to first sheet.
    if isinstance(records, dict):
        records = next(iter(records.values()), [])

    n = len(records) if isinstance(records, list) else 0
    expected_n = truth.get("_record_count")

    fields = {}
    if isinstance(records, list) and records:
        first = records[0]
        for k, tv in truth.items():
            if k.startswith("_"):
                continue
            ev = first.get(k) if isinstance(first, dict) else None
            ok = values_match(ev, tv)
            fields[k] = {
                "truth": str(tv),
                "got": "" if ev is None else str(ev),
                "match": ok,
                "false_positive": bool(ev) and not ok,
            }

    checks = list(fields.values())
    matched = sum(1 for f in checks if f["match"])
    total = len(checks)
    extras = {}
    if expected_n is not None:
        extras["record_count"] = {
            "truth": str(expected_n),
            "got": str(n),
            "match": n == expected_n,
        }
        total += 1
        matched += int(extras["record_count"]["match"])

    return {
        "matched": matched,
        "total": total,
        "accuracy": matched / total if total else 0.0,
        "record_count": n,
        "false_positives": sum(1 for f in checks if f["false_positive"]),
        "fields": {**fields, **extras},
    }


# ── Fixture definitions ─────────────────────────────────────────────────────

INVOICE_1_TRUTH = {
    "invoice_number": "INV770958",
    "po_number":      "PO309321",
    "vendor":         "DigiKey Electronics",
    "customer":       "Advanced Robotics Corp",
    "date":           "2026-02-22",
    "subtotal":       31191,
    "tax":            2651.24,
    "shipping":       87,
    "total":          33929.24,
}

GRAINGERFIVE_TRUTH = {
    # Hand-authored from page-1 OCR of graingerfive.pdf
    "invoice_number": "7135182082",
    "invoice_date":   "2026-01-01",
    "vendor_name":    "Grainger",
    "customer_name":  "IGLOO CORP",
    "subtotal":       30707.60,   # NET INVOICE AMOUNT
    "shipping":       595.10,
    "tax":            2575.42,
    "total":          33878.12,
}

# Truth for the Target payment CSV: row 0 + total record count.
TARGET_PAYMENT_TRUTH = {
    "_record_count": 51,  # CSV has a header + 51 data rows (verified)
    "VENDOR NUMBER":   "2684547",
    "VENDOR NAME":     "IGLOO PRODUCTS CORP",
    "PAYMENT DATE":    "2025-10-30",
    "PAYMENT NUMBER":  "2000803262",
    "DOCUMENT NUMBER": "CB501-6370696",
    "DOCUMENT DATE":   "2025-10-15",
    "DOCUMENT AMOUNT": -8151.91,
    "DISCOUNT AMOUNT": 0,
    "NET AMOUNT":      -8151.91,
}


FIXTURE_DEFS = [
    {
        "name":          "native_pdf",
        "filepath":      str(DATASET / "invoice_1.pdf"),
        "schema_id":     "supplier_invoice",
        "doc_info_type": "INVOICE",
        "party_id":      "",
        "scorer":        "canonical",
        "truth":         INVOICE_1_TRUTH,
    },
    {
        "name":          "scanned_pdf",
        "filepath":      str(FIXTURES / "graingerfive.pdf"),
        "schema_id":     "grainger_invoice",
        "doc_info_type": "INVOICE",
        "party_id":      "",
        "scorer":        "canonical",
        "truth":         GRAINGERFIVE_TRUTH,
    },
    {
        "name":          "image",
        "filepath":      "",  # filled in via ensure_image_fixture()
        "schema_id":     "supplier_invoice",
        "doc_info_type": "INVOICE",
        "party_id":      "",
        "scorer":        "canonical",
        "truth":         INVOICE_1_TRUTH,
    },
    {
        "name":          "csv",
        "filepath":      str(BACKEND / "Target 10.31 Payment Information Details.csv"),
        "schema_id":     "target_payment",
        "doc_info_type": "STATEMENT",
        "party_id":      "",
        "scorer":        "tabular",
        "truth":         TARGET_PAYMENT_TRUTH,
    },
    {
        "name":          "excel",
        "filepath":      str(FIXTURES / "invoice_1.xlsx"),
        "schema_id":     "supplier_invoice",
        "doc_info_type": "INVOICE",
        "party_id":      "",
        "scorer":        "tabular",
        "truth":         {**INVOICE_1_TRUTH, "_record_count": 1},
    },
]


# ── Runner ────────────────────────────────────────────────────────────────────

def run_one(fix: dict) -> dict:
    print(f"\n=== {fix['name']:>12} :: {Path(fix['filepath']).name} ===", flush=True)
    ctx = {"schema_id": fix["schema_id"]}
    if fix["doc_info_type"]:
        ctx["doc_info_type"] = fix["doc_info_type"]
    if fix["party_id"]:
        ctx["submitter"] = fix["party_id"]

    t0 = time.time()
    try:
        stages = run_pipeline(fix["filepath"], **ctx)
    except Exception as e:
        print(f"  PIPELINE ERROR: {e}", flush=True)
        return {"name": fix["name"], "error": str(e)}
    elapsed = time.time() - t0

    if fix["scorer"] == "canonical":
        score = score_canonical(stages, fix["truth"], fix["schema_id"])
    else:
        score = score_tabular(stages, fix["truth"])

    score["elapsed_s"] = round(elapsed, 1)
    score["needs_review"] = stages.get("phase3_5_refine", {}).get(
        "needs_human_review", True)
    score["passes"] = stages.get("phase3_5_refine", {}).get("passes", 0)
    score["tokens"] = stages.get("tokens", {}).get("total", 0)

    tag = "PASS" if score["accuracy"] >= 0.999 else "FAIL"
    print(f"  {tag}  acc={score['accuracy']:.0%} "
          f"matched={score['matched']}/{score['total']} "
          f"fp={score['false_positives']} "
          f"passes={score['passes']} "
          f"tokens={score['tokens']} "
          f"time={score['elapsed_s']}s", flush=True)
    if score["accuracy"] < 1.0:
        for fk, fv in score["fields"].items():
            if not fv["match"]:
                tag = "FP" if fv.get("false_positive") else "MISS"
                print(f"    [{tag}] {fk}: got={fv['got']!r} want={fv['truth']!r}",
                      flush=True)
    return {"name": fix["name"], **score}


def main():
    # CLI: pass a fixture name to run only that one (e.g. "scanned_pdf").
    only = set(sys.argv[1:])

    # Render image fixture lazily — only when we're actually going to run
    # the "image" fixture. Keeps the harness usable without a working
    # pdfplumber install when the user just wants to test a PDF or CSV.
    for fx in FIXTURE_DEFS:
        if only and fx["name"] not in only:
            continue
        if fx["name"] == "image" and not fx["filepath"]:
            fx["filepath"] = str(ensure_image_fixture())

    results = []
    for fx in FIXTURE_DEFS:
        if only and fx["name"] not in only:
            continue
        results.append(run_one(fx))

    # Summary
    print("\n" + "=" * 78)
    print(f"{'fixture':<14} {'acc':>6} {'matched':>10} {'fp':>4} {'passes':>7} {'time':>7}")
    print("-" * 78)
    for r in results:
        if "error" in r:
            print(f"{r['name']:<14} ERROR: {r['error']}")
            continue
        print(f"{r['name']:<14} {r['accuracy']:>6.0%} "
              f"{r['matched']:>5d}/{r['total']:<4d} "
              f"{r['false_positives']:>4d} {r['passes']:>7d} {r['elapsed_s']:>6.1f}s")

    # Persist for re-inspection
    out = HERE / "_last_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nFull results: {out}")

    perfect = sum(1 for r in results if r.get("accuracy", 0) >= 0.999)
    print(f"\nPERFECT: {perfect}/{len(results)}")


if __name__ == "__main__":
    main()
