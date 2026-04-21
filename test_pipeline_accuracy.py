"""
Pipeline accuracy test suite.

Tests the extraction pipeline against ground-truth values for multiple
document types. Measures per-field and per-document accuracy, identifies
false positives, misses, and partial matches.

Run:
    cd Final_pdf_planer
    python test_pipeline_accuracy.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from intelligent_v1.general_pipeline.orchestrator import run_pipeline
from intelligent_v1.general_pipeline.human_review import _build_mapped_fields


# ── Normalise values for comparison ──────────────────────────────────────────

def norm(v):
    """Loose normalisation for comparing extracted vs ground-truth values."""
    if v is None:
        return ""
    s = str(v).strip().lower()
    # Strip currency symbols, commas, leading zeros on decimals
    s = s.replace("$", "").replace(",", "").replace("€", "").replace("£", "")
    # Normalise whitespace
    s = " ".join(s.split())
    # Strip trailing .00 on integers
    if s.endswith(".00"):
        s = s[:-3]
    return s


def _parse_date(s: str):
    """Try parsing a date string in common formats. Returns (Y, M, D) or None."""
    import re
    from datetime import datetime
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d",
                "%m-%d-%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y.%m.%d"):
        try:
            d = datetime.strptime(s, fmt)
            return (d.year, d.month, d.day)
        except ValueError:
            continue
    return None


def values_match(extracted, truth) -> bool:
    """Compare an extracted value to a ground-truth value with tolerance."""
    e = norm(extracted)
    t = norm(truth)
    if not e or not t:
        return False
    if e == t:
        return True
    # Date equivalence: "2026-01-01" == "01/01/2026"
    de = _parse_date(str(extracted).strip())
    dt = _parse_date(str(truth).strip())
    if de and dt and de == dt:
        return True
    # Numeric near-match (within 0.5% for rounding)
    try:
        ev = float(e)
        tv = float(t)
        if tv != 0 and abs(ev - tv) / abs(tv) < 0.005:
            return True
    except ValueError:
        pass
    # Substring match for names (e.g. "Advanced Robotics" vs "Advanced Robotics Corp")
    if len(e) > 4 and len(t) > 4:
        if e in t or t in e:
            return True
    return False


# ── Test runner ──────────────────────────────────────────────────────────────

def run_test(filepath: str, truth: dict, schema_id: str,
             party_id: str = "", doc_info_type: str = "") -> dict:
    """Run the pipeline on one document, compare to ground truth."""
    ctx = {"schema_id": schema_id}
    if party_id:
        ctx["submitter"] = party_id
    if doc_info_type:
        ctx["doc_info_type"] = doc_info_type

    t0 = time.time()
    stages = run_pipeline(filepath, **ctx)
    elapsed = time.time() - t0

    phase0 = stages.get("phase0", {})
    mapped = _build_mapped_fields(stages, phase0, schema_id)

    refine = stages.get("phase3_5_refine", {})
    passes = refine.get("passes", 0)
    needs_review = refine.get("needs_human_review", True)
    corrections = refine.get("corrections", [])
    tokens = stages.get("tokens", {}).get("total", 0)

    results = {}
    for field_key, truth_val in truth.items():
        ext = mapped.get(field_key, {})
        ext_val = ext.get("value") or ""
        conf = ext.get("confidence", 0)
        match = values_match(ext_val, truth_val)
        results[field_key] = {
            "truth": str(truth_val),
            "extracted": ext_val,
            "confidence": round(conf, 3),
            "match": match,
            "false_positive": bool(ext_val) and not match,
        }

    total_fields = len(truth)
    matched_fields = sum(1 for r in results.values() if r["match"])
    false_positives = sum(1 for r in results.values() if r["false_positive"])
    accuracy = matched_fields / total_fields if total_fields else 0

    return {
        "accuracy": round(accuracy, 4),
        "matched": matched_fields,
        "total": total_fields,
        "false_positives": false_positives,
        "needs_review": needs_review,
        "passes": passes,
        "corrections": len(corrections),
        "tokens": tokens,
        "elapsed": round(elapsed, 1),
        "fields": results,
    }


# ── Test definitions ─────────────────────────────────────────────────────────

DATASET = Path("REALISTIC_SUPPLIER_INVOICE_DATASET")

def load_invoice_tests():
    """Load all invoice ground truths."""
    gt = json.loads((DATASET / "ground_truth.json").read_text(encoding="utf-8"))
    tests = []
    for item in gt:
        filepath = str(DATASET / item["file"])
        if not Path(filepath).exists():
            continue
        truth = {k: v for k, v in item.items() if k != "file"}
        tests.append({
            "name": item["file"],
            "filepath": filepath,
            "truth": truth,
            "schema_id": "supplier_invoice",
            "party_id": "BUTABOMA",
            "doc_info_type": "INVOICE",
        })
    return tests


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = load_invoice_tests()
    print(f"Loaded {len(tests)} invoice tests")
    print()

    # Run a subset for speed (first 8 docs) — increase for full suite
    subset = tests[:8]

    all_results = []
    for t in subset:
        print(f"  Running {t['name']}...", end=" ", flush=True)
        try:
            r = run_test(
                t["filepath"], t["truth"], t["schema_id"],
                t.get("party_id", ""), t.get("doc_info_type", ""),
            )
            all_results.append({"name": t["name"], **r})
            status = "PASS" if r["accuracy"] >= 0.99 else "FAIL"
            print(f"{status}  acc={r['accuracy']:.0%}  "
                  f"fp={r['false_positives']}  "
                  f"passes={r['passes']}  "
                  f"review={r['needs_review']}  "
                  f"tokens={r['tokens']}  "
                  f"time={r['elapsed']}s")

            # Show per-field detail for failures
            if r["accuracy"] < 1.0:
                for fk, fv in r["fields"].items():
                    if not fv["match"]:
                        tag = "FP" if fv["false_positive"] else "MISS"
                        print(f"    [{tag}] {fk}: "
                              f"got={fv['extracted']!r} "
                              f"want={fv['truth']!r} "
                              f"conf={fv['confidence']}")
        except Exception as e:
            print(f"ERROR: {e}")
            all_results.append({"name": t["name"], "error": str(e)})

    # Summary
    print()
    print("=" * 70)
    valid = [r for r in all_results if "accuracy" in r]
    if valid:
        avg_acc = sum(r["accuracy"] for r in valid) / len(valid)
        perfect = sum(1 for r in valid if r["accuracy"] >= 0.99)
        avg_passes = sum(r["passes"] for r in valid) / len(valid)
        avg_tokens = sum(r["tokens"] for r in valid) / len(valid)
        total_fp = sum(r["false_positives"] for r in valid)
        review_count = sum(1 for r in valid if r["needs_review"])

        print(f"RESULTS: {len(valid)} docs tested")
        print(f"  Average accuracy      : {avg_acc:.1%}")
        print(f"  Perfect (>=99%)        : {perfect}/{len(valid)}")
        print(f"  False positives total : {total_fp}")
        print(f"  Need human review     : {review_count}/{len(valid)}")
        print(f"  Avg passes            : {avg_passes:.1f}")
        print(f"  Avg tokens            : {avg_tokens:.0f}")
