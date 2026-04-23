"""Tolerant value-comparison + scoring utilities shared by every test.

Lives in its own module so tests, the CLI runner, and one-off debug scripts
all use the same definition of "match". Keep this tiny and deterministic —
no side effects, no network, no LLM calls.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import re


# ── Normalisation ───────────────────────────────────────────────────────────

def _norm(v) -> str:
    """Lowercase, strip whitespace + currency symbols + thousands separators.
    Trailing .00 / .0 are dropped so '42' matches '42.00'."""
    if v is None:
        return ""
    s = str(v).strip().lower()
    for ch in "$,€£¥":
        s = s.replace(ch, "")
    s = " ".join(s.split())
    if "." in s:
        try:
            f = float(s)
            if f == int(f):
                s = str(int(f))
        except ValueError:
            pass
    return s


_DATE_FORMATS = (
    "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d",
    "%m-%d-%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y.%m.%d",
    "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y",
)


def _parse_date(s):
    """Return (y, m, d) tuple if parseable, else None."""
    s = str(s).strip()
    for fmt in _DATE_FORMATS:
        try:
            d = datetime.strptime(s, fmt)
            return (d.year, d.month, d.day)
        except ValueError:
            continue
    return None


# ── Comparison ──────────────────────────────────────────────────────────────

def values_match(extracted, truth) -> bool:
    """Loose equality: handles date formats, numeric rounding, and name
    substrings. Two non-empty strings match if any of these pass:
      - normalised string equality
      - same calendar date in any format
      - same float ± 0.5% tolerance
      - either is a substring of the other (for short names like 'Grainger')
    """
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
        if tv == 0:
            return abs(ev) < 0.005
        if abs(ev - tv) / abs(tv) < 0.005:
            return True
    except ValueError:
        pass

    # name / substring — require both ≥ 5 chars so we don't match "INC" to everything
    if len(e) >= 5 and len(t) >= 5 and (e in t or t in e):
        return True

    return False


# ── Scoring helpers ─────────────────────────────────────────────────────────

def score_canonical_fields(mapped: dict, truth: dict) -> dict:
    """Score an extracted canonical-field dict vs a ground-truth dict.
    Returns {matched, total, accuracy, fields: {field_key: {...}}}.
    """
    fields: dict[str, dict] = {}
    for fk, tv in truth.items():
        if fk.startswith("_"):
            continue
        info = mapped.get(fk, {}) or {}
        ev = info.get("value") if isinstance(info, dict) else info
        ev = "" if ev is None else str(ev)
        ok = values_match(ev, tv)
        fields[fk] = {
            "truth": str(tv),
            "got": ev,
            "conf": round(info.get("confidence", 0) if isinstance(info, dict) else 0, 3),
            "match": ok,
            "false_positive": bool(ev) and not ok,
        }
    matched = sum(1 for f in fields.values() if f["match"])
    total = len(fields)
    return {
        "matched": matched,
        "total": total,
        "accuracy": matched / total if total else 0.0,
        "false_positives": sum(1 for f in fields.values() if f["false_positive"]),
        "fields": fields,
    }


def score_tabular_record(record: dict, truth: dict) -> dict:
    """Score a single record (dict) against truth. Used for CSV / Excel
    tests where the first data row is the assertion target."""
    fields: dict[str, dict] = {}
    for k, tv in truth.items():
        if k.startswith("_"):
            continue
        ev = record.get(k) if isinstance(record, dict) else None
        ev_str = "" if ev is None else str(ev)
        ok = values_match(ev, tv)
        fields[k] = {
            "truth": str(tv),
            "got": ev_str,
            "match": ok,
            "false_positive": bool(ev_str) and not ok,
        }
    matched = sum(1 for f in fields.values() if f["match"])
    total = len(fields)
    return {
        "matched": matched,
        "total": total,
        "accuracy": matched / total if total else 0.0,
        "false_positives": sum(1 for f in fields.values() if f["false_positive"]),
        "fields": fields,
    }


# ── Ground-truth loader ─────────────────────────────────────────────────────

def load_gt(name: str) -> dict:
    """Load a ground-truth JSON from unit_testing/ground_truth/<name>.json."""
    root = Path(__file__).parent / "ground_truth"
    path = root / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Ground truth not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
