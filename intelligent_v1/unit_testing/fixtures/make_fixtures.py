"""Generate synthetic fixtures needed by the unit_testing grid.

Run once to (re)create:
  - invoice_1_simple.xlsx  → canonical column names, one row
  - invoice_1_hard.xlsx    → same values, obfuscated column labels (merged header,
                              abbreviations, extra blank rows) for the
                              difficult-header Excel test
  - invoice_1_mixed.xlsx   → mix of canonical + abbreviated columns

Run:
    python -m intelligent_v1.unit_testing.fixtures.make_fixtures
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent

ROW = {
    "invoice_number": "INV770958",
    "po_number": "PO309321",
    "vendor": "DigiKey Electronics",
    "customer": "Advanced Robotics Corp",
    "date": "2026-02-22",
    "subtotal": 31191.00,
    "tax": 2651.24,
    "shipping": 87.00,
    "total": 33929.24,
}


def _write_simple():
    out = HERE / "invoice_1_simple.xlsx"
    pd.DataFrame([ROW]).to_excel(out, index=False)
    return out


def _write_hard():
    """Columns renamed to mimic a real-world vendor export: abbreviations,
    shifted label cells, and a blank row before the header. Same data."""
    out = HERE / "invoice_1_hard.xlsx"
    renamed = {
        "Inv #":       ROW["invoice_number"],
        "P.O.":        ROW["po_number"],
        "Supplier":    ROW["vendor"],
        "Bill To":     ROW["customer"],
        "Inv Dt":      ROW["date"],
        "Sub Ttl":     ROW["subtotal"],
        "VAT":         ROW["tax"],
        "Frt":         ROW["shipping"],
        "Grand Total": ROW["total"],
    }
    df = pd.DataFrame([renamed])
    # Pre-pad with two blank rows so the real header isn't row 0
    blank = pd.DataFrame([[None] * len(df.columns)] * 2, columns=df.columns)
    pd.concat([blank, df], ignore_index=True).to_excel(out, index=False)
    return out


def _write_mixed():
    """Mix of canonical and abbreviated columns — tests that the matcher
    can partially recognise exact keys while still handling fuzzy ones."""
    out = HERE / "invoice_1_mixed.xlsx"
    row = {
        "invoice_number": ROW["invoice_number"],
        "P.O.":           ROW["po_number"],
        "vendor":         ROW["vendor"],
        "Bill To":        ROW["customer"],
        "date":           ROW["date"],
        "Sub Ttl":        ROW["subtotal"],
        "tax":            ROW["tax"],
        "Frt":            ROW["shipping"],
        "total":          ROW["total"],
    }
    pd.DataFrame([row]).to_excel(out, index=False)
    return out


def main():
    for fn in (_write_simple, _write_hard, _write_mixed):
        out = fn()
        print(f"  wrote {out.name} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
