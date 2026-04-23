"""Create a single-row Excel fixture mirroring invoice_1 ground truth.

Used as the .xlsx fixture for the pipeline accuracy test. Schema =
supplier_invoice. Sheet has one header row + one data row with column
names that match the canonical schema field keys exactly so the field
extractor can map them with no LLM round trip.
"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).parent / "fixtures" / "invoice_1.xlsx"
OUT.parent.mkdir(parents=True, exist_ok=True)

row = {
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

df = pd.DataFrame([row])
df.to_excel(OUT, index=False)
print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")
