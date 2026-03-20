"""
PDF Table Extractor
-------------------
Extracts table rows from PDFs by locating column headers and using their
x-positions to assign data tokens to the correct column.

Usage:
    python pdf_table_extractor.py

Requirements:
    pip install pdfplumber
"""

import pdfplumber
import json
import re


def extract_table(pdf_path, columns, stop_word=None, pages=None, min_filled=2):
    """
    Extract table rows from a PDF by column header names.

    Parameters
    ----------
    pdf_path : str
        Path to the PDF file.

    columns : list of dict
        Each dict defines one column:
            name            (required) Output field name
            header          (required) Exact token string as it appears in PDF
            y_min           (optional) Min y to search for header token (avoids duplicates)
            y_max           (optional) Max y to search for header token
            x_center        (optional) Manual x-center override (use when header is ambiguous
                            or shared with another column e.g. duplicate "PO" tokens)
            x_boundary_left (optional) Hard left boundary override for this column's x range
                            (use when auto midpoint bleeds from the adjacent left column)

    stop_word : str, optional
        Stop extracting rows when the first token of a row matches this string.
        E.g. "TOTAL:" to stop before the totals row.

    pages : list of int, optional
        1-based page numbers to process. None = all pages.

    min_filled : int, optional
        Minimum number of non-null columns a row must have to be included.
        Filters out sparse/junk rows. Default: 2.

    Returns
    -------
    list of dict
        One dict per data row, keyed by column name.
    """
    rows_out = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if pages and page.page_number not in pages:
                continue

            words = page.extract_words(keep_blank_chars=False, use_text_flow=True)

            # ── 1. Locate each column header ──────────────────────────────────
            col_positions = {}  # name -> x_center
            header_y_max = 0  # bottom of the lowest header token found

            for col in columns:
                for w in words:
                    if w["text"] == col["header"] and col.get("y_min", 0) <= w[
                        "top"
                    ] <= col.get("y_max", 9999):
                        col_positions[col["name"]] = (
                            col["x_center"]
                            if "x_center" in col
                            else (w["x0"] + w["x1"]) / 2
                        )
                        header_y_max = max(header_y_max, w["bottom"])
                        break  # take first match within y band

            missing = [c["name"] for c in columns if c["name"] not in col_positions]
            if missing:
                print(
                    f"  Page {page.page_number}: skipping — headers not found: {missing}"
                )
                continue

            print(f"  Page {page.page_number}: all {len(columns)} headers found ✓")

            # ── 2. Compute column x-ranges ─────────────────────────────────────
            sorted_names = sorted(col_positions, key=lambda n: col_positions[n])
            centers = [col_positions[n] for n in sorted_names]

            # Build left boundaries — use x_boundary_left override if provided
            boundaries = [0.0]
            for i in range(len(centers) - 1):
                next_col = next(c for c in columns if c["name"] == sorted_names[i + 1])
                if "x_boundary_left" in next_col:
                    boundaries.append(float(next_col["x_boundary_left"]))
                else:
                    boundaries.append((centers[i] + centers[i + 1]) / 2)
            boundaries.append(float(page.width))

            col_ranges = {
                n: (boundaries[i], boundaries[i + 1])
                for i, n in enumerate(sorted_names)
            }

            # ── 3. Collect data words below header ────────────────────────────
            data_words = [w for w in words if w["top"] >= header_y_max]

            # Group into rows by y proximity (tol = 6pt)
            row_groups = []
            for w in sorted(data_words, key=lambda x: x["top"]):
                placed = False
                for grp in row_groups:
                    if abs(w["top"] - grp[0]["top"]) < 6:
                        grp.append(w)
                        placed = True
                        break
                if not placed:
                    row_groups.append([w])

            # ── 4. Assign tokens to columns ───────────────────────────────────
            for grp in row_groups:
                # Stop condition
                if stop_word and grp and grp[0]["text"] == stop_word:
                    break

                record = {}
                for col in columns:
                    n = col["name"]
                    x0, x1 = col_ranges[n]
                    col_words = [
                        w["text"] for w in grp if w["x0"] < x1 and w["x1"] > x0
                    ]
                    record[n] = " ".join(col_words).strip() or None

                if sum(1 for v in record.values() if v) >= min_filled:
                    rows_out.append(record)

    return rows_out


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — edit this section for your PDF
# ══════════════════════════════════════════════════════════════════════════════

PDF_PATH = "GP-204_2025_IGLOO_PO_460483____WM_CAM_xlsx.pdf"

# ── Page 1: Commercial Invoice ────────────────────────────────────────────────
INVOICE_COLUMNS = [
    # name              header token    y band to find it       x_center override
    {"name": "PO #", "header": "PO", "y_min": 170, "y_max": 182, "x_center": 77.8},
    {"name": "Item #", "header": "Item", "y_min": 170, "y_max": 182, "x_center": 124.0},
    {
        "name": "Item Description",
        "header": "Description",
        "y_min": 170,
        "y_max": 182,
        "x_center": 248.0,
    },
    {"name": "QTY", "header": "QTY(PCS", "y_min": 165, "y_max": 180},
    {"name": "Unit Price(USD)", "header": "Price(USD)", "y_min": 170, "y_max": 182},
    {"name": "Amount(USD)", "header": "Amount(USD)", "y_min": 170, "y_max": 182},
]

# ── Page 2: Packing List ──────────────────────────────────────────────────────
PACKING_COLUMNS = [
    {"name": "PO #", "header": "PO", "y_min": 158, "y_max": 163, "x_center": 40.5},
    {"name": "DI PO", "header": "PO", "y_min": 158, "y_max": 163, "x_center": 75.3},
    {"name": "Item #", "header": "Item", "y_min": 158, "y_max": 163, "x_center": 107.2},
    {
        "name": "DI ITEM#",
        "header": "ITEM#",
        "y_min": 158,
        "y_max": 163,
        "x_center": 147.0,
    },
    {
        "name": "Description",
        "header": "Description",
        "y_min": 158,
        "y_max": 163,
        "x_center": 225.0,
    },
    {"name": "Pcs/Ctn", "header": "Pcs/Ctn", "y_min": 158, "y_max": 163},
    {"name": "QTY(PCS)", "header": "QTY(PCS)", "y_min": 158, "y_max": 163},
    {"name": "CARTON", "header": "CARTON", "y_min": 158, "y_max": 163},
    {"name": "GW/CTN", "header": "GW/CTN", "y_min": 158, "y_max": 163},
    {"name": "G.W(KGS)", "header": "G.W(KGS)", "y_min": 158, "y_max": 163},
    {"name": "NW/CTN", "header": "CTN", "y_min": 158, "y_max": 163, "x_center": 436.5},
    {"name": "N.W(KGS)", "header": "N.W(KGS)", "y_min": 158, "y_max": 163},
    # x_boundary_left=475 prevents N.W(KGS) bleeding into MEAS_L (only 5px gap in PDF)
    {
        "name": "MEAS_L(CM)",
        "header": "MEAS(CM)",
        "y_min": 158,
        "y_max": 163,
        "x_center": 484.8,
        "x_boundary_left": 475.0,
    },
    {
        "name": "MEAS_W(CM)",
        "header": "MEAS(CM)",
        "y_min": 158,
        "y_max": 163,
        "x_center": 505.8,
    },
    {
        "name": "MEAS_H(CM)",
        "header": "MEAS(CM)",
        "y_min": 158,
        "y_max": 163,
        "x_center": 529.0,
    },
    {"name": "CBM", "header": "CBM", "y_min": 158, "y_max": 163, "x_center": 557.4},
]


def clean_invoice_rows(rows):
    """No post-processing needed for invoice rows."""
    return rows


def clean_packing_rows(rows):
    """
    Filter and clean packing list rows:
    - Keep only rows where PO # is a 6-digit number (drops footer/totals rows)
    - Strip the DI PO number that bleeds into PO # column
    - Strip description words that bleed into DI ITEM# column
    - Strip 'DI ' prefix that bleeds into Pcs/Ctn from description column
    """
    cleaned = []
    for r in rows:
        if not (r.get("PO #") and re.match(r"^\d{6}", str(r["PO #"]))):
            continue
        if r.get("PO #"):
            r["PO #"] = r["PO #"].split()[0]
        if r.get("DI ITEM#"):
            r["DI ITEM#"] = r["DI ITEM#"].split()[0]
        if r.get("Pcs/Ctn") and r["Pcs/Ctn"].startswith("DI "):
            r["Pcs/Ctn"] = r["Pcs/Ctn"].split()[-1]
        cleaned.append(r)
    return cleaned


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"\nExtracting from: {PDF_PATH}\n")

    print("── Page 1: Commercial Invoice ──")
    invoice_rows = extract_table(
        PDF_PATH, columns=INVOICE_COLUMNS, stop_word="TOTAL:", pages=[1]
    )
    invoice_rows = clean_invoice_rows(invoice_rows)

    print("\n── Page 2: Packing List ──")
    packing_rows_raw = extract_table(
        PDF_PATH, columns=PACKING_COLUMNS, stop_word="192780", pages=[2]
    )
    packing_rows = clean_packing_rows(packing_rows_raw)

    # ── Print results ──────────────────────────────────────────────────────────
    print("\n\n═══════════════════════════════════════")
    print("  COMMERCIAL INVOICE — Page 1")
    print(f"  {len(invoice_rows)} rows")
    print("═══════════════════════════════════════")
    print(json.dumps(invoice_rows, indent=2))

    print("\n\n═══════════════════════════════════════")
    print("  PACKING LIST — Page 2")
    print(f"  {len(packing_rows)} rows")
    print("═══════════════════════════════════════")
    print(json.dumps(packing_rows, indent=2))

    # ── Save to JSON files ─────────────────────────────────────────────────────
    with open("invoice_rows.json", "w") as f:
        json.dump(invoice_rows, f, indent=2)
    print("\n✓ Saved invoice_rows.json")

    with open("packing_rows.json", "w") as f:
        json.dump(packing_rows, f, indent=2)
    print("✓ Saved packing_rows.json")
