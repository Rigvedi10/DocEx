"""
statistics_agent/final_output/streamlit_app.py

Streamlit UI that runs chunkedplus.py on any PDF and displays the extracted
header fields, PO records, invoice rows, and line items.

Run:
    cd c:/Users/anees/Desktop/Final_pdf_planer
    streamlit run statistics_agent/final_output/streamlit_app.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT        = Path(__file__).resolve().parent.parent.parent
CHUNKEDPLUS = Path(__file__).resolve().parent / "chunkedplus.py"
UPLOADS_DIR = Path(__file__).resolve().parent / "uploads"
DEFAULT_PDF = ROOT / "grainger.pdf"
DEFAULT_REF = ROOT / "template" / "grainger.json"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _first(lst):
    if isinstance(lst, list):
        return lst[0] if lst else None
    return lst


def _flat(val):
    if isinstance(val, list):
        if val and isinstance(val[0], list):
            return ", ".join(str(v) for sub in val for v in sub)
        return ", ".join(str(v) for v in val)
    return str(val) if val is not None else ""


def out_dir_for(pdf_path: Path) -> Path:
    stem = pdf_path.stem.replace(" ", "_").replace(".", "_")
    return Path(__file__).resolve().parent / f"results_{stem}"


def extraction_path_for(pdf_path: Path) -> Path:
    return out_dir_for(pdf_path) / "extraction.json"


def comparison_path_for(pdf_path: Path) -> Path:
    return out_dir_for(pdf_path) / "comparison.txt"


def combined_plan_path_for(pdf_path: Path) -> Path:
    return out_dir_for(pdf_path) / "combined_plan.json"


def load_json(path: Path) -> dict | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Extractor",
    page_icon=":page_facing_up:",
    layout="wide",
)

st.title("PDF Extractor")
st.caption(
    "Powered by **chunkedplus.py** — chunked LLM extraction with 5-strategy verification"
)

# ---------------------------------------------------------------------------
# Sidebar — PDF selection & run controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Document")

    source = st.radio("PDF source", ["Use grainger.pdf (default)", "Upload a PDF"],
                      horizontal=False)

    pdf_path: Path | None = None

    if source == "Use grainger.pdf (default)":
        if DEFAULT_PDF.exists():
            pdf_path = DEFAULT_PDF
            st.success(f"grainger.pdf  ({DEFAULT_PDF.stat().st_size // 1024} KB)")
        else:
            st.error("grainger.pdf not found in project root.")

    else:
        uploaded = st.file_uploader("Upload PDF", type=["pdf"])
        if uploaded is not None:
            save_path = UPLOADS_DIR / uploaded.name
            save_path.write_bytes(uploaded.read())
            pdf_path = save_path
            st.success(f"{uploaded.name}  ({save_path.stat().st_size // 1024} KB)")

    st.divider()
    st.header("Run settings")

    use_ref = st.checkbox(
        "Use grainger.json reference plan",
        value=True,
        help="Provides field names to the LLM. Uncheck for autonomous discovery on unknown PDFs.",
    )

    reuse_plan = st.checkbox(
        "Reuse existing plan (skip LLM)",
        value=False,
        help="Reuse the combined_plan.json already on disk for this PDF.",
    )
    if pdf_path is not None:
        reuse_plan = reuse_plan and combined_plan_path_for(pdf_path).exists()

    chunk_size = st.slider("Record chunk size (pages)", 5, 20, 10)

    run_btn = st.button(
        "Run extraction",
        type="primary",
        use_container_width=True,
        disabled=pdf_path is None,
    )

# ---------------------------------------------------------------------------
# Run chunkedplus
# ---------------------------------------------------------------------------
if run_btn and pdf_path is not None:
    out_dir = out_dir_for(pdf_path)
    cmd = [
        sys.executable, str(CHUNKEDPLUS),
        "--pdf", str(pdf_path),
        "--out-dir", str(out_dir),
        "--record-chunk-size", str(chunk_size),
    ]
    if use_ref and DEFAULT_REF.exists():
        cmd += ["--ref-plan", str(DEFAULT_REF)]
    if reuse_plan:
        cmd.append("--skip-llm")

    st.info(f"Running chunkedplus.py on **{pdf_path.name}** — this may take 1-2 minutes...")
    log_box = st.empty()
    lines: list[str] = []

    with st.spinner("Extracting..."):
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout
        for line in proc.stdout:
            lines.append(line.rstrip())
            log_box.code("\n".join(lines[-60:]), language=None)
        proc.wait()

    if proc.returncode not in (0, 1):
        st.error(f"chunkedplus.py exited with code {proc.returncode}")
    else:
        st.success("Extraction complete!")
        log_box.code("\n".join(lines), language=None)

# ---------------------------------------------------------------------------
# Load & display results
# ---------------------------------------------------------------------------
if pdf_path is None:
    st.info("Select or upload a PDF in the sidebar.")
    st.stop()

data = load_json(extraction_path_for(pdf_path))

if data is None:
    mtime_str = ""
    ext = extraction_path_for(pdf_path)
    st.info(
        f"No extraction results for **{pdf_path.name}** yet. "
        "Press **Run extraction** in the sidebar."
    )
    st.stop()

fields  = data.get("fields") or {}
records = data.get("records") or []

ext_path = extraction_path_for(pdf_path)
mtime = ext_path.stat().st_mtime
st.caption(
    f"Results for **{pdf_path.name}** — last run "
    f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime))}"
)

# ── Tabs ────────────────────────────────────────────────────────────────────
tab_header, tab_records, tab_invoice, tab_lines, tab_compare = st.tabs([
    "Header", "PO Records", "Invoice Rows", "Line Items", "Comparison"
])

# ---------------------------------------------------------------------------
# Tab 1 — Header fields
# ---------------------------------------------------------------------------
with tab_header:
    st.subheader("Summary / Header Fields")

    if not fields:
        st.warning("No header fields extracted.")
    else:
        col_a, col_b = st.columns(2)
        field_list = list(fields.items())
        mid = (len(field_list) + 1) // 2
        for i, (k, v) in enumerate(field_list):
            col = col_a if i < mid else col_b
            col.metric(k.replace("_", " ").title(), v if v else "—")

# ---------------------------------------------------------------------------
# Tab 2 — PO Records overview
# ---------------------------------------------------------------------------
with tab_records:
    st.subheader(f"Records  ({len(records)} found)")

    if not records:
        st.warning("No records extracted.")
    else:
        import pandas as pd

        # Build a generic flat table from scalar fields in each record
        all_keys: list[str] = []
        seen_keys: set[str] = set()
        for rec in records:
            for k, v in rec.items():
                if k not in seen_keys and not isinstance(v, (list, dict)):
                    all_keys.append(k)
                    seen_keys.add(k)

        # Also capture list-typed scalar fields (collect_all fields) as their first value
        list_scalar_keys: list[str] = []
        seen_lk: set[str] = set()
        for rec in records:
            for k, v in rec.items():
                if k not in seen_lk and isinstance(v, list) and v and not isinstance(v[0], dict):
                    list_scalar_keys.append(k)
                    seen_lk.add(k)

        rows = []
        for rec in records:
            row: dict = {}
            for k in all_keys:
                row[k] = rec.get(k, "")
            for k in list_scalar_keys:
                val = rec.get(k)
                row[k] = _flat(_first(val)) if val else ""
            # subtable counts
            for k, v in rec.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    row[f"{k} (count)"] = len(v)
            rows.append(row)

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Drill-down
        st.divider()
        st.markdown("**Drill into a record:**")
        id_key = next((k for k in all_keys if "number" in k or "id" in k or "po" in k.lower()), None)
        labels = [str(rec.get(id_key, f"#{i}")) for i, rec in enumerate(records)]
        selected_label = st.selectbox("Select record", labels, label_visibility="collapsed")
        idx = labels.index(selected_label)
        selected_rec = records[idx]

        with st.expander(f"Record: {selected_label}", expanded=True):
            c1, c2 = st.columns(2)
            items = list(selected_rec.items())
            for j, (k, v) in enumerate(items):
                if isinstance(v, (list, dict)):
                    continue
                (c1 if j % 2 == 0 else c2).metric(k.replace("_", " ").title(), str(v) if v else "—")
            for k, v in selected_rec.items():
                if isinstance(v, list) and v and isinstance(v[0], list):
                    st.markdown(f"**{k}:** {_flat(v)}")

# ---------------------------------------------------------------------------
# Tab 3 — Invoice rows (or any nested subtable named "invoice_rows")
# ---------------------------------------------------------------------------
with tab_invoice:
    # Find which subtable key to use
    sub_keys = set()
    for rec in records:
        for k, v in rec.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                sub_keys.add(k)

    invoice_key = next((k for k in sub_keys if "invoice" in k.lower()), None)
    if invoice_key is None and sub_keys:
        invoice_key = sorted(sub_keys)[0]  # fallback: first subtable

    if invoice_key:
        st.subheader(f"Subtable: {invoice_key}")
        import pandas as pd

        inv_rows = []
        for rec in records:
            id_val = str(rec.get(id_key, "")) if id_key else ""
            for row in (rec.get(invoice_key) or []):
                inv_rows.append({"record_id": id_val, **row})

        if not inv_rows:
            st.warning(f"No rows in '{invoice_key}'.")
        else:
            df_inv = pd.DataFrame(inv_rows)
            st.caption(f"{len(df_inv)} rows across {len(records)} records")
            st.dataframe(df_inv, use_container_width=True, hide_index=True)

            if id_key:
                po_filter = st.multiselect(
                    "Filter by record ID", options=sorted({r["record_id"] for r in inv_rows})
                )
                if po_filter:
                    st.dataframe(
                        df_inv[df_inv["record_id"].isin(po_filter)],
                        use_container_width=True, hide_index=True,
                    )
    else:
        st.info("No nested subtables found in the extracted records.")

# ---------------------------------------------------------------------------
# Tab 4 — Line items (or second subtable)
# ---------------------------------------------------------------------------
with tab_lines:
    line_key = next(
        (k for k in sub_keys if "line" in k.lower() or "item" in k.lower()), None
    )
    if line_key is None and len(sub_keys) > 1:
        remaining = sorted(sub_keys - {invoice_key}) if invoice_key else sorted(sub_keys)
        line_key = remaining[0] if remaining else None

    if line_key:
        st.subheader(f"Subtable: {line_key}")
        import pandas as pd

        line_rows = []
        for rec in records:
            id_val = str(rec.get(id_key, "")) if id_key else ""
            for row in (rec.get(line_key) or []):
                line_rows.append({"record_id": id_val, **row})

        if not line_rows:
            st.warning(f"No rows in '{line_key}'.")
        else:
            df_lines = pd.DataFrame(line_rows)
            st.caption(f"{len(df_lines)} rows across {len(records)} records")

            # Search
            search = st.text_input("Search any column", "")
            if search:
                mask = df_lines.apply(
                    lambda col: col.astype(str).str.contains(search, case=False, na=False)
                ).any(axis=1)
                df_lines = df_lines[mask]
                st.caption(f"{len(df_lines)} matching rows")

            st.dataframe(df_lines, use_container_width=True, hide_index=True)
    elif invoice_key:
        st.info(
            f"Only one subtable found ('{invoice_key}'). "
            "It is shown in the Invoice Rows tab."
        )
    else:
        st.info("No line-item subtables found in extracted records.")

# ---------------------------------------------------------------------------
# Tab 5 — Comparison
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("Comparison vs reference")

    comp_text = ""
    comp_p = comparison_path_for(pdf_path)
    if comp_p.exists():
        comp_text = comp_p.read_text(encoding="utf-8")

    if comp_text:
        st.code(comp_text, language=None)
    else:
        st.info(
            "No comparison available. This is normal for PDFs without a reference result file. "
            "Run extraction with **grainger.pdf** to see a reference comparison."
        )

    if records:
        st.divider()
        ref_path = ROOT / "result_grainger.json"
        if ref_path.exists() and pdf_path == DEFAULT_PDF:
            import pandas as pd
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
            ref_records = ref.get("records") or []
            cols = st.columns(4)
            cols[0].metric("Ref PO blocks", len(ref_records))
            cols[1].metric("Extracted PO blocks", len(records),
                           delta=len(records) - len(ref_records))

            def count_sub(recs, key):
                return sum(len(r.get(key) or []) for r in recs)

            if invoice_key:
                cols[2].metric(
                    f"Ref {invoice_key}",
                    count_sub(ref_records, invoice_key),
                )
                cols[3].metric(
                    f"Ext {invoice_key}",
                    count_sub(records, invoice_key),
                    delta=count_sub(records, invoice_key) - count_sub(ref_records, invoice_key),
                )
