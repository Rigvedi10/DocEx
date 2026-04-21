"""
display_app.py — Full extraction viewer.

Upload any document → see all extracted fields, records, blocks, and line items.

Run:  streamlit run intelligent_v1/display_app.py
"""

import io, os, sys, tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intelligent_v1.general_pipeline.orchestrator import run_up_to_stage

st.set_page_config(page_title="Field Extractor", layout="wide", page_icon="📄")
st.title("📄 Document Field Extractor")

uploaded = st.file_uploader("Upload a document",
    type=["pdf", "csv", "tsv", "xlsx", "xls", "png", "jpg", "tiff", "txt"])

if not uploaded:
    st.info("Upload a document to see all extracted fields and records.")
    st.stop()

tmp_dir = tempfile.mkdtemp()
tmp_path = os.path.join(tmp_dir, uploaded.name)
with open(tmp_path, "wb") as f:
    f.write(uploaded.getvalue())

with st.spinner("Extracting..."):
    data = run_up_to_stage("layout", tmp_path)
    result = data.get("_result", {})
    fields = result.get("fields", {})
    records = result.get("records", [])
    fs = data.get("_fields_schema", {})

try:
    os.unlink(tmp_path)
except OSError:
    pass

# Count total values across all records
total_record_values = 0
if isinstance(records, list):
    for rec in records:
        if isinstance(rec, dict):
            for k, v in rec.items():
                if isinstance(v, list):
                    total_record_values += sum(len(row) for row in v if isinstance(row, dict))
                elif k != "block_id":
                    total_record_values += 1
elif isinstance(records, dict):
    for rows in records.values():
        total_record_values += sum(len(r) for r in rows if isinstance(r, dict))

m1, m2, m3 = st.columns(3)
with m1: st.metric("Header Fields", len(fields))
with m2: st.metric("Record Blocks", len(records) if isinstance(records, list) else sum(len(v) for v in records.values()))
with m3: st.metric("Total Record Values", total_record_values)

doc_col, data_col = st.columns([1, 1])

# ── Left: document preview ────────────────────────────────────────────────────

with doc_col:
    st.subheader("📄 Document")
    if uploaded.name.lower().endswith(".pdf"):
        try:
            import pdfplumber
            uploaded.seek(0)
            pdf = pdfplumber.open(io.BytesIO(uploaded.read()))
            for pi, pg in enumerate(pdf.pages[:3]):
                img = pg.to_image(resolution=120)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                st.image(buf.getvalue(), caption=f"Page {pi+1}", use_container_width=True)
            if len(pdf.pages) > 3:
                st.caption(f"... and {len(pdf.pages) - 3} more pages")
            pdf.close()
        except Exception as e:
            st.warning(str(e))
    else:
        uploaded.seek(0)
        st.code(uploaded.read().decode("utf-8", errors="replace")[:3000], language=None)

# ── Right: all extracted data ─────────────────────────────────────────────────

with data_col:
    tabs = st.tabs(["Header Fields", "Records / Blocks", "Raw JSON"])

    # Tab 1: Header fields
    with tabs[0]:
        st.subheader(f"Header Fields ({len(fields)})")
        for k, v in sorted(fields.items()):
            conf = fs.get(k, {}).get("confidence", 0)
            color = "#28a745" if conf >= 0.85 else ("#ffc107" if conf >= 0.6 else "#dc3545")
            st.markdown(
                f"**{k}** = `{str(v)[:80]}` "
                f"<span style='color:{color};font-weight:bold'>{conf:.0%}</span>",
                unsafe_allow_html=True)

    # Tab 2: Records (blocks, line items, sections)
    with tabs[1]:
        if isinstance(records, list) and records:
            # Check if block-repeat (has block_id)
            if isinstance(records[0], dict) and "block_id" in records[0]:
                st.subheader(f"Block-Repeat: {len(records)} blocks")
                for bi, rec in enumerate(records):
                    bid = rec.get("block_id", f"#{bi+1}")
                    # Count items in this block
                    n_items = 0
                    section_names = []
                    for k, v in rec.items():
                        if isinstance(v, list):
                            n_items += len(v)
                            section_names.append(f"{k}({len(v)})")
                    totals = {k: v for k, v in rec.items()
                              if not isinstance(v, list) and k != "block_id"}

                    with st.expander(f"Block **{bid}** — {' + '.join(section_names)} — "
                                     f"{len(totals)} totals", expanded=False):
                        # Show totals
                        if totals:
                            st.markdown("**Totals:**")
                            for k, v in totals.items():
                                st.markdown(f"- `{k}` = `{v}`")

                        # Show each section as a table
                        for k, v in rec.items():
                            if isinstance(v, list) and v:
                                st.markdown(f"**{k}** ({len(v)} rows)")
                                if isinstance(v[0], dict):
                                    st.dataframe(pd.DataFrame(v),
                                                 use_container_width=True,
                                                 hide_index=True,
                                                 height=min(35 * len(v) + 38, 300))
                                else:
                                    for item in v[:10]:
                                        st.markdown(f"- `{item}`")

            # Flat sections (line_items)
            elif isinstance(records[0], dict) and "line_items" in records[0]:
                st.subheader(f"Sections: {len(records)}")
                for sec in records:
                    name = sec.get("section", "#")
                    items = sec.get("line_items", [])
                    st.markdown(f"**Section {name}** — {len(items)} items")
                    if items:
                        st.dataframe(pd.DataFrame(items),
                                     use_container_width=True, hide_index=True,
                                     height=min(35 * len(items) + 38, 400))

            # Flat row list (CSV)
            else:
                st.subheader(f"Rows: {len(records)}")
                st.dataframe(pd.DataFrame(records),
                             use_container_width=True, hide_index=True, height=400)

        elif isinstance(records, dict):
            # Excel multi-sheet
            for sheet, rows in records.items():
                st.subheader(f"Sheet: {sheet} ({len(rows)} rows)")
                if rows:
                    st.dataframe(pd.DataFrame(rows),
                                 use_container_width=True, hide_index=True, height=300)
        else:
            st.info("No records extracted")

    # Tab 3: Raw JSON
    with tabs[2]:
        st.json({k: v for k, v in result.items() if not k.startswith("_")})
