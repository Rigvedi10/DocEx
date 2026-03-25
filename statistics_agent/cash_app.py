"""
cash_app.py -- Page-by-page visualisation of combined.py extraction
on Cash 10.31.25.pdf.

Launch:
    streamlit run statistics_agent/cash_app.py
"""

import json, sys, io, os, tempfile
from collections import defaultdict
from pathlib import Path

import pdfplumber
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "Cash 10.31.25.pdf"
RESULTS_DIR = Path(__file__).resolve().parent / "final_output" / "cash_results"
EXTRACTION_PATH = RESULTS_DIR / "extraction.json"

st.set_page_config(page_title="Cash 10.31.25 - Extraction Viewer", layout="wide")

# ═══════════════════════════════════════════════════════════════════════════════
#  Load / run extraction
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Loading extraction results...")
def load_extraction():
    if EXTRACTION_PATH.exists():
        return json.loads(EXTRACTION_PATH.read_text(encoding="utf-8",
                                                     errors="replace"))
    return None

@st.cache_data(show_spinner="Tokenising PDF...")
def load_tokens():
    sys.path.insert(0, str(Path(__file__).parent))
    from checker import pdf_to_tokens
    return pdf_to_tokens(str(PDF_PATH))

@st.cache_data(show_spinner="Rendering page image...")
def render_page(page_num: int) -> bytes:
    pdf = pdfplumber.open(str(PDF_PATH))
    img = pdf.pages[page_num].to_image(resolution=120)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    pdf.close()
    return buf.getvalue()

def page_text_lines(td, page_idx):
    pg = td["pages"][page_idx]
    rows = defaultdict(list)
    for w, b in zip(pg["words"], pg["boxes"]):
        rows[(b[1] // 12) * 12].append((b[0], w))
    return [" ".join(w for _, w in sorted(rows[y])) for y in sorted(rows)]

def page_label(td, pi):
    lines = page_text_lines(td, pi)
    for l in lines:
        if len(l.strip()) > 4:
            return l.strip()[:50]
    return "(empty page)"


def run_pipeline():
    """Run the combined pipeline from scratch."""
    sys.path.insert(0, str(Path(__file__).parent))
    from checker import pdf_to_tokens
    from combined import run_combined
    os.makedirs(str(RESULTS_DIR), exist_ok=True)
    td = pdf_to_tokens(str(PDF_PATH))
    tp = str(RESULTS_DIR / "tokens.json")
    with open(tp, "w", encoding="utf-8") as f:
        json.dump(td, f, ensure_ascii=True)
    result = run_combined(tp, str(RESULTS_DIR))
    with open(str(EXTRACTION_PATH), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=True)
    return result

# ═══════════════════════════════════════════════════════════════════════════════
#  Map extraction sections back to pages
# ═══════════════════════════════════════════════════════════════════════════════

def map_fields_to_pages(fields: dict, td: dict) -> dict[int, dict]:
    """For each field, find which page its value appears on."""
    page_map: dict[int, dict] = defaultdict(dict)
    for pi, pg in enumerate(td["pages"]):
        words_upper = " ".join(pg["words"]).upper()
        for k, v in fields.items():
            norm = str(v).strip().upper()[:30]
            if norm and len(norm) >= 2 and norm in words_upper:
                page_map[pi][k] = v
    return dict(page_map)

def map_records_to_pages(records: list, td: dict) -> dict[int, list]:
    """For each record section, find the best-matching page."""
    page_map: dict[int, list] = defaultdict(list)
    for si, sec in enumerate(records):
        items = []
        if isinstance(sec, dict) and "line_items" in sec:
            items = sec["line_items"]
        if not items:
            continue
        # Use the first item's values to locate the page
        first = items[0]
        vals = [str(v).upper()[:20] for v in first.values() if v]
        best_page, best_score = 0, 0
        for pi, pg in enumerate(td["pages"]):
            words_up = " ".join(pg["words"]).upper()
            score = sum(1 for v in vals if v in words_up)
            if score > best_score:
                best_score, best_page = score, pi
        page_map[best_page].append({"section_idx": si, "section": sec,
                                     "n_items": len(items)})
    return dict(page_map)

# ═══════════════════════════════════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════════════════════════════════

extraction = load_extraction()
td = load_tokens()
n_pages = len(td["pages"])

if extraction is None:
    st.warning("No extraction results found. Running combined pipeline...")
    with st.spinner("Running combined.py (this takes ~30s)..."):
        extraction = run_pipeline()
    st.rerun()

fields = extraction.get("fields", {})
records = extraction.get("records", [])
field_pages = map_fields_to_pages(fields, td)
record_pages = map_records_to_pages(records, td)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Cash 10.31.25.pdf")
    st.caption(f"{n_pages} pages | {len(fields)} fields | "
               f"{len(records)} record sections")

    if st.button("Re-run Pipeline"):
        with st.spinner("Running..."):
            extraction = run_pipeline()
        st.cache_data.clear()
        st.rerun()

    st.divider()

    # Page selector with labels
    labels = [f"Page {i+1}: {page_label(td, i)}" for i in range(n_pages)]
    page_choice = st.selectbox("Go to page", labels, index=0)
    page_idx = labels.index(page_choice)

    st.divider()

    # Quick-nav to pages that have data
    st.markdown("**Pages with extracted data:**")
    data_pages = sorted(set(list(field_pages.keys()) + list(record_pages.keys())))
    for dp in data_pages:
        lbl = page_label(td, dp)
        n_f = len(field_pages.get(dp, {}))
        n_r = sum(s["n_items"] for s in record_pages.get(dp, []))
        tag = ""
        if n_f: tag += f"{n_f}F "
        if n_r: tag += f"{n_r}R"
        if st.button(f"p{dp+1}: {lbl[:25]}  ({tag.strip()})", key=f"nav_{dp}"):
            page_idx = dp
            st.rerun()

# ── Main area ────────────────────────────────────────────────────────────────
st.header(f"Page {page_idx + 1} of {n_pages}")
st.caption(page_label(td, page_idx))

col_img, col_data = st.columns([3, 2])

with col_img:
    img_bytes = render_page(page_idx)
    st.image(img_bytes, use_container_width=True,
             caption=f"Page {page_idx + 1}")

with col_data:
    # Fields found on this page
    pf = field_pages.get(page_idx, {})
    if pf:
        st.subheader(f"Fields ({len(pf)})")
        for k, v in pf.items():
            st.markdown(f"**{k}**: `{str(v)[:80]}`")
    else:
        st.info("No header fields on this page.")

    # Records found on this page
    pr = record_pages.get(page_idx, [])
    if pr:
        st.subheader(f"Records")
        for sec_info in pr:
            si = sec_info["section_idx"]
            sec = sec_info["section"]
            items = sec.get("line_items", [])
            n = len(items)
            label = sec.get("section", f"#{si+1}")
            st.markdown(f"**Section {label}** -- {n} line item(s)")

            if items:
                # Show as a DataFrame
                df = pd.DataFrame(items)
                # Truncate long values for display
                for c in df.columns:
                    df[c] = df[c].astype(str).str[:40]
                st.dataframe(df, use_container_width=True,
                             hide_index=True, height=min(35 * n + 38, 400))
    else:
        st.info("No record tables on this page.")

# ── Raw text expander ────────────────────────────────────────────────────────
with st.expander("Raw page text"):
    lines = page_text_lines(td, page_idx)
    if lines:
        st.code("\n".join(lines), language=None)
    else:
        st.caption("(empty page)")

# ── Page navigation ──────────────────────────────────────────────────────────
col_prev, col_info, col_next = st.columns([1, 2, 1])
with col_prev:
    if page_idx > 0:
        if st.button("< Previous Page"):
            st.session_state["page_idx"] = page_idx - 1
            st.rerun()
with col_next:
    if page_idx < n_pages - 1:
        if st.button("Next Page >"):
            st.session_state["page_idx"] = page_idx + 1
            st.rerun()
with col_info:
    st.caption(f"Page {page_idx + 1} / {n_pages}")

# ── Full extraction summary at bottom ────────────────────────────────────────
st.divider()
with st.expander("Full extraction summary (all pages)"):
    tab_f, tab_r = st.tabs(["All Fields", "All Record Sections"])
    with tab_f:
        fdf = pd.DataFrame([{"Field": k, "Value": str(v)[:80]}
                             for k, v in sorted(fields.items())])
        st.dataframe(fdf, use_container_width=True, hide_index=True, height=500)
    with tab_r:
        for si, sec in enumerate(records):
            items = sec.get("line_items", []) if isinstance(sec, dict) else []
            label = sec.get("section", f"#{si+1}") if isinstance(sec, dict) else f"#{si+1}"
            st.markdown(f"**Section {label}** -- {len(items)} items")
            if items:
                df = pd.DataFrame(items)
                for c in df.columns:
                    df[c] = df[c].astype(str).str[:50]
                st.dataframe(df, use_container_width=True, hide_index=True,
                             height=min(35 * len(items) + 38, 300))
