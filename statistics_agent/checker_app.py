"""
checker_app.py -- Streamlit dashboard for invoice extraction accuracy.

Shows results from the combined pipeline (algorithm + LLM).

Launch:
    cd Final_pdf_planer/Final_pdf_planer
    streamlit run statistics_agent/checker_app.py
"""

import json, re, subprocess, sys
from pathlib import Path

import streamlit as st
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
DATASET_DIR = SCRIPT_DIR / "REALISTIC_SUPPLIER_INVOICE_DATASET"
RESULTS_PATH = SCRIPT_DIR / "checker_results.json"
GT_KEYS = ["invoice_number", "po_number", "vendor", "customer",
           "date", "subtotal", "tax", "shipping", "total"]

st.set_page_config(page_title="Invoice Extraction Checker", layout="wide")

# ── helpers ──────────────────────────────────────────────────────────────────

def run_checker():
    with st.spinner("Running combined pipeline on all invoices (this takes ~2 min)..."):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "checker.py"),
             "--dataset", str(DATASET_DIR),
             "--output", str(RESULTS_PATH)],
            capture_output=True, text=True, cwd=str(SCRIPT_DIR.parent),
            timeout=600)
        if proc.returncode != 0:
            st.error(f"checker.py failed:\n```\n{proc.stderr[-800:]}\n```")
            return None
    return _load()

def _load():
    if not RESULTS_PATH.exists():
        return None
    return json.loads(RESULTS_PATH.read_text())

# ── sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Invoice Checker")
    st.caption("Combined Pipeline: Algorithm + LLM")

    if st.button("Re-run Extraction", type="primary"):
        run_checker()
        st.rerun()

    data = _load()
    if data is None:
        st.warning("No results yet. Click **Re-run Extraction** or run:\n\n"
                    "`python statistics_agent/checker.py`")
        st.stop()

    summary = data["summary"]
    results = data["results"]

    st.metric("Overall Accuracy", f"{summary['overall_accuracy']}%")
    st.caption(f"{summary['total_matched']}/{summary['total_possible']} fields "
               f"across {summary['total_invoices']} invoices")

    st.divider()

    # Token usage
    tok = summary.get("tokens_total", {})
    if tok.get("total"):
        st.markdown("**LLM Token Usage**")
        st.caption(f"Model: `{summary.get('llm_model','?')}`")
        st.caption(f"Calls: {tok['calls']}  |  Tokens: {tok['total']:,}")
        st.caption(f"Prompt: {tok['prompt']:,}  |  Completion: {tok['completion']:,}")
    else:
        st.caption("Pipeline: algorithm-only (no LLM)")

    st.caption(f"Time: {summary['elapsed_seconds']}s")

    st.divider()
    view = st.radio("View", ["Dashboard", "Per-Invoice Detail",
                              "Field Heatmap", "Scan Comparison"])

# ══════════════════════════════════════════════════════════════════════════════
#  Dashboard
# ══════════════════════════════════════════════════════════════════════════════

if view == "Dashboard":
    st.header("Extraction Accuracy Dashboard")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Invoices", summary["total_invoices"])
    c2.metric("Accuracy", f"{summary['overall_accuracy']}%")
    n_perfect = sum(1 for r in results if r["accuracy_pct"] == 100)
    c3.metric("Perfect (9/9)", f"{n_perfect}/{summary['total_invoices']}")
    n_err = sum(1 for r in results if r.get("error"))
    c4.metric("Errors", n_err)

    # Token stats row
    if tok.get("total"):
        t1, t2, t3 = st.columns(3)
        t1.metric("LLM Calls", tok["calls"])
        t2.metric("Total Tokens", f"{tok['total']:,}")
        avg = tok['total'] // max(summary['total_invoices'], 1)
        t3.metric("Avg Tokens/Invoice", f"{avg:,}")

    st.divider()

    # Per-field accuracy
    st.subheader("Accuracy by Field")
    pf = summary["per_field"]
    field_df = pd.DataFrame([
        {"Field": k, "Accuracy %": pf[k]["pct"],
         "Matched": pf[k]["matched"], "Total": pf[k]["total"]}
        for k in GT_KEYS])
    st.bar_chart(field_df.set_index("Field")["Accuracy %"],
                 height=350, color="#4CAF50")
    st.dataframe(field_df, use_container_width=True, hide_index=True)

    st.divider()

    # Per-invoice table (sortable)
    st.subheader("All Invoices")
    inv_df = pd.DataFrame([{
        "Invoice": r["file"],
        "Accuracy": f"{r['accuracy_pct']}%",
        "Matched": f"{r['fields_matched']}/{r['fields_total']}",
        "LLM Calls": r.get("token_info", {}).get("calls", 0),
        "Tokens": r.get("token_info", {}).get("total", 0),
        "Phases": r.get("token_info", {}).get("phases", ""),
        "Error": r.get("error") or "",
    } for r in results])
    st.dataframe(inv_df, use_container_width=True, hide_index=True, height=500)


# ══════════════════════════════════════════════════════════════════════════════
#  Per-Invoice Detail
# ══════════════════════════════════════════════════════════════════════════════

elif view == "Per-Invoice Detail":
    st.header("Per-Invoice Field Comparison")

    inv_options = [f"{r['file']}  ({r['accuracy_pct']}%)" for r in results]
    selected = st.selectbox("Select Invoice", inv_options)
    idx = inv_options.index(selected)
    r = results[idx]

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{r['accuracy_pct']}%")
    c2.metric("Fields", f"{r['fields_matched']}/{r['fields_total']}")
    ti = r.get("token_info", {})
    c3.metric("LLM Tokens", ti.get("total", 0))

    if r.get("error"):
        st.error(f"Error: {r['error']}")

    st.caption(f"Pipeline phases: `{ti.get('phases','?')}`  |  "
               f"Audit complete: {ti.get('audit_complete','?')}  |  "
               f"Issues found: {ti.get('audit_issues', '?')}")

    # Comparison table
    rows = []
    for gk in GT_KEYS:
        d = r["field_details"].get(gk, {})
        rows.append({
            "Field": gk,
            "Expected (GT)": d.get("expected", ""),
            "Extracted": d.get("got") or "",
            "Match": "Yes" if d.get("match") else "No",
        })
    df = pd.DataFrame(rows)

    def _color(val):
        if val == "Yes":
            return "background-color: #c8e6c9; color: #2e7d32"
        if val == "No":
            return "background-color: #ffcdd2; color: #c62828"
        return ""

    st.dataframe(df.style.map(_color, subset=["Match"]),
                 use_container_width=True, hide_index=True, height=400)

    with st.expander("All Extracted Fields (raw)"):
        st.json(r["extracted_fields"])


# ══════════════════════════════════════════════════════════════════════════════
#  Field Heatmap
# ══════════════════════════════════════════════════════════════════════════════

elif view == "Field Heatmap":
    st.header("Field Extraction Heatmap")
    st.caption("Green = matched, Red = missed. Rows = invoices, Columns = GT fields.")

    matrix, labels = [], []
    for r in results:
        matrix.append([1 if r["field_details"].get(gk, {}).get("match") else 0
                       for gk in GT_KEYS])
        labels.append(r["file"])

    hm = pd.DataFrame(matrix, columns=GT_KEYS, index=labels)

    def _hm_color(val):
        return ("background-color: #4CAF50; color: white" if val == 1
                else "background-color: #f44336; color: white")

    st.dataframe(hm.style.map(_hm_color),
                 use_container_width=True, height=600)

    st.subheader("Column Totals")
    totals = hm.sum()
    st.dataframe(pd.DataFrame({
        "Field": GT_KEYS,
        "Matched": [int(totals[k]) for k in GT_KEYS],
        "Total": [len(results)] * len(GT_KEYS),
        "Accuracy %": [round(100 * totals[k] / len(results), 1) for k in GT_KEYS],
    }), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Scan Comparison
# ══════════════════════════════════════════════════════════════════════════════

elif view == "Scan Comparison":
    st.header("Invoice Scan vs Combined Extraction")

    inv_options = [f"{r['file']}  ({r['accuracy_pct']}%)" for r in results]
    selected = st.selectbox("Select Invoice", inv_options)
    idx = inv_options.index(selected)
    r = results[idx]

    col_scan, col_extract = st.columns([1, 1])

    with col_scan:
        st.subheader("Invoice Scan (Ground Truth)")
        scan_path = DATASET_DIR / r["scan"]
        if scan_path.exists():
            st.image(str(scan_path), use_container_width=True)
        else:
            st.warning(f"Scan not found: {r['scan']}")

    with col_extract:
        st.subheader(f"Extraction ({r['accuracy_pct']}%)")
        ti = r.get("token_info", {})
        st.caption(f"Pipeline: `{ti.get('phases','?')}`  |  "
                   f"LLM calls: {ti.get('calls',0)}  |  "
                   f"Tokens: {ti.get('total',0)}")

        for gk in GT_KEYS:
            d = r["field_details"].get(gk, {})
            expected = d.get("expected", "")
            got = d.get("got")
            match = d.get("match", False)
            display = got if got else "(not extracted)"

            if match:
                st.success(f"**{gk}**: {display}")
            else:
                st.error(f"**{gk}**: {display}  \nExpected: {expected}")

        st.divider()
        st.caption(f"Records: {r['n_records']}")
        with st.expander("Raw extracted fields"):
            st.json(r["extracted_fields"])
