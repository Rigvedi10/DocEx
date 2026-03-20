"""
statistics_agent/final_output/streamlit_app_two.py

Full pipeline for invoice_13.pdf (or any uploaded PDF):

  Step 1 - normalize_pdf.py   -> tokens.json
  Step 2 - chunkedplus.py     -> combined_plan.json  (LLM + 5-strategy verification)
  Step 3 - orchestrator.py    -> orchestrated_extraction.json  (coverage loop)

Results are displayed across Header / Records / Invoice Rows / Line Items tabs.

Run:
    cd c:/Users/anees/Desktop/Final_pdf_planer
    streamlit run statistics_agent/final_output/streamlit_app_two.py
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
ROOT         = Path(__file__).resolve().parent.parent.parent
NORMALIZE_PY = ROOT / "normalize_pdf.py"
CHUNKEDPLUS  = Path(__file__).resolve().parent / "chunkedplus.py"
ORCHESTRATOR = ROOT / "orchestrator.py"
EXTRACT_PY   = ROOT / "extract.py"
UPLOADS_DIR  = Path(__file__).resolve().parent / "uploads"
DEFAULT_PDF  = ROOT / "invoice_13.pdf"
GRAINGER_REF = ROOT / "template" / "grainger.json"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Orchestrator env defaults (from .env / environment)
import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GROQ_API_KEY  = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY", "")
GROQ_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL     = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")


# ---------------------------------------------------------------------------
# Per-document paths
# ---------------------------------------------------------------------------

def doc_out_dir(pdf_path: Path) -> Path:
    stem = pdf_path.stem.replace(" ", "_").replace(".", "_")
    return Path(__file__).resolve().parent / f"results_{stem}"


def tokens_path_for(pdf_path: Path) -> Path:
    stem = pdf_path.stem.replace(" ", "_").replace(".", "_")
    return doc_out_dir(pdf_path) / f"{stem}_tokens" / "tokens.json"


def combined_plan_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "combined_plan.json"


def chunked_extraction_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "extraction.json"


def orchestrated_extraction_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "orchestrated_extraction.json"


def coverage_report_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "coverage_report.json"


def stages_dir_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "stages"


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


def load_json(path: Path) -> dict | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def stream_subprocess(cmd: list[str], log_box, cwd: str | None = None) -> int:
    """Run cmd, stream stdout/stderr into log_box, return exit code."""
    lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        cwd=cwd or str(ROOT),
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
    log_box.code("\n".join(lines), language=None)
    return proc.returncode


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Invoice Extractor",
    page_icon=":receipt:",
    layout="wide",
)

st.title("Invoice PDF Extractor")
st.caption(
    "Pipeline: **normalize_pdf** -> **chunkedplus** (LLM + 5-strategy) -> **orchestrator** (coverage loop)"
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Document")

    source = st.radio(
        "PDF source",
        ["Use invoice_13.pdf (default)", "Upload a PDF"],
        horizontal=False,
    )

    pdf_path: Path | None = None

    if source == "Use invoice_13.pdf (default)":
        if DEFAULT_PDF.exists():
            pdf_path = DEFAULT_PDF
            st.success(f"invoice_13.pdf  ({DEFAULT_PDF.stat().st_size // 1024} KB)")
        else:
            st.error("invoice_13.pdf not found in project root.")
    else:
        uploaded = st.file_uploader("Upload PDF", type=["pdf"])
        if uploaded is not None:
            save_path = UPLOADS_DIR / uploaded.name
            save_path.write_bytes(uploaded.read())
            pdf_path = save_path
            st.success(f"{uploaded.name}  ({save_path.stat().st_size // 1024} KB)")

    st.divider()
    st.header("Pipeline settings")

    use_ref = st.checkbox(
        "Use grainger.json reference plan",
        value=DEFAULT_PDF.stem == "invoice_13",
        help="Tells the LLM which fields to look for. "
             "On for Grainger-format invoices, off for unknown PDFs.",
    )

    chunk_size = st.slider("Record chunk size (pages)", 5, 20, 10)

    st.markdown("**Orchestrator**")
    max_rounds = st.slider("Max orchestrator rounds", 1, 6, 3)
    min_coverage = st.slider("Min coverage threshold", 0.5, 1.0, 0.8, step=0.05)

    st.divider()
    st.header("Steps to run")
    run_normalize  = st.checkbox("Step 1 — normalize PDF", value=True)
    run_chunkedplus = st.checkbox("Step 2 — chunkedplus (LLM plan)", value=True)
    run_orchestrate = st.checkbox("Step 3 — orchestrator", value=True)

    run_btn = st.button(
        "Run pipeline",
        type="primary",
        use_container_width=True,
        disabled=pdf_path is None,
    )

# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------
if run_btn and pdf_path is not None:
    out_dir = doc_out_dir(pdf_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages_dir_for(pdf_path).mkdir(parents=True, exist_ok=True)

    # ── Step 1: normalize_pdf ────────────────────────────────────────────────
    if run_normalize:
        st.subheader("Step 1 — normalize_pdf.py")
        tok_dir = tokens_path_for(pdf_path).parent
        tok_dir.mkdir(parents=True, exist_ok=True)
        cmd1 = [
            sys.executable, str(NORMALIZE_PY),
            str(pdf_path),
            "--out_dir", str(tok_dir),
        ]
        log1 = st.empty()
        with st.spinner("Tokenizing PDF..."):
            rc1 = stream_subprocess(cmd1, log1)
        if rc1 != 0:
            st.error(f"normalize_pdf.py exited with code {rc1}")
            st.stop()
        elif not tokens_path_for(pdf_path).exists():
            st.error("tokens.json was not produced.")
            st.stop()
        else:
            tok = load_json(tokens_path_for(pdf_path))
            npages = len(tok.get("pages", [])) if tok else "?"
            nwords = sum(len(p.get("words", [])) for p in tok.get("pages", [])) if tok else "?"
            st.success(f"Tokens ready — {npages} pages, {nwords} words")

    # ── Step 2: chunkedplus ──────────────────────────────────────────────────
    if run_chunkedplus:
        st.subheader("Step 2 — chunkedplus.py (LLM + 5-strategy verification)")
        tokens_p = tokens_path_for(pdf_path)
        if not tokens_p.exists():
            st.error("tokens.json not found — run Step 1 first.")
            st.stop()

        cmd2 = [
            sys.executable, str(CHUNKEDPLUS),
            "--tokens", str(tokens_p),
            "--out-dir", str(out_dir),
            "--record-chunk-size", str(chunk_size),
        ]
        if use_ref and GRAINGER_REF.exists():
            cmd2 += ["--ref-plan", str(GRAINGER_REF)]

        log2 = st.empty()
        with st.spinner("Generating and verifying extraction plan..."):
            rc2 = stream_subprocess(cmd2, log2)
        if rc2 not in (0, 1):
            st.error(f"chunkedplus.py exited with code {rc2}")
            st.stop()
        elif not combined_plan_for(pdf_path).exists():
            st.error("combined_plan.json was not produced.")
            st.stop()
        else:
            plan = load_json(combined_plan_for(pdf_path))
            nlayouts = len(plan.get("layouts", [])) if plan else "?"
            st.success(f"Plan ready — {nlayouts} layouts")

    # ── Step 3: orchestrator ─────────────────────────────────────────────────
    if run_orchestrate:
        st.subheader("Step 3 — orchestrator.py (coverage loop)")
        plan_p   = combined_plan_for(pdf_path)
        tokens_p = tokens_path_for(pdf_path)

        if not plan_p.exists():
            st.error("combined_plan.json not found — run Step 2 first.")
            st.stop()
        if not tokens_p.exists():
            st.error("tokens.json not found — run Step 1 first.")
            st.stop()

        extractor_cmd = (
            f"{sys.executable} {EXTRACT_PY} --plan {{plan}} --tokens {{tokens}} --out {{out}}"
        )
        cmd3 = [
            sys.executable, str(ORCHESTRATOR),
            "--plan",           str(plan_p),
            "--tokens",         str(tokens_p),
            "--out",            str(orchestrated_extraction_for(pdf_path)),
            "--report-out",     str(coverage_report_for(pdf_path)),
            "--stages-dir",     str(stages_dir_for(pdf_path)),
            "--max-rounds",     str(max_rounds),
            "--min-coverage",   str(min_coverage),
            "--llm-provider",   "openai",
            "--llm-model",      LLM_MODEL,
            "--openai-api-key", GROQ_API_KEY,
            "--openai-base-url", GROQ_BASE_URL,
            "--extractor-cmd",  extractor_cmd,
        ]

        log3 = st.empty()
        with st.spinner("Running orchestrator coverage loop..."):
            rc3 = stream_subprocess(cmd3, log3)
        if rc3 not in (0, 1):
            st.error(f"orchestrator.py exited with code {rc3}")
            st.stop()
        elif not orchestrated_extraction_for(pdf_path).exists():
            st.warning("orchestrator did not produce output — showing chunkedplus result instead.")
        else:
            report = load_json(coverage_report_for(pdf_path))
            if report:
                covered = report.get("covered_fields", "?")
                total   = report.get("total_fields", "?")
                rounds  = report.get("rounds_run", "?")
                st.success(f"Orchestrator done — {covered}/{total} fields covered, {rounds} round(s)")
            else:
                st.success("Orchestrator complete.")

# ---------------------------------------------------------------------------
# Load best available result
# ---------------------------------------------------------------------------
if pdf_path is None:
    st.info("Select or upload a PDF in the sidebar.")
    st.stop()

# Prefer orchestrated output; fall back to chunkedplus output
orch_path   = orchestrated_extraction_for(pdf_path)
chunk_path  = chunked_extraction_for(pdf_path)
data        = load_json(orch_path) or load_json(chunk_path)
source_label = "orchestrated" if (data and orch_path.exists()) else "chunkedplus"

if data is None:
    st.info(
        f"No results for **{pdf_path.name}** yet. "
        "Press **Run pipeline** in the sidebar."
    )
    st.stop()

fields  = data.get("fields") or {}
records = data.get("records") or []

result_path = orch_path if orch_path.exists() else chunk_path
mtime = result_path.stat().st_mtime
st.caption(
    f"Showing **{source_label}** results for **{pdf_path.name}** — "
    f"last run {time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime))}"
)

# Show coverage report if available
report = load_json(coverage_report_for(pdf_path))
if report:
    covered = report.get("covered_fields", 0)
    total   = report.get("total_fields", 1)
    pct     = int(100 * covered / max(total, 1))
    rounds  = report.get("rounds_run", "?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fields covered", f"{covered}/{total}")
    c2.metric("Coverage", f"{pct}%")
    c3.metric("Orchestrator rounds", rounds)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_header, tab_records, tab_invoice, tab_lines, tab_pipeline = st.tabs([
    "Header", "Records", "Invoice Rows", "Line Items", "Pipeline Detail"
])

# ── Tab 1: Header ───────────────────────────────────────────────────────────
with tab_header:
    st.subheader("Header / Summary Fields")
    if not fields:
        st.warning("No header fields extracted.")
    else:
        items = list(fields.items())
        cols = st.columns(min(len(items), 3))
        for i, (k, v) in enumerate(items):
            cols[i % len(cols)].metric(
                k.replace("_", " ").title(),
                v if v else "—"
            )

# ── Tab 2: Records overview ─────────────────────────────────────────────────
with tab_records:
    st.subheader(f"Records  ({len(records)} found)")
    if not records:
        st.warning("No records extracted.")
    else:
        import pandas as pd

        # Collect all scalar and list-scalar keys
        scalar_keys:      list[str] = []
        list_scalar_keys: list[str] = []
        seen: set[str] = set()
        for rec in records:
            for k, v in rec.items():
                if k in seen:
                    continue
                seen.add(k)
                if isinstance(v, (list, dict)):
                    if isinstance(v, list) and v and not isinstance(v[0], dict):
                        list_scalar_keys.append(k)
                else:
                    scalar_keys.append(k)

        rows = []
        for rec in records:
            row: dict = {}
            for k in scalar_keys:
                row[k] = rec.get(k, "")
            for k in list_scalar_keys:
                row[k] = _flat(_first(rec.get(k)))
            for k, v in rec.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    row[f"{k} (rows)"] = len(v)
            rows.append(row)

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Drill-down
        st.divider()
        id_key = next(
            (k for k in scalar_keys if any(x in k.lower() for x in ("number", "id", "po", "order"))),
            scalar_keys[0] if scalar_keys else None,
        )
        labels = [str(rec.get(id_key, f"#{i}")) for i, rec in enumerate(records)]
        sel = st.selectbox("Drill into record", labels, label_visibility="collapsed")
        idx = labels.index(sel)
        rec = records[idx]
        with st.expander(f"Record: {sel}", expanded=True):
            dcols = st.columns(2)
            ci = 0
            for k, v in rec.items():
                if isinstance(v, (list, dict)):
                    continue
                dcols[ci % 2].metric(k.replace("_", " ").title(), str(v) if v else "—")
                ci += 1

# ── Tab 3: Invoice rows / first subtable ────────────────────────────────────
with tab_invoice:
    sub_keys = {}  # key -> count across all records
    for rec in records:
        for k, v in rec.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                sub_keys[k] = sub_keys.get(k, 0) + len(v)

    inv_key = next(
        (k for k in sub_keys if "invoice" in k.lower()),
        next(iter(sub_keys), None),
    )

    if inv_key:
        st.subheader(f"Subtable: {inv_key}  ({sub_keys[inv_key]} total rows)")
        import pandas as pd

        inv_rows = []
        for rec in records:
            id_val = str(rec.get(id_key, "")) if id_key else ""
            for row in rec.get(inv_key) or []:
                inv_rows.append({"record_id": id_val, **row})

        if inv_rows:
            df_inv = pd.DataFrame(inv_rows)
            st.dataframe(df_inv, use_container_width=True, hide_index=True)

            ids = sorted({r["record_id"] for r in inv_rows})
            filt = st.multiselect("Filter by record ID", ids)
            if filt:
                st.dataframe(
                    df_inv[df_inv["record_id"].isin(filt)],
                    use_container_width=True, hide_index=True,
                )
        else:
            st.warning(f"No rows found in '{inv_key}'.")
    else:
        st.info("No nested subtables found in extracted records.")

# ── Tab 4: Line items / second subtable ─────────────────────────────────────
with tab_lines:
    line_key = next(
        (k for k in sub_keys if "line" in k.lower() or "item" in k.lower()),
        None,
    )
    if line_key is None and len(sub_keys) > 1:
        remaining = [k for k in sub_keys if k != inv_key]
        line_key = remaining[0] if remaining else None

    if line_key:
        st.subheader(f"Subtable: {line_key}  ({sub_keys[line_key]} total rows)")
        import pandas as pd

        line_rows = []
        for rec in records:
            id_val = str(rec.get(id_key, "")) if id_key else ""
            for row in rec.get(line_key) or []:
                line_rows.append({"record_id": id_val, **row})

        if line_rows:
            df_lines = pd.DataFrame(line_rows)

            search = st.text_input("Search", "")
            if search:
                mask = df_lines.apply(
                    lambda c: c.astype(str).str.contains(search, case=False, na=False)
                ).any(axis=1)
                df_lines = df_lines[mask]
                st.caption(f"{len(df_lines)} matching rows")

            st.dataframe(df_lines, use_container_width=True, hide_index=True)

            ids2 = sorted({r["record_id"] for r in line_rows})
            filt2 = st.multiselect("Filter by record ID", ids2, key="line_filt")
            if filt2:
                st.dataframe(
                    pd.DataFrame(line_rows)[pd.DataFrame(line_rows)["record_id"].isin(filt2)],
                    use_container_width=True, hide_index=True,
                )
        else:
            st.warning(f"No rows found in '{line_key}'.")
    elif inv_key:
        st.info(f"Only one subtable found ('{inv_key}') — shown in Invoice Rows tab.")
    else:
        st.info("No line-item subtables found.")

# ── Tab 5: Pipeline detail ───────────────────────────────────────────────────
with tab_pipeline:
    st.subheader("Pipeline artifacts")

    out_dir = doc_out_dir(pdf_path)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("**Tokens**")
        tok_p = tokens_path_for(pdf_path)
        if tok_p.exists():
            tok = load_json(tok_p)
            if tok:
                npages = len(tok.get("pages", []))
                nwords = sum(len(p.get("words", [])) for p in tok.get("pages", []))
                st.success(f"{npages} pages, {nwords} words")
            st.code(str(tok_p.relative_to(ROOT)), language=None)
        else:
            st.warning("Not yet generated.")

        st.markdown("**Combined plan**")
        plan_p = combined_plan_for(pdf_path)
        if plan_p.exists():
            plan = load_json(plan_p)
            nlayouts = len(plan.get("layouts", [])) if plan else "?"
            st.success(f"{nlayouts} layouts")
            st.code(str(plan_p.relative_to(ROOT)), language=None)
            with st.expander("View plan JSON"):
                st.json(plan)
        else:
            st.warning("Not yet generated.")

    with col_r:
        st.markdown("**Chunkedplus extraction**")
        cp = chunked_extraction_for(pdf_path)
        if cp.exists():
            cd = load_json(cp)
            cf = cd.get("fields", {}) if cd else {}
            cr = cd.get("records", []) if cd else []
            nn = sum(1 for v in cf.values() if v)
            st.success(f"{nn}/{len(cf)} header fields, {len(cr)} records")
            st.code(str(cp.relative_to(ROOT)), language=None)
        else:
            st.warning("Not yet generated.")

        st.markdown("**Orchestrated extraction**")
        op = orchestrated_extraction_for(pdf_path)
        if op.exists():
            od = load_json(op)
            of_ = od.get("fields", {}) if od else {}
            or_ = od.get("records", []) if od else []
            nn2 = sum(1 for v in of_.values() if v)
            st.success(f"{nn2}/{len(of_)} header fields, {len(or_)} records")
            st.code(str(op.relative_to(ROOT)), language=None)
        else:
            st.warning("Not yet generated.")

        st.markdown("**Coverage report**")
        rp = coverage_report_for(pdf_path)
        if rp.exists():
            rd = load_json(rp)
            st.success(
                f"covered={rd.get('covered_fields','?')}/{rd.get('total_fields','?')}  "
                f"rounds={rd.get('rounds_run','?')}"
            )
            with st.expander("View report JSON"):
                st.json(rd)
        else:
            st.warning("Not yet generated.")

    # Stages (orchestrator rounds)
    stages = stages_dir_for(pdf_path)
    if stages.exists():
        stage_files = sorted(stages.glob("*.json"))
        if stage_files:
            st.divider()
            st.markdown("**Orchestrator round artifacts**")
            chosen = st.selectbox(
                "View artifact",
                [f.name for f in stage_files],
            )
            artifact = load_json(stages / chosen)
            if artifact:
                st.json(artifact)
