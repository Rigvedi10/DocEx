"""
statistics_agent/final_output/streamlit_six.py

Streamlit UI for GenericPlus — 5-signal adaptive extraction pipeline.

Pipeline:
  Step 1  - normalize_pdf.py   -> tokens.json
  Step 2  - chunkedplusa.py    -> combined_plan.json + extraction.json
  Step 2.5- genericplus.py     -> structure analysis (5 signals)
                               -> Phase 1: header extraction (header-region tokens only)
                               -> Phase 2: record extraction (Signal 4+5 hints)
  Step 3  - orchestrator.py    -> orchestrated_extraction.json (optional)

Run:
    cd c:/Users/raama/Downloads/Final_pdf_planer/Final_pdf_planer
    streamlit run statistics_agent/final_output/streamlit_six.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT             = Path(__file__).resolve().parent.parent.parent
NORMALIZE_PY     = ROOT / "normalize_pdf.py"
CHUNKEDPLUSA     = Path(__file__).resolve().parent / "chunkedplusa.py"
GENERICPLUS_PY   = Path(__file__).resolve().parent.parent / "genericplus.py"
ORCHESTRATOR     = ROOT / "orchestrator.py"
EXTRACT_PY       = ROOT / "extract.py"
UPLOADS_DIR      = Path(__file__).resolve().parent / "uploads"
DEFAULT_PDF      = ROOT / "grainger.pdf"
GRAINGER_REF     = ROOT / "template" / "grainger.json"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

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
    return Path(__file__).resolve().parent / f"results_genericplus_{stem}"

def tokens_path_for(pdf_path: Path) -> Path:
    stem = pdf_path.stem.replace(" ", "_").replace(".", "_")
    return doc_out_dir(pdf_path) / f"{stem}_tokens" / "tokens.json"

def combined_plan_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "combined_plan.json"

def base_extraction_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "extraction.json"

def merged_plan_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "combined_plan_merged.json"

def genericplus_summary_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "genericplus_summary.json"

def structure_analysis_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "structure_analysis.json"

def orchestrated_extraction_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "orchestrated_extraction.json"

def coverage_report_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "coverage_report.json"

def stages_dir_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "stages"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def stream_subprocess(cmd: list[str], log_box, cwd: str | None = None) -> int:
    lines: list[str] = []
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(
        cmd, cwd=cwd or str(ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    assert proc.stdout
    for line in proc.stdout:
        lines.append(line.rstrip())
        log_box.code("\n".join(lines[-60:]), language=None)
    proc.wait()
    log_box.code("\n".join(lines), language=None)
    return proc.returncode


def _count_rows(ext: dict) -> int:
    total = 0
    for rec in (ext.get("records") or []):
        for v in rec.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                total += len(v)
    return total


def _best_extraction(pdf_path: Path) -> Path | None:
    out = doc_out_dir(pdf_path)
    rec_path = out / "extraction_records.json"
    if rec_path.exists():
        return rec_path
    batch_files = sorted(out.glob("extraction_batch*.json"))
    return batch_files[-1] if batch_files else None


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Extractor — GenericPlus (5-signal)",
    page_icon=":bar_chart:",
    layout="wide",
)

st.title("PDF Extractor — GenericPlus")
st.caption(
    "Works with **any** invoice PDF. Uses **5 structural signals** for document-agnostic "
    "header field identification. Pipeline: **chunkedplusa** → **genericplus** → (optional) **orchestrator**"
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Document")
    source = st.radio("PDF source", ["Use grainger.pdf (default)", "Upload a PDF"], horizontal=False)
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
    st.header("Chunkedplusa settings")
    use_ref    = st.checkbox("Use grainger.json reference plan", value=True)
    chunk_size = st.slider("Target chunk size (pages)", 5, 20, 10)
    overlap    = st.slider("Boundary overlap (pages)", 0, 3, 1)

    st.divider()
    st.header("Record requirements")
    st.caption("GenericPlus auto-detects tables via Signal 3+5. These override auto-detection.")
    min_tables  = st.slider("Min tables (n)", 0, 20, 0,
                            help="Minimum record groups. 0 = auto-detect.")
    min_records = st.slider("Min rows (m)",   0, 200, 0,
                            help="Minimum total sub-rows. 0 = auto-detect.")

    st.divider()
    st.header("Model")
    llm_model_override = st.text_input("LLM model", value=LLM_MODEL)

    st.divider()
    st.header("Orchestrator (optional)")
    run_orchestrate = st.checkbox("Step 3 — orchestrator", value=False)
    max_rounds   = st.slider("Max rounds", 1, 6, 3)
    min_coverage = st.slider("Min coverage", 0.5, 1.0, 0.8, step=0.05)

    st.divider()
    st.header("Steps to run")
    run_normalize    = st.checkbox("Step 1  — normalize PDF",          value=True)
    run_chunkedplusa = st.checkbox("Step 2  — chunkedplusa",           value=True)
    run_gplus_step   = st.checkbox("Step 2.5 — genericplus (5-signal)", value=True)

    run_btn = st.button(
        "Run pipeline", type="primary", use_container_width=True,
        disabled=pdf_path is None,
    )


# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------
if run_btn and pdf_path is not None:
    out_dir = doc_out_dir(pdf_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages_dir_for(pdf_path).mkdir(parents=True, exist_ok=True)

    # --- Step 1: normalize ---------------------------------------------------
    if run_normalize:
        st.subheader("Step 1 — normalize_pdf.py")
        tok_dir = tokens_path_for(pdf_path).parent
        tok_dir.mkdir(parents=True, exist_ok=True)
        log1 = st.empty()
        with st.spinner("Tokenizing PDF..."):
            rc1 = stream_subprocess(
                [sys.executable, str(NORMALIZE_PY), str(pdf_path),
                 "--out_dir", str(tok_dir)], log1
            )
        if rc1 != 0:
            st.error(f"normalize_pdf.py exited with code {rc1}")
            st.stop()
        elif not tokens_path_for(pdf_path).exists():
            st.error("tokens.json was not produced.")
            st.stop()
        else:
            tok = load_json(tokens_path_for(pdf_path))
            np_ = len(tok.get("pages", [])) if tok else "?"
            nw_ = sum(len(p.get("words", [])) for p in tok.get("pages", [])) if tok else "?"
            st.success(f"Tokens ready — {np_} pages, {nw_} words")

    # --- Step 2: chunkedplusa ------------------------------------------------
    if run_chunkedplusa:
        st.subheader("Step 2 — chunkedplusa.py")
        tokens_p = tokens_path_for(pdf_path)
        if not tokens_p.exists():
            st.error("tokens.json not found — run Step 1 first.")
            st.stop()

        cmd2 = [
            sys.executable, str(CHUNKEDPLUSA),
            "--tokens",            str(tokens_p),
            "--out-dir",           str(out_dir),
            "--record-chunk-size", str(chunk_size),
            "--overlap",           str(overlap),
        ]
        if use_ref and GRAINGER_REF.exists():
            cmd2 += ["--ref-plan", str(GRAINGER_REF)]

        log2 = st.empty()
        with st.spinner("Generating boundary-aware plan..."):
            rc2 = stream_subprocess(cmd2, log2)
        if rc2 not in (0, 1):
            st.error(f"chunkedplusa.py exited with code {rc2}")
            st.stop()
        elif not combined_plan_for(pdf_path).exists():
            st.error("combined_plan.json was not produced.")
            st.stop()
        elif not base_extraction_for(pdf_path).exists():
            st.error(
                "combined_plan.json was produced but extraction.json was not. "
                "This usually means extract.py failed. Check the log above."
            )
            st.stop()
        else:
            plan = load_json(combined_plan_for(pdf_path))
            cd   = load_json(base_extraction_for(pdf_path))
            nlayouts  = len(plan.get("layouts", [])) if plan else "?"
            n_records = len(cd.get("records", [])) if cd else "?"
            n_fields  = sum(1 for v in (cd.get("fields") or {}).values() if v) if cd else "?"
            st.success(f"Plan ready — {nlayouts} layouts, {n_records} records, {n_fields} header fields")

    # --- Step 2.5: genericplus -----------------------------------------------
    if run_gplus_step:
        st.subheader("Step 2.5 — genericplus.py (5-signal pipeline)")

        tokens_p = tokens_path_for(pdf_path)
        if not tokens_p.exists():
            st.error("tokens.json not found — run Step 1 first.")
            st.stop()
        if not combined_plan_for(pdf_path).exists():
            st.error("combined_plan.json not found — run Step 2 first.")
            st.stop()
        if not base_extraction_for(pdf_path).exists():
            st.error("extraction.json not found — run Step 2 first.")
            st.stop()

        cmd25 = [
            sys.executable, str(GENERICPLUS_PY),
            "--tokens",           str(tokens_p),
            "--base-plan",        str(combined_plan_for(pdf_path)),
            "--base-extraction",  str(base_extraction_for(pdf_path)),
            "--out-dir",          str(out_dir),
            "--save-merged-plan", str(merged_plan_for(pdf_path)),
            "--model",            llm_model_override,
        ]
        if min_tables  > 0:
            cmd25 += ["--min-tables",  str(min_tables)]
        if min_records > 0:
            cmd25 += ["--min-records", str(min_records)]
        if GRAINGER_REF.exists():
            cmd25 += ["--ref-plan", str(GRAINGER_REF)]

        if min_tables > 0 or min_records > 0:
            st.info(f"Record override: need >= {min_tables} tables, >= {min_records} rows.")
        else:
            st.info("Auto-detecting tables via Signal 3 (y-position split) + Signal 5 (modal gap).")

        log25 = st.empty()
        with st.spinner("Running genericplus 5-signal pipeline..."):
            rc25 = stream_subprocess(cmd25, log25, cwd=str(ROOT))

        if rc25 not in (0, 1):
            st.warning(f"genericplus.py exited with code {rc25}")

        best = _best_extraction(pdf_path)
        struct = load_json(structure_analysis_for(pdf_path))

        if best:
            cd = load_json(best)
            if cd:
                nf    = sum(1 for v in (cd.get("fields") or {}).values() if v)
                nr    = len(cd.get("records") or [])
                nrows = _count_rows(cd)
                summary = load_json(genericplus_summary_for(pdf_path))
                batches_run = summary.get("batches_run", "?") if summary else "?"
                total_ptok  = summary.get("total_ptok",  "?") if summary else "?"
                has_rec_plan = (out_dir / f"{tokens_p.parent.stem.replace('_tokens','')}_records_plan.json").exists()
                record_step  = " + Phase 2" if has_rec_plan else ""
                st.success(
                    f"GenericPlus done — {batches_run}/3 batches{record_step}  |  "
                    f"{total_ptok} prompt tokens  |  "
                    f"{nf} header fields  |  {nr} record groups  |  {nrows} total rows"
                )

                if struct:
                    with st.expander("5-Signal structure analysis", expanded=False):
                        c1, c2, c3, c4, c5 = st.columns(5)
                        c1.metric("Signal 3: table_start_y",
                                  struct.get("table_start_y", "?"),
                                  help="y-coordinate of first table row (header region ends here)")
                        c2.metric("Signal 2: colon labels",
                                  len(struct.get("colon_tokens") or []),
                                  help="Tokens ending with ':' — header field hints")
                        c3.metric("Signal 1: table words",
                                  len(struct.get("table_words_sample") or []),
                                  help="Tokens appearing in >=2 rows (likely table cells)")
                        c4.metric("Signal 5: modal row gap",
                                  f"{struct.get('modal_row_gap', 0)}px",
                                  help="Most common y-gap between table rows")
                        c5.metric("Signal 4: col hints",
                                  len(struct.get("col_type_hints") or []),
                                  help="Columns with qty/price/date regex hints")

                        if struct.get("colon_tokens"):
                            st.write("**Colon labels:**",
                                     ", ".join(f"`{t}`" for t in struct["colon_tokens"][:15]))
                        if struct.get("col_type_hints"):
                            st.write("**Column type hints:**")
                            for h in struct["col_type_hints"]:
                                st.text(f"  {h['name']}: x_range={h['x_range']} "
                                        f"regex={h['regex']} ({h['description']})")

                if min_tables > 0 or min_records > 0:
                    ok_t = nr >= min_tables if min_tables > 0 else True
                    ok_r = nrows >= min_records if min_records > 0 else True
                    if ok_t and ok_r:
                        st.success(
                            f"Record requirements met: {nr}/{min_tables} tables, "
                            f"{nrows}/{min_records} rows"
                        )
                    else:
                        st.warning(
                            f"Record requirements not fully met: "
                            f"{nr}/{min_tables} tables, {nrows}/{min_records} rows"
                        )

    # --- Step 3: orchestrator ------------------------------------------------
    if run_orchestrate:
        st.subheader("Step 3 — orchestrator.py (coverage loop)")
        plan_p   = (merged_plan_for(pdf_path) if merged_plan_for(pdf_path).exists()
                    else combined_plan_for(pdf_path))
        tokens_p = tokens_path_for(pdf_path)

        if not plan_p.exists() or not tokens_p.exists():
            st.error("Plan or tokens not found — run Steps 2 and 2.5 first.")
            st.stop()

        extractor_cmd = (
            f"{sys.executable} {EXTRACT_PY} --plan {{plan}} --tokens {{tokens}} --out {{out}}"
        )
        cmd3 = [
            sys.executable, str(ORCHESTRATOR),
            "--plan",            str(plan_p),
            "--tokens",          str(tokens_p),
            "--out",             str(orchestrated_extraction_for(pdf_path)),
            "--report-out",      str(coverage_report_for(pdf_path)),
            "--stages-dir",      str(stages_dir_for(pdf_path)),
            "--max-rounds",      str(max_rounds),
            "--min-coverage",    str(min_coverage),
            "--llm-provider",    "openai",
            "--llm-model",       LLM_MODEL,
            "--openai-api-key",  GROQ_API_KEY,
            "--openai-base-url", GROQ_BASE_URL,
            "--extractor-cmd",   extractor_cmd,
        ]
        log3 = st.empty()
        with st.spinner("Running orchestrator..."):
            rc3 = stream_subprocess(cmd3, log3)
        if rc3 not in (0, 1, 2):
            st.error(f"orchestrator.py exited with code {rc3}")
        elif not orchestrated_extraction_for(pdf_path).exists():
            st.warning("Orchestrator produced no output.")
        else:
            st.success("Orchestrator complete.")


# ---------------------------------------------------------------------------
# Load best available result
# ---------------------------------------------------------------------------
if pdf_path is None:
    st.info("Select or upload a PDF in the sidebar.")
    st.stop()

orch_path = orchestrated_extraction_for(pdf_path)
best_path = _best_extraction(pdf_path)
data = load_json(orch_path) or (load_json(best_path) if best_path else None)
source_label = "orchestrated" if (data and orch_path.exists()) else "genericplus extraction"

if data is None:
    st.info(f"No results for **{pdf_path.name}** yet. Press **Run pipeline** in the sidebar.")
    st.stop()

fields  = data.get("fields") or {}
records = data.get("records") or []

result_path = orch_path if orch_path.exists() else (best_path or base_extraction_for(pdf_path))
if result_path and result_path.exists():
    mtime = result_path.stat().st_mtime
    st.caption(
        f"Showing **{source_label}** for **{pdf_path.name}** — "
        f"last run {time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime))}"
    )

# Summary banner
total_rows = _count_rows(data)
summary    = load_json(genericplus_summary_for(pdf_path))
struct     = load_json(structure_analysis_for(pdf_path))
report     = load_json(coverage_report_for(pdf_path))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Header fields",  f"{sum(1 for v in fields.values() if v)}/{len(fields)}")
c2.metric("Record groups",  len(records))
c3.metric("Total sub-rows", total_rows)
if summary:
    c4.metric("Batches run", f"{summary.get('batches_run','?')}/3",
              help=f"Prompt tokens: {summary.get('total_ptok','?')}")
if report:
    missing = report.get("final_missing_fields", [])
    c5.metric("Still missing", len(missing),
              delta=str(missing) if missing else "none", delta_color="inverse")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_header, tab_records, tab_rows, tab_signals, tab_pipeline = st.tabs([
    "Header", "Records", "Sub-rows", "5 Signals", "Pipeline Detail"
])

# ── Tab 1: Header ──────────────────────────────────────────────────────────
with tab_header:
    st.subheader("Header / Summary Fields")
    if not fields:
        st.warning("No header fields extracted.")
    else:
        items = list(fields.items())
        cols  = st.columns(min(len(items), 3))
        for i, (k, v) in enumerate(items):
            cols[i % len(cols)].metric(k.replace("_", " ").title(), v if v else "—")

# ── Tab 2: Records ─────────────────────────────────────────────────────────
with tab_records:
    st.subheader(f"Record groups  ({len(records)} found)")
    if not records:
        st.warning("No records extracted.")
        if min_tables == 0:
            st.info(
                "GenericPlus auto-detects tables via Signal 3 (y-split) and Signal 5 (modal gap). "
                "If no table was found, try setting **Min tables** in the sidebar."
            )
    else:
        import pandas as pd

        scalar_keys: list[str] = []
        seen_k: set[str] = set()
        for rec in records:
            for k, v in rec.items():
                if k not in seen_k and not isinstance(v, (list, dict)):
                    scalar_keys.append(k)
                    seen_k.add(k)

        rows_df = [{k: rec.get(k, "") for k in scalar_keys} for rec in records]
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    rows_df[records.index(rec)][f"{k} (rows)"] = len(v)

        st.dataframe(pd.DataFrame(rows_df), use_container_width=True, hide_index=True)

        id_key = next(
            (k for k in scalar_keys
             if any(x in k.lower() for x in ("number", "id", "po", "order", "invoice"))),
            scalar_keys[0] if scalar_keys else None,
        )
        if id_key:
            labels = [str(rec.get(id_key, f"#{i}")) for i, rec in enumerate(records)]
            sel    = st.selectbox("Drill into record", labels, label_visibility="collapsed")
            rec    = records[labels.index(sel)]
            with st.expander(f"Record: {sel}", expanded=True):
                dcols = st.columns(2)
                ci = 0
                for k, v in rec.items():
                    if isinstance(v, (list, dict)):
                        continue
                    dcols[ci % 2].metric(k.replace("_", " ").title(), str(v) if v else "—")
                    ci += 1

# ── Tab 3: Sub-rows ────────────────────────────────────────────────────────
with tab_rows:
    sub_keys: dict[str, int] = {}
    for rec in records:
        for k, v in rec.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                sub_keys[k] = sub_keys.get(k, 0) + len(v)

    if not sub_keys:
        st.warning("No sub-row tables found.")
        if min_records == 0:
            st.info(
                "GenericPlus auto-triggers Phase 2 when Signal 3 detects a table. "
                "If no rows found, try setting **Min rows** in the sidebar."
            )
    else:
        import pandas as pd

        chosen_key = st.selectbox("Sub-table", list(sub_keys.keys()),
                                  format_func=lambda k: f"{k}  ({sub_keys[k]} total rows)")
        id_key_r = next(
            (k for k in (list(records[0].keys()) if records else [])
             if any(x in k.lower() for x in ("number", "id", "po", "order", "invoice"))),
            None,
        )
        all_rows = []
        for i, rec in enumerate(records):
            id_val = str(rec.get(id_key_r, f"#{i}")) if id_key_r else f"#{i}"
            for row in rec.get(chosen_key) or []:
                all_rows.append({"record_id": id_val, **row})

        if all_rows:
            df_sub = pd.DataFrame(all_rows)
            search = st.text_input("Search rows", "")
            if search:
                mask = df_sub.apply(
                    lambda c: c.astype(str).str.contains(search, case=False, na=False)
                ).any(axis=1)
                df_sub = df_sub[mask]
                st.caption(f"{len(df_sub)} matching rows")
            st.dataframe(df_sub, use_container_width=True, hide_index=True)
        else:
            st.warning(f"No rows found in '{chosen_key}'.")

# ── Tab 4: 5 Signals ───────────────────────────────────────────────────────
with tab_signals:
    st.subheader("Structural Signal Analysis")
    if not struct:
        st.info("Run the pipeline to see signal analysis.")
    else:
        st.markdown("### Signal 3 — y-position table split")
        tsy = struct.get("table_start_y", 9999)
        if tsy < 9999:
            st.success(
                f"Table detected at y={tsy}. Header region = tokens above y={tsy}. "
                f"Phase 1 (header extraction) used only the header region, "
                f"reducing noise and prompt length."
            )
        else:
            st.warning("No table detected (no row with >=3 tokens spanning >=400px). "
                       "Full page 1 was used for Phase 1.")

        st.markdown("### Signal 2 — colon-label tokens")
        ct = struct.get("colon_tokens") or []
        if ct:
            st.success(f"{len(ct)} colon-label tokens injected as hints into the header prompt:")
            st.code("  " + "  ".join(ct[:20]))
        else:
            st.warning("No colon-label tokens detected on page 1.")

        st.markdown("### Signal 1 — token uniqueness filter")
        tw = struct.get("table_words_sample") or []
        if tw:
            st.info(
                f"Detected {len(tw)} repeated tokens (appear in >=2 rows). "
                f"Single-word header fields whose value appears in >=3 rows are "
                f"filtered out post-extraction."
            )
            st.code("  Sample: " + "  ".join(tw[:20]))
        else:
            st.info("No repeated tokens detected.")

        st.markdown("### Signal 5 — modal row gap")
        mg = struct.get("modal_row_gap", 0)
        rc = struct.get("table_row_count", 0)
        if mg > 0:
            st.success(
                f"Modal row gap = {mg}px across {rc} data rows. "
                f"Injected into Phase 2 (record extraction) prompt as context."
            )
        else:
            st.warning("Modal row gap not detected (table region not identified).")

        st.markdown("### Signal 4 — column type validation hints")
        cth = struct.get("col_type_hints") or []
        if cth:
            st.success(f"{len(cth)} column type hints injected into Phase 2 prompt:")
            import pandas as pd
            st.dataframe(
                pd.DataFrame(cth)[["name", "x_range", "regex", "description"]],
                use_container_width=True, hide_index=True,
            )
        else:
            st.info("No column type hints detected (no qty/price/amount/date columns found in table header row).")

# ── Tab 5: Pipeline detail ─────────────────────────────────────────────────
with tab_pipeline:
    st.subheader("Pipeline artifacts")
    out_dir = doc_out_dir(pdf_path)
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("**Tokens**")
        tok_p = tokens_path_for(pdf_path)
        if tok_p.exists():
            tok = load_json(tok_p)
            st.success(f"{len(tok.get('pages',[]))} pages, "
                       f"{sum(len(p.get('words',[])) for p in tok.get('pages',[]))} words")
            st.code(str(tok_p.relative_to(ROOT)), language=None)
        else:
            st.warning("Not yet generated.")

        st.markdown("**Combined plan** (chunkedplusa)")
        if combined_plan_for(pdf_path).exists():
            p = load_json(combined_plan_for(pdf_path))
            st.success(f"{len(p.get('layouts',[]))} layouts")
            st.code(str(combined_plan_for(pdf_path).relative_to(ROOT)), language=None)
        else:
            st.warning("Not yet generated.")

        st.markdown("**Merged plan** (after genericplus)")
        mp = merged_plan_for(pdf_path)
        if mp.exists():
            mpd = load_json(mp)
            st.success(f"{len(mpd.get('layouts',[]))} layouts")
            st.code(str(mp.relative_to(ROOT)), language=None)
            with st.expander("Layout list"):
                for lay in mpd.get("layouts", []):
                    pages   = lay.get("page_scope", {}).get("pages", [])
                    has_rec = "records" in lay
                    st.text(f"  {lay.get('name','?')}  pages={pages}"
                            f"{'  [records]' if has_rec else ''}")
        else:
            st.warning("Not yet generated.")

        st.markdown("**GenericPlus summary**")
        gs = genericplus_summary_for(pdf_path)
        if gs.exists():
            gsd = load_json(gs)
            if gsd:
                sigs = gsd.get("signals", {})
                st.success(
                    f"{gsd.get('batches_run','?')}/3 batches  |  "
                    f"{gsd.get('plans_skipped','?')} plans skipped  |  "
                    f"{gsd.get('total_ptok','?')} prompt tokens  |  "
                    f"{gsd.get('total_time_s','?')}s"
                )
                if sigs:
                    st.caption(
                        f"table_start_y={sigs.get('table_start_y','?')}  "
                        f"modal_gap={sigs.get('modal_row_gap','?')}px  "
                        f"colon={sigs.get('colon_count','?')}  "
                        f"table_words={sigs.get('table_word_count','?')}  "
                        f"col_hints={sigs.get('col_type_hints','?')}"
                    )
                with st.expander("Batch detail"):
                    for b in gsd.get("batches", []):
                        stop = " [STOPPED]" if b.get("sufficient") else ""
                        st.text(
                            f"  Batch {b['batch']} ({'+'.join(b['strategies'])}): "
                            f"headers={b['headers']}  "
                            f"p_tok={b['batch_ptok']}  "
                            f"time={b['batch_time_s']+b['extract_time_s']:.1f}s{stop}"
                        )
        else:
            st.warning("Not yet generated.")

    with col_r:
        st.markdown("**Batch extractions**")
        batch_files  = sorted(out_dir.glob("extraction_batch*.json"))
        rec_file     = out_dir / "extraction_records.json"
        all_ext_files = batch_files + ([rec_file] if rec_file.exists() else [])
        if all_ext_files:
            for bf in all_ext_files:
                bd = load_json(bf)
                nf_b  = sum(1 for v in (bd.get("fields") or {}).values() if v) if bd else "?"
                nr_b  = len(bd.get("records") or []) if bd else "?"
                nrow_b = _count_rows(bd) if bd else "?"
                label = "PHASE 2 RECORDS" if bf.name == "extraction_records.json" else bf.name
                st.text(f"  {label}  ({nf_b} fields, {nr_b} groups, {nrow_b} rows)")
        else:
            st.warning("No batch extraction files yet.")

        st.markdown("**Header field values** (current best)")
        ep = best_path or base_extraction_for(pdf_path)
        if ep and ep.exists():
            ed = load_json(ep)
            ef_ = ed.get("fields", {}) if ed else {}
            nf_ = sum(1 for v in ef_.values() if v)
            st.success(f"{nf_}/{len(ef_)} non-null")
            with st.expander("Field values"):
                for k, v in ef_.items():
                    mark = "OK" if v else "--"
                    st.text(f"  [{mark}]  {k}: {v if v else '(null)'}")
        else:
            st.warning("Not yet generated.")

        if orch_path.exists():
            st.markdown("**Orchestrated extraction**")
            od = load_json(orch_path)
            of_ = od.get("fields", {}) if od else {}
            st.success(f"{sum(1 for v in of_.values() if v)}/{len(of_)} header fields, "
                       f"{len(od.get('records',[]))} records")
            st.code(str(orch_path.relative_to(ROOT)), language=None)

        if coverage_report_for(pdf_path).exists():
            st.markdown("**Coverage report**")
            rd = load_json(coverage_report_for(pdf_path))
            missing = rd.get("final_missing_fields", [])
            st.success(f"{len(rd.get('rounds',[]))} rounds — missing: {missing or 'none'}")
            with st.expander("View JSON"):
                st.json(rd)

    stages = stages_dir_for(pdf_path)
    if stages.exists():
        round_dirs = sorted(stages.glob("round_*"))
        if round_dirs:
            st.divider()
            st.markdown("**Orchestrator rounds**")
            chosen_round = st.selectbox("Round", [d.name for d in round_dirs])
            artifacts    = sorted((stages / chosen_round).glob("*.json"))
            if artifacts:
                chosen_artifact = st.selectbox("Artifact", [a.name for a in artifacts])
                art_data        = load_json(stages / chosen_round / chosen_artifact)
                if art_data:
                    st.json(art_data)
