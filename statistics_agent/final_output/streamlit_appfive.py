"""
statistics_agent/final_output/streamlit_appfive.py

Full pipeline with adaptive consecutive plan generation:

  Step 1  - normalize_pdf.py   -> tokens.json
  Step 2  - chunkedplusa.py    -> combined_plan.json  (boundary-aware chunks)
  Step 2.5- consecutive.py     -> adaptive A+B [-> C+D [-> E+F]]
                                  -> combined_plan_merged.json (final merged plan)
                                  -> extraction.json  (best extraction so far)
  Step 3  - orchestrator.py    -> orchestrated_extraction.json

Adaptive strategy: only escalates to more LLM calls when header accuracy
is insufficient (all required fields non-null), saving tokens/time.

Run:
    cd c:/Users/raama/Downloads/Final_pdf_planer/Final_pdf_planer
    streamlit run statistics_agent/final_output/streamlit_appfive.py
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
ROOT           = Path(__file__).resolve().parent.parent.parent
NORMALIZE_PY   = ROOT / "normalize_pdf.py"
CHUNKEDPLUSA   = Path(__file__).resolve().parent / "chunkedplusa.py"
CONSECUTIVE_PY = Path(__file__).resolve().parent.parent / "consecutive.py"
ORCHESTRATOR   = ROOT / "orchestrator.py"
EXTRACT_PY     = ROOT / "extract.py"
UPLOADS_DIR    = Path(__file__).resolve().parent / "uploads"
DEFAULT_PDF    = ROOT / "grainger.pdf"
GRAINGER_REF   = ROOT / "template" / "grainger.json"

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
    return Path(__file__).resolve().parent / f"results_five_{stem}"


def tokens_path_for(pdf_path: Path) -> Path:
    stem = pdf_path.stem.replace(" ", "_").replace(".", "_")
    return doc_out_dir(pdf_path) / f"{stem}_tokens" / "tokens.json"


def combined_plan_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "combined_plan.json"


def merged_plan_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "combined_plan_merged.json"


def extraction_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "extraction.json"


def orchestrated_extraction_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "orchestrated_extraction.json"


def coverage_report_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "coverage_report.json"


def stages_dir_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "stages"


def consecutive_out_dir_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "consecutive_plans"


def consecutive_summary_for(pdf_path: Path) -> Path:
    return consecutive_out_dir_for(pdf_path) / "consecutive_summary.json"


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


def _clean_paren_fields(extraction: dict) -> bool:
    changed = False
    for fname, v in list((extraction.get("fields") or {}).items()):
        if v is None:
            continue
        s = str(v).strip()
        if s.startswith("(") and s.endswith(")") and len(s) > 2:
            extraction["fields"][fname] = s[1:-1].strip()
            changed = True
    return changed


def _is_empty(v) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def dedup_records(records: list[dict], id_field: str = "po_number") -> list[dict]:
    order: list[str] = []
    best: dict[str, dict] = {}

    def _score(rec: dict) -> int:
        score = sum(1 for v in rec.values() if not _is_empty(v))
        for v in rec.values():
            if isinstance(v, list):
                score += len(v)
        return score

    for rec in records:
        key = str(rec.get(id_field, ""))
        if key not in best:
            order.append(key)
            best[key] = rec
        else:
            if _score(rec) > _score(best[key]):
                best[key] = rec

    return [best[k] for k in order]


def _best_consecutive_extraction(pdf_path: Path) -> Path | None:
    """Return the highest-numbered extraction_batch*.json from consecutive output."""
    c_dir = consecutive_out_dir_for(pdf_path)
    if not c_dir.exists():
        return None
    batch_files = sorted(c_dir.glob("extraction_batch*.json"))
    return batch_files[-1] if batch_files else None


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Extractor — Adaptive Consecutive Plans",
    page_icon=":page_facing_up:",
    layout="wide",
)

st.title("PDF Extractor — Adaptive Consecutive Plans")
st.caption(
    "Pipeline: **normalize_pdf** → **chunkedplusa** (boundary-aware) "
    "→ **consecutive** (adaptive A+B → C+D → E+F) "
    "→ **orchestrator** (coverage loop)"
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Document")

    source = st.radio(
        "PDF source",
        ["Use grainger.pdf (default)", "Upload a PDF"],
        horizontal=False,
    )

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
    st.header("Consecutive (adaptive) settings")
    st.caption(
        "Generates plans A+B first. Escalates to C+D then E+F only if "
        "required header fields are still missing."
    )
    llm_model_override = st.text_input("LLM model", value=LLM_MODEL)

    st.divider()
    st.header("Orchestrator")
    max_rounds   = st.slider("Max rounds", 1, 6, 3)
    min_coverage = st.slider("Min coverage", 0.5, 1.0, 0.8, step=0.05)

    st.divider()
    st.header("Steps to run")
    run_normalize    = st.checkbox("Step 1  — normalize PDF",            value=True)
    run_chunkedplusa = st.checkbox("Step 2  — chunkedplusa",             value=True)
    run_consecutive  = st.checkbox("Step 2.5 — consecutive (adaptive)",  value=True)
    run_orchestrate  = st.checkbox("Step 3  — orchestrator",             value=True)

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

    # --- Step 1: normalize ---------------------------------------------------
    if run_normalize:
        st.subheader("Step 1 — normalize_pdf.py")
        tok_dir = tokens_path_for(pdf_path).parent
        tok_dir.mkdir(parents=True, exist_ok=True)
        cmd1 = [sys.executable, str(NORMALIZE_PY), str(pdf_path), "--out_dir", str(tok_dir)]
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
            np_ = len(tok.get("pages", [])) if tok else "?"
            nw_ = sum(len(p.get("words", [])) for p in tok.get("pages", [])) if tok else "?"
            st.success(f"Tokens ready — {np_} pages, {nw_} words")

    # --- Step 2: chunkedplusa ------------------------------------------------
    if run_chunkedplusa:
        st.subheader("Step 2 — chunkedplusa.py (boundary-aware chunks + dedup)")
        tokens_p = tokens_path_for(pdf_path)
        if not tokens_p.exists():
            st.error("tokens.json not found — run Step 1 first.")
            st.stop()

        cmd2 = [
            sys.executable, str(CHUNKEDPLUSA),
            "--tokens", str(tokens_p),
            "--out-dir", str(out_dir),
            "--record-chunk-size", str(chunk_size),
            "--overlap", str(overlap),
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
        else:
            plan = load_json(combined_plan_for(pdf_path))
            nlayouts = len(plan.get("layouts", [])) if plan else "?"
            cd = load_json(extraction_for(pdf_path))
            if cd:
                if _clean_paren_fields(cd):
                    extraction_for(pdf_path).write_text(
                        json.dumps(cd, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
            n_records = len(cd.get("records", [])) if cd else "?"
            n_fields  = sum(1 for v in (cd.get("fields") or {}).values() if v) if cd else "?"
            st.success(
                f"Plan ready — {nlayouts} layouts, {n_records} records, "
                f"{n_fields} header fields extracted"
            )

    # --- Step 2.5: consecutive (adaptive) ------------------------------------
    if run_consecutive:
        st.subheader("Step 2.5 — consecutive.py (adaptive A+B → C+D → E+F)")

        tokens_p = tokens_path_for(pdf_path)
        if not tokens_p.exists():
            st.error("tokens.json not found — run Step 1 first.")
            st.stop()
        if not combined_plan_for(pdf_path).exists():
            st.error("combined_plan.json not found — run Step 2 first.")
            st.stop()
        if not extraction_for(pdf_path).exists():
            st.error("extraction.json not found — run Step 2 first.")
            st.stop()

        consec_dir = consecutive_out_dir_for(pdf_path)
        consec_dir.mkdir(parents=True, exist_ok=True)

        cmd25 = [
            sys.executable, str(CONSECUTIVE_PY),
            "--tokens",          str(tokens_p),
            "--extract",         str(EXTRACT_PY),
            "--base-plan",       str(combined_plan_for(pdf_path)),
            "--base-extraction", str(extraction_for(pdf_path)),
            "--out-dir",         str(consec_dir),
            "--save-merged-plan", str(merged_plan_for(pdf_path)),
            "--model",           llm_model_override,
        ]
        if GRAINGER_REF.exists():
            cmd25 += ["--ref-plan", str(GRAINGER_REF)]

        log25 = st.empty()
        with st.spinner("Running adaptive consecutive plans..."):
            rc25 = stream_subprocess(cmd25, log25, cwd=str(ROOT))

        if rc25 not in (0, 1):
            st.warning(f"consecutive.py exited with code {rc25} — checking output...")

        # Load the best batch extraction and copy it to extraction.json
        best_ext_path = _best_consecutive_extraction(pdf_path)
        if best_ext_path:
            cd = load_json(best_ext_path)
            if cd:
                paren_cleaned = _clean_paren_fields(cd)
                recs_before = len(cd.get("records") or [])
                deduped = dedup_records(cd.get("records") or [])
                if len(deduped) < recs_before:
                    cd["records"] = deduped
                if paren_cleaned or len(deduped) < recs_before:
                    pass  # already modified in memory
                extraction_for(pdf_path).write_text(
                    json.dumps(cd, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                nf = sum(1 for v in (cd.get("fields") or {}).values() if v)
                nr = len(cd.get("records") or [])
                nir = sum(len(r.get("invoice_rows") or []) for r in cd.get("records") or [])
                nli = sum(len(r.get("line_items") or []) for r in cd.get("records") or [])

                # Consecutive summary
                summary = load_json(consecutive_summary_for(pdf_path))
                batches_run = summary.get("batches_run", "?") if summary else "?"
                total_ptok  = summary.get("total_ptok", "?") if summary else "?"

                st.success(
                    f"Consecutive done — {batches_run}/3 batch(es) run  |  "
                    f"{total_ptok} prompt tokens  |  "
                    f"{nf} header fields  |  {nr} records  |  "
                    f"{nir} invoice rows  |  {nli} line items"
                    + (" | paren fields cleaned" if paren_cleaned else "")
                    + (f" | dedup {recs_before}->{nr}" if nr < recs_before else "")
                )
            else:
                st.warning("Could not load batch extraction result.")
        else:
            st.warning("No extraction_batch*.json produced by consecutive.py.")

        if not merged_plan_for(pdf_path).exists():
            st.warning("Merged plan not saved — orchestrator will use combined_plan.json.")

    # --- Step 3: orchestrator ------------------------------------------------
    if run_orchestrate:
        st.subheader("Step 3 — orchestrator.py (coverage loop)")

        plan_p   = merged_plan_for(pdf_path) if merged_plan_for(pdf_path).exists() \
                   else combined_plan_for(pdf_path)
        tokens_p = tokens_path_for(pdf_path)

        if not plan_p.exists():
            st.error("No plan found — run Steps 2 and 2.5 first.")
            st.stop()
        if not tokens_p.exists():
            st.error("tokens.json not found — run Step 1 first.")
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
        with st.spinner("Running orchestrator coverage loop..."):
            rc3 = stream_subprocess(cmd3, log3)
        if rc3 not in (0, 1, 2):
            st.error(f"orchestrator.py exited with code {rc3}")
        elif not orchestrated_extraction_for(pdf_path).exists():
            st.warning("Orchestrator produced no output — showing consecutive extraction result.")
        else:
            st.success("Orchestrator complete.")

# ---------------------------------------------------------------------------
# Load best available result
# ---------------------------------------------------------------------------
if pdf_path is None:
    st.info("Select or upload a PDF in the sidebar.")
    st.stop()

orch_path    = orchestrated_extraction_for(pdf_path)
merged_path  = extraction_for(pdf_path)
data         = load_json(orch_path) or load_json(merged_path)
source_label = "orchestrated" if (data and orch_path.exists()) else "consecutive extraction"

if data is None:
    st.info(
        f"No results for **{pdf_path.name}** yet. "
        "Press **Run pipeline** in the sidebar."
    )
    st.stop()

fields  = data.get("fields") or {}
records = data.get("records") or []

result_path = orch_path if orch_path.exists() else merged_path
mtime = result_path.stat().st_mtime
st.caption(
    f"Showing **{source_label}** results for **{pdf_path.name}** — "
    f"last run {time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime))}"
)

# Coverage banner
report = load_json(coverage_report_for(pdf_path))
summary = load_json(consecutive_summary_for(pdf_path))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records (PO blocks)", len(records))
if report:
    final_missing = report.get("final_missing_fields", [])
    rounds_list   = report.get("rounds", [])
    c2.metric("Orchestrator rounds", len(rounds_list))
    c3.metric("Still missing", len(final_missing),
              delta=f"{final_missing}" if final_missing else "none",
              delta_color="inverse")
if summary:
    c4.metric("Batches run", f"{summary.get('batches_run','?')}/3",
              help=f"Prompt tokens: {summary.get('total_ptok','?')}")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_header, tab_records, tab_invoice, tab_lines, tab_pipeline = st.tabs([
    "Header", "Records", "Invoice Rows", "Line Items", "Pipeline Detail"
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
    st.subheader(f"Records  ({len(records)} PO blocks)")
    if not records:
        st.warning("No records extracted.")
    else:
        import pandas as pd

        scalar_keys: list[str] = []
        list_scalar_keys: list[str] = []
        seen_k: set[str] = set()
        for rec in records:
            for k, v in rec.items():
                if k in seen_k:
                    continue
                seen_k.add(k)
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

        st.divider()
        id_key = next(
            (k for k in scalar_keys if any(x in k.lower() for x in ("number", "id", "po", "order"))),
            scalar_keys[0] if scalar_keys else None,
        )
        labels = [str(rec.get(id_key, f"#{i}")) for i, rec in enumerate(records)]
        sel    = st.selectbox("Drill into record", labels, label_visibility="collapsed")
        idx    = labels.index(sel)
        rec    = records[idx]
        with st.expander(f"Record: {sel}", expanded=True):
            dcols = st.columns(2)
            ci = 0
            for k, v in rec.items():
                if isinstance(v, (list, dict)):
                    continue
                dcols[ci % 2].metric(k.replace("_", " ").title(), str(v) if v else "—")
                ci += 1

# ── Tab 3: Invoice rows ───────────────────────────────────────────────────
with tab_invoice:
    sub_keys: dict[str, int] = {}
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
            ids  = sorted({r["record_id"] for r in inv_rows})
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

# ── Tab 4: Line items ─────────────────────────────────────────────────────
with tab_lines:
    line_key = next(
        (k for k in sub_keys if "line" in k.lower() or "item" in k.lower()),
        None,
    )
    if line_key is None and len(sub_keys) > 1:
        remaining = [k for k in sub_keys if k != inv_key]
        line_key  = remaining[0] if remaining else None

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
        else:
            st.warning(f"No rows found in '{line_key}'.")
    elif inv_key:
        st.info(f"Only one subtable found ('{inv_key}') — shown in Invoice Rows tab.")
    else:
        st.info("No line-item subtables found.")

# ── Tab 5: Pipeline detail ────────────────────────────────────────────────
with tab_pipeline:
    st.subheader("Pipeline artifacts")
    out_dir = doc_out_dir(pdf_path)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("**Tokens**")
        tok_p = tokens_path_for(pdf_path)
        if tok_p.exists():
            tok = load_json(tok_p)
            np_ = len(tok.get("pages", [])) if tok else "?"
            nw_ = sum(len(p.get("words", [])) for p in tok.get("pages", [])) if tok else "?"
            st.success(f"{np_} pages, {nw_} words")
            st.code(str(tok_p.relative_to(ROOT)), language=None)
        else:
            st.warning("Not yet generated.")

        st.markdown("**Combined plan** (chunkedplusa)")
        plan_p = combined_plan_for(pdf_path)
        if plan_p.exists():
            plan = load_json(plan_p)
            nlayouts = len(plan.get("layouts", [])) if plan else "?"
            st.success(f"{nlayouts} layouts")
            st.code(str(plan_p.relative_to(ROOT)), language=None)
        else:
            st.warning("Not yet generated.")

        st.markdown("**Merged plan** (chunkedplusa + consecutive)")
        mp = merged_plan_for(pdf_path)
        if mp.exists():
            mp_data = load_json(mp)
            nlm = len(mp_data.get("layouts", [])) if mp_data else "?"
            st.success(f"{nlm} layouts")
            st.code(str(mp.relative_to(ROOT)), language=None)
            with st.expander("View merged plan layouts"):
                if mp_data:
                    for lay in mp_data.get("layouts", []):
                        pages = lay.get("page_scope", {}).get("pages", [])
                        st.text(f"  {lay.get('name','?')}: pages {pages}")
        else:
            st.warning("Not yet generated.")

        st.markdown("**Consecutive summary**")
        cs = consecutive_summary_for(pdf_path)
        if cs.exists():
            csd = load_json(cs)
            if csd:
                br = csd.get("batches_run", "?")
                ps = csd.get("plans_skipped", "?")
                pt = csd.get("total_ptok", "?")
                tt = csd.get("total_time_s", "?")
                st.success(
                    f"{br}/3 batches  |  {ps} plans skipped  |  "
                    f"{pt} prompt tokens  |  {tt}s"
                )
                with st.expander("Batch detail"):
                    for b in csd.get("batches", []):
                        stop = " [STOPPED]" if b.get("sufficient") else ""
                        st.text(
                            f"  Batch {b['batch']} ({'+'.join(b['strategies'])}): "
                            f"headers={b['headers']}  p_tok={b['batch_ptok']}  "
                            f"time={b['batch_time_s']+b['extract_time_s']:.1f}s{stop}"
                        )
        else:
            st.warning("Not yet generated.")

    with col_r:
        st.markdown("**Consecutive batch extractions**")
        c_dir = consecutive_out_dir_for(pdf_path)
        if c_dir.exists():
            batch_files = sorted(c_dir.glob("extraction_batch*.json"))
            if batch_files:
                for bf in batch_files:
                    bd = load_json(bf)
                    nf_b = sum(1 for v in (bd.get("fields") or {}).values() if v) if bd else "?"
                    nr_b = len(bd.get("records") or []) if bd else "?"
                    st.text(f"  {bf.name}  ({nf_b} fields, {nr_b} records)")
            else:
                st.warning("No batch extraction files yet.")
        else:
            st.warning("Not yet generated.")

        st.markdown("**Extraction** (after consecutive)")
        ep = extraction_for(pdf_path)
        if ep.exists():
            ed  = load_json(ep)
            ef_ = ed.get("fields", {}) if ed else {}
            er_ = ed.get("records", []) if ed else []
            nf_ = sum(1 for v in ef_.values() if v)
            st.success(f"{nf_}/{len(ef_)} header fields, {len(er_)} records")
            st.code(str(ep.relative_to(ROOT)), language=None)
            with st.expander("Header field values"):
                for k, v in ef_.items():
                    st.text(f"  {k}: {v if v else '(null)'}")
        else:
            st.warning("Not yet generated.")

        st.markdown("**Orchestrated extraction**")
        op = orchestrated_extraction_for(pdf_path)
        if op.exists():
            od  = load_json(op)
            of_ = od.get("fields", {}) if od else {}
            or_ = od.get("records", []) if od else []
            nn2 = sum(1 for v in of_.values() if v)
            st.success(f"{nn2}/{len(of_)} header fields, {len(or_)} records")
            st.code(str(op.relative_to(ROOT)), language=None)
            with st.expander("Orchestrated header field values"):
                for k, v in of_.items():
                    st.text(f"  {k}: {v if v else '(null)'}")
        else:
            st.warning("Not yet generated.")

        st.markdown("**Coverage report**")
        rp = coverage_report_for(pdf_path)
        if rp.exists():
            rd      = load_json(rp)
            missing = rd.get("final_missing_fields", [])
            st.success(f"{len(rd.get('rounds', []))} rounds — missing: {missing or 'none'}")
            with st.expander("View report JSON"):
                st.json(rd)
        else:
            st.warning("Not yet generated.")

    # Orchestrator round stages
    stages = stages_dir_for(pdf_path)
    if stages.exists():
        round_dirs = sorted(stages.glob("round_*"))
        if round_dirs:
            st.divider()
            st.markdown("**Orchestrator rounds**")
            chosen_round = st.selectbox("Round", [d.name for d in round_dirs])
            round_dir    = stages / chosen_round
            artifacts    = sorted(round_dir.glob("*.json"))
            if artifacts:
                chosen_artifact = st.selectbox("Artifact", [a.name for a in artifacts])
                art_data = load_json(round_dir / chosen_artifact)
                if art_data:
                    st.json(art_data)
