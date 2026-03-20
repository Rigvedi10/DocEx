"""
statistics_agent/final_output/streamlit_app_four.py

Full pipeline with targeted header-field recovery using stat_agent_six:

  Step 1  - normalize_pdf.py     -> tokens.json
  Step 2  - chunkedplusa.py      -> combined_plan.json  (boundary-aware chunks)
  Step 2.5- stat_agent_six.py    -> plan_d/e/f.json     (targeted header plans)
          - merger                -> combined_plan_merged.json (all layouts combined)
          - extract.py            -> extraction.json (updated with merged plan)
  Step 3  - orchestrator.py      -> orchestrated_extraction.json

The three new strategies (D, E, F) carry explicit token evidence for the two
hardest header fields:
  * total_due     — uses "PAY THIS" / "AMOUNT..........." / "PLEASE PAY" as anchor
  * account_number — uses "Dept." in the remittance section (x≈412, y≈693)

Defaults to grainger.pdf.

Run:
    cd c:/Users/raama/Downloads/Final_pdf_planer/Final_pdf_planer
    streamlit run statistics_agent/final_output/streamlit_app_four.py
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
STAT_AGENT_SIX = Path(__file__).resolve().parent.parent / "stat_agent_six.py"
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
    return Path(__file__).resolve().parent / f"results_four_{stem}"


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


def stat_plans_dir_for(pdf_path: Path) -> Path:
    return doc_out_dir(pdf_path) / "stat_plans"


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


def _value_needs_override(val: str | None) -> bool:
    """Return True if an extracted value is missing — needs a stat plan override."""
    if val is None or val == "":
        return True
    return False


def _clean_paren_fields(extraction: dict) -> bool:
    """
    Strip outer parentheses from field values in-place.
    e.g. "(804433613)" → "804433613".
    Returns True if any field was modified.
    """
    changed = False
    for fname, v in list((extraction.get("fields") or {}).items()):
        if v is None:
            continue
        s = str(v).strip()
        if s.startswith("(") and s.endswith(")") and len(s) > 2:
            extraction["fields"][fname] = s[1:-1].strip()
            changed = True
    return changed


def merge_stat_plans(
    base_plan: dict,
    stat_plan_paths: list[Path],
    base_extraction: dict | None = None,
) -> tuple[dict, int]:
    """
    Merge header-section layouts from stat_agent_six plans into the base
    combined_plan.

    Strategy:
    - Only page-1 layouts from stat plans are imported (records are stripped).
    - A field spec is pulled from a stat plan only if the base extraction
      either has no value for that field OR has a malformed value (e.g. wrapped
      in parentheses).  This prevents stat plans from corrupting already-correct
      values with wrong anchors.
    - Merged layouts are appended AFTER chunkedplusa layouts so extract.py's
      last-wins behaviour applies the targeted overrides.
    """
    import copy, re as _re

    base_fields: dict = {}
    if base_extraction:
        base_fields = base_extraction.get("fields", {}) or {}

    merged = copy.deepcopy(base_plan)
    # Track which fields have already been overridden to avoid double-adding
    overridden: set[str] = set()
    added = 0

    for plan_path in stat_plan_paths:
        if not plan_path.exists():
            continue
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        for layout in plan.get("layouts", []):
            pages = layout.get("page_scope", {}).get("pages", [])
            if 1 not in pages:
                continue

            # Only add field specs that are needed (null or malformed in base)
            fields_to_add: dict = {}
            for fname, fspec in layout.get("fields", {}).items():
                if fname in overridden:
                    continue
                base_val = base_fields.get(fname)
                if _value_needs_override(base_val):
                    fields_to_add[fname] = fspec

            if fields_to_add:
                merged["layouts"].append({
                    "name":       f"statfix_{plan_path.stem}",
                    "page_scope": {"pages": [1]},
                    "fields":     fields_to_add,
                })
                overridden.update(fields_to_add.keys())
                added += len(fields_to_add)

    return merged, added


def _is_empty(v) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def dedup_records(records: list[dict], id_field: str = "po_number") -> list[dict]:
    """Remove duplicate records (same id_field value), keeping the richest copy."""
    seen: dict[str, int] = {}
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


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Extractor — Targeted Header Recovery",
    page_icon=":page_facing_up:",
    layout="wide",
)

st.title("PDF Extractor — Targeted Header Recovery")
st.caption(
    "Pipeline: **normalize_pdf** → **chunkedplusa** (boundary-aware) "
    "→ **stat_agent_six** (targeted D/E/F plans) → **plan merger** "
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
    st.header("stat_agent_six settings")
    stat_strategies = st.multiselect(
        "Strategies to run",
        options=["d", "e", "f"],
        default=["d", "e", "f"],
        help="D=pay-row-dept  E=amount-dots-anchor  F=please-pay-remittance",
    )

    st.divider()
    st.header("Orchestrator")
    max_rounds   = st.slider("Max rounds", 1, 6, 3)
    min_coverage = st.slider("Min coverage", 0.5, 1.0, 0.8, step=0.05)

    st.divider()
    st.header("Steps to run")
    run_normalize    = st.checkbox("Step 1  — normalize PDF",          value=True)
    run_chunkedplusa = st.checkbox("Step 2  — chunkedplusa",           value=True)
    run_stat_six     = st.checkbox("Step 2.5 — stat_agent_six + merge", value=True)
    run_orchestrate  = st.checkbox("Step 3  — orchestrator",           value=True)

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
                # Clean parenthesized header values immediately after chunkedplusa extraction
                if _clean_paren_fields(cd):
                    extraction_for(pdf_path).write_text(
                        json.dumps(cd, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
            n_records = len(cd.get("records", [])) if cd else "?"
            n_fields  = sum(1 for v in (cd.get("fields") or {}).values() if v) if cd else "?"
            st.success(f"Plan ready — {nlayouts} layouts, {n_records} records, {n_fields} header fields extracted")

    # --- Step 2.5: stat_agent_six + merge ------------------------------------
    if run_stat_six:
        st.subheader("Step 2.5 — stat_agent_six.py (targeted D/E/F plans) + plan merger")

        tokens_p = tokens_path_for(pdf_path)
        if not tokens_p.exists():
            st.error("tokens.json not found — run Step 1 first.")
            st.stop()

        if not stat_strategies:
            st.warning("No strategies selected — skipping stat_agent_six.")
        else:
            sp_dir = stat_plans_dir_for(pdf_path)
            sp_dir.mkdir(parents=True, exist_ok=True)

            strategies_str = ",".join(stat_strategies)
            cmd25 = [
                sys.executable, str(STAT_AGENT_SIX),
                "--tokens", str(tokens_p),
                "--out_dir", str(sp_dir),
                "--strategies", strategies_str,
            ]

            log25 = st.empty()
            with st.spinner(f"Generating targeted plans ({strategies_str.upper()})..."):
                rc25 = stream_subprocess(cmd25, log25)

            if rc25 not in (0, 1):
                st.warning(f"stat_agent_six.py exited with code {rc25} — continuing without new plans.")
            else:
                # Merge stat plans into combined_plan
                base_plan = load_json(combined_plan_for(pdf_path))
                if base_plan is None:
                    st.error("combined_plan.json not found — run Step 2 first.")
                    st.stop()

                stat_plan_files = list(sp_dir.glob("*.json"))
                stat_plan_files = [p for p in stat_plan_files if "_plan_" in p.name]

                # Pass base extraction so merge only overrides null/malformed fields
                base_extraction = load_json(extraction_for(pdf_path))
                merged_plan, n_added = merge_stat_plans(
                    base_plan, stat_plan_files, base_extraction
                )
                merged_path = merged_plan_for(pdf_path)
                merged_path.write_text(
                    json.dumps(merged_plan, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                st.success(f"Merged plan saved — {n_added} field overrides added "
                           f"({len(merged_plan['layouts'])} total layouts)")

                # Re-run extract.py with merged plan
                with st.spinner("Re-extracting with merged plan..."):
                    result_ex = subprocess.run(
                        [sys.executable, str(EXTRACT_PY),
                         "--plan",   str(merged_path),
                         "--tokens", str(tokens_p),
                         "--out",    str(extraction_for(pdf_path))],
                        cwd=str(ROOT),
                        capture_output=True, text=True,
                    )
                if result_ex.returncode != 0:
                    st.warning(f"extract.py exited with code {result_ex.returncode}")
                else:
                    cd = load_json(extraction_for(pdf_path))
                    if cd:
                        # Strip outer parens from header fields e.g. "(804433613)" → "804433613"
                        paren_cleaned = _clean_paren_fields(cd)
                        # Apply dedup to records (overlap from boundary chunking)
                        recs_before = len(cd.get("records") or [])
                        deduped = dedup_records(cd.get("records") or [])
                        if len(deduped) < recs_before:
                            cd["records"] = deduped
                        if paren_cleaned or len(deduped) < recs_before:
                            extraction_for(pdf_path).write_text(
                                json.dumps(cd, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )
                        nf = sum(1 for v in (cd.get("fields") or {}).values() if v)
                        nr = len(cd.get("records") or [])
                        st.success(f"Merged extraction done — {nf}/{len(cd.get('fields') or {})} "
                                   f"header fields, {nr} records "
                                   f"({'dedup: ' + str(recs_before) + '→' + str(nr) if nr < recs_before else 'no duplicates'})"
                                   + (" | paren fields cleaned" if paren_cleaned else ""))

    # --- Step 3: orchestrator ------------------------------------------------
    if run_orchestrate:
        st.subheader("Step 3 — orchestrator.py (coverage loop)")

        # Use merged plan if it exists, otherwise fall back to combined_plan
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
            "--openai-base-url",GROQ_BASE_URL,
            "--extractor-cmd",  extractor_cmd,
        ]

        log3 = st.empty()
        with st.spinner("Running orchestrator coverage loop..."):
            rc3 = stream_subprocess(cmd3, log3)
        if rc3 not in (0, 1, 2):
            st.error(f"orchestrator.py exited with code {rc3}")
        elif not orchestrated_extraction_for(pdf_path).exists():
            st.warning("Orchestrator produced no output — showing merged extraction result.")
        else:
            st.success("Orchestrator complete.")

# ---------------------------------------------------------------------------
# Load best available result
# ---------------------------------------------------------------------------
if pdf_path is None:
    st.info("Select or upload a PDF in the sidebar.")
    st.stop()

orch_path   = orchestrated_extraction_for(pdf_path)
merged_path = extraction_for(pdf_path)
data        = load_json(orch_path) or load_json(merged_path)
source_label = "orchestrated" if (data and orch_path.exists()) else "merged extraction"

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
if report:
    final_missing = report.get("final_missing_fields", [])
    rounds_list   = report.get("rounds", [])
    c1, c2, c3 = st.columns(3)
    c1.metric("Records (PO blocks)", len(records))
    c2.metric("Orchestrator rounds", len(rounds_list))
    c3.metric("Still missing", len(final_missing),
              delta=f"{final_missing}" if final_missing else "none",
              delta_color="inverse")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_header, tab_records, tab_invoice, tab_lines, tab_pipeline = st.tabs([
    "Header", "Records", "Invoice Rows", "Line Items", "Pipeline Detail"
])

# ── Tab 1: Header ─────────────────────────────────────────────────────────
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
            tok  = load_json(tok_p)
            np_  = len(tok.get("pages", [])) if tok else "?"
            nw_  = sum(len(p.get("words", [])) for p in tok.get("pages", [])) if tok else "?"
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

        st.markdown("**Merged plan** (chunkedplusa + stat_agent_six)")
        mp = merged_plan_for(pdf_path)
        if mp.exists():
            mp_data = load_json(mp)
            nlm = len(mp_data.get("layouts", [])) if mp_data else "?"
            st.success(f"{nlm} layouts")
            st.code(str(mp.relative_to(ROOT)), language=None)
            with st.expander("View merged plan JSON"):
                if mp_data:
                    for lay in mp_data.get("layouts", []):
                        pages = lay.get("page_scope", {}).get("pages", [])
                        st.text(f"  {lay.get('name','?')}: pages {pages}")
        else:
            st.warning("Not yet generated.")

        st.markdown("**stat_agent_six plans**")
        sp_dir = stat_plans_dir_for(pdf_path)
        if sp_dir.exists():
            plans = sorted(sp_dir.glob("*.json"))
            plans = [p for p in plans if "_plan_" in p.name]
            if plans:
                for pp in plans:
                    pd_ = load_json(pp)
                    fc  = sum(len(l.get("fields", {})) for l in (pd_ or {}).get("layouts", []))
                    st.text(f"  {pp.name}  ({fc} fields)")
            else:
                st.warning("No plan JSONs found yet.")
        else:
            st.warning("Not yet generated.")

    with col_r:
        st.markdown("**Extraction** (after merge)")
        ep = extraction_for(pdf_path)
        if ep.exists():
            ed   = load_json(ep)
            ef_  = ed.get("fields", {}) if ed else {}
            er_  = ed.get("records", []) if ed else []
            nf_  = sum(1 for v in ef_.values() if v)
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
