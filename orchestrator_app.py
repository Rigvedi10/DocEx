"""
orchestrator_app.py

Streamlit dashboard for orchestrator run results.
Shows: round-by-round coverage, LLM patches (before/after), final extraction.

Usage:
    streamlit run orchestrator_app.py
"""

import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Orchestrator Dashboard", layout="wide")
st.title("Orchestrator Dashboard")

# Persist loaded state across reruns
if "results_loaded" not in st.session_state:
    st.session_state.results_loaded = False
if "stages_dir" not in st.session_state:
    st.session_state.stages_dir = "stages"
if "result_path" not in st.session_state:
    st.session_state.result_path = "result_gp.json"
if "report_path" not in st.session_state:
    st.session_state.report_path = "coverage_report.json"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def to_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def find_rounds(stages_dir: str) -> List[str]:
    if not os.path.isdir(stages_dir):
        return []
    rounds = sorted(
        [d for d in os.listdir(stages_dir) if d.startswith("round_")],
        key=lambda x: int(x.split("_")[1]),
    )
    if os.path.isdir(os.path.join(stages_dir, "final")):
        rounds.append("final")
    return rounds


# ---------------------------------------------------------------------------
# Sidebar — run config
# ---------------------------------------------------------------------------

st.sidebar.header("Run Orchestrator")

plan_file   = st.sidebar.file_uploader("Plan JSON", type=["json"])
tokens_file = st.sidebar.file_uploader("Tokens JSON", type=["json"])

llm_provider = st.sidebar.selectbox("LLM Provider", ["openai (Groq)", "ollama"])
api_key      = st.sidebar.text_input("API Key (Groq/OpenAI)", type="password")
base_url     = st.sidebar.text_input("Base URL", value="https://api.groq.com/openai/v1")
llm_model    = st.sidebar.text_input("Model", value="llama-3.1-8b-instant")
max_rounds   = st.sidebar.slider("Max rounds", 1, 5, 3)

stages_dir_input = st.sidebar.text_input("Stages output dir", value="stages")
result_out       = st.sidebar.text_input("Result output file", value="result_orchestrator.json")

run_btn = st.sidebar.button("Run Orchestrator", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# OR: load existing results
# ---------------------------------------------------------------------------

st.sidebar.divider()
st.sidebar.header("Load Existing Results")
stages_dir_load  = st.sidebar.text_input("Stages dir to load", value="stages")
result_load      = st.sidebar.text_input("Result JSON to load", value="result_gp.json")
report_load      = st.sidebar.text_input("Coverage report JSON", value="coverage_report.json")
load_btn         = st.sidebar.button("Load Results", use_container_width=True)

if load_btn:
    st.session_state.results_loaded = True
    st.session_state.stages_dir   = stages_dir_load
    st.session_state.result_path  = result_load
    st.session_state.report_path  = report_load

# ---------------------------------------------------------------------------
# Run orchestrator
# ---------------------------------------------------------------------------

if run_btn:
    if not plan_file or not tokens_file:
        st.sidebar.error("Upload both plan.json and tokens.json first.")
    else:
        tmp = tempfile.mkdtemp(prefix="orch_app_")
        plan_path   = os.path.join(tmp, "plan.json")
        tokens_path = os.path.join(tmp, "tokens.json")
        with open(plan_path, "wb") as f:
            f.write(plan_file.getbuffer())
        with open(tokens_path, "wb") as f:
            f.write(tokens_file.getbuffer())

        provider_arg = "openai" if "openai" in llm_provider else "ollama"
        env = os.environ.copy()
        if api_key:
            env["GROQ_API_KEY"] = api_key
            env["OPENAI_API_KEY"] = api_key
        env["OPENAI_BASE_URL"] = base_url
        env["LLM_PROVIDER"]    = provider_arg
        env["LLM_MODEL"]       = llm_model

        cmd = [
            sys.executable, "orchestrator.py",
            "--plan", plan_path,
            "--tokens", tokens_path,
            "--out", result_out,
            "--report-out", "coverage_report.json",
            "--stages-dir", stages_dir_input,
            "--max-rounds", str(max_rounds),
            "--llm-provider", provider_arg,
            "--llm-model", llm_model,
            "--openai-api-key", api_key or "",
            "--openai-base-url", base_url,
        ]

        with st.spinner("Running orchestrator…"):
            res = subprocess.run(cmd, capture_output=True, text=True, env=env)

        if res.returncode not in (0, 2):
            st.error("Orchestrator failed.")
            st.code(res.stderr[-3000:], language="text")
        else:
            st.success("Orchestrator finished.")
            st.code(res.stdout + "\n" + res.stderr[-1000:], language="text")

        # auto-load results after run
        st.session_state.results_loaded = True
        st.session_state.stages_dir  = stages_dir_input
        st.session_state.result_path = result_out
        st.session_state.report_path = "coverage_report.json"

# ---------------------------------------------------------------------------
# Load + display results
# ---------------------------------------------------------------------------

if st.session_state.results_loaded:
    stages_dir  = st.session_state.stages_dir
    result_load = st.session_state.result_path
    report_load = st.session_state.report_path

    # ── 1. Round progress summary ────────────────────────────────────────────
    st.header("Round Progress")

    rounds = find_rounds(stages_dir)
    if not rounds:
        st.warning(f"No round folders found in '{stages_dir}'.")
    else:
        progress_rows = []
        for rnd in rounds:
            cov_path = os.path.join(stages_dir, rnd, "coverage.json")
            if not os.path.exists(cov_path):
                continue
            cov = load_json(cov_path)
            failing = cov.get("failing_fields", [])
            # Use saved totals if available (from fixed orchestrator), else fall back
            total     = cov.get("total_fields") or len(cov.get("coverage", []))
            satisfied = cov.get("satisfied_count", total - len(failing))
            progress_rows.append({
                "Round": rnd,
                "Total fields": total,
                "Satisfied ✅": satisfied,
                "Locked 🔒": cov.get("locked_count", "—"),
                "Failing ❌": len(failing),
                "Coverage %": f"{100*satisfied/total:.0f}%" if total else "—",
                "Failing fields": ", ".join(failing) if failing else "✅ all clear",
            })

        if progress_rows:
            st.dataframe(pd.DataFrame(progress_rows), use_container_width=True, hide_index=True)

    # ── 2. Per-round coverage detail ─────────────────────────────────────────
    st.header("Coverage Detail per Round")

    selected_round = st.selectbox("Select round", rounds) if rounds else None

    if selected_round:
        cov_path = os.path.join(stages_dir, selected_round, "coverage.json")
        if os.path.exists(cov_path):
            cov = load_json(cov_path)
            rows = []
            for fc in cov.get("coverage", []):
                rows.append({
                    "Field": fc["field"],
                    "Kind": fc["kind"],
                    "Available": fc["available"],
                    "Extracted": fc["extracted"],
                    "Matched": fc["matched"],
                    "Missing": fc["missing"],
                    "Satisfied": "✅" if fc["satisfied"] else "❌",
                    "Candidates (sample)": ", ".join(fc.get("available_candidates", [])[:5]),
                    "Missing (sample)": ", ".join(fc.get("missing_candidates", [])[:5]),
                })
            df_cov = pd.DataFrame(rows)
            # highlight failing rows
            def highlight_row(row):
                color = "#ffcccc" if row["Satisfied"] == "❌" else ""
                return [f"background-color: {color}"] * len(row)
            st.dataframe(
                df_cov.style.apply(highlight_row, axis=1),
                use_container_width=True,
                hide_index=True,
            )

    # ── 3. LLM Patches (before / after) ──────────────────────────────────────
    st.header("LLM Patches — Before / After Plan Changes")

    patch_rounds = [r for r in rounds if r != "final"]
    for rnd in patch_rounds:
        diff_path = os.path.join(stages_dir, rnd, "patch_diff.json")
        if not os.path.exists(diff_path):
            continue
        diffs = load_json(diff_path)
        if not diffs:
            continue

        st.subheader(f"Round {rnd} patches ({len(diffs)} field(s) changed)")
        for d in diffs:
            field = d.get("field", "?")
            with st.expander(f"Field: `{field}`", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.caption("Before (original plan spec)")
                    st.json(d.get("before_spec", {}))
                with col2:
                    st.caption("After (LLM patch applied)")
                    st.json(d.get("after_spec", {}))
                st.caption("LLM proposed changes")
                st.json(d.get("llm_changes", {}))

    # ── 4. LLM Prompt & Raw Response ────────────────────────────────────────
    st.header("LLM Audit Log")

    audit_rounds = [r for r in rounds if r != "final"]
    for rnd in audit_rounds:
        audit_path = os.path.join(stages_dir, rnd, "llm_audit.json")
        if not os.path.exists(audit_path):
            continue
        audit = load_json(audit_path)
        with st.expander(f"Round {rnd} — LLM prompt & response"):
            st.caption(f"Failing fields sent to LLM: {audit.get('failing_fields', [])}")
            st.text_area("Prompt", value=audit.get("prompt", ""), height=200, disabled=True, key=f"prompt_{rnd}")
            st.text_area("Raw LLM response", value=audit.get("raw_response", ""), height=150, disabled=True, key=f"resp_{rnd}")
            st.caption("Validated patch applied")
            st.json(audit.get("validated_patch", {}))

    # ── 5. Field values per round ────────────────────────────────────────────
    st.header("Extracted Field Values — Round by Round")

    field_rounds_data: Dict[str, Dict[str, Any]] = {}
    for rnd in rounds:
        fv_path = os.path.join(stages_dir, rnd, "field_values_summary.json")
        if not os.path.exists(fv_path):
            continue
        fv = load_json(fv_path)
        for fname, info in fv.get("fields", {}).items():
            if fname not in field_rounds_data:
                field_rounds_data[fname] = {}
            vals = info.get("extracted_values", [])
            field_rounds_data[fname][rnd] = {
                "value": vals[0] if vals else "",
                "satisfied": "✅" if info.get("satisfied") else "❌",
            }

    if field_rounds_data:
        table_rows = []
        for fname, rnd_data in sorted(field_rounds_data.items()):
            row = {"Field": fname}
            for rnd in rounds:
                info = rnd_data.get(rnd, {})
                row[rnd] = f"{info.get('satisfied','—')} {info.get('value','')}"
            table_rows.append(row)
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # ── 6. Final extraction result ───────────────────────────────────────────
    st.header("Final Extraction Result")

    if os.path.exists(result_load):
        result = load_json(result_load)

        # Header fields
        fields = result.get("fields", {})
        if fields:
            st.subheader("Header fields")
            df_f = pd.DataFrame([{"Field": k, "Value": to_str(v)} for k, v in fields.items()])
            st.dataframe(df_f, use_container_width=True, hide_index=True)
            st.download_button(
                "Download header fields CSV",
                data=df_f.to_csv(index=False).encode("utf-8"),
                file_name="header_fields.csv",
                mime="text/csv",
            )

        # Hierarchical View — same as app.py
        records = result.get("records", [])
        if records:
            st.subheader(f"Hierarchical View — Parent → Child  ({len(records)} records)")

            record_sort_field = st.text_input(
                "Sort records by field", value="po_number", key="hier_sort"
            )

            def _rec_sort_key(item):
                idx, rec = item
                val = rec.get(record_sort_field.strip()) if record_sort_field.strip() else None
                if val is None:
                    return (1, idx)
                s = str(val).strip()
                digits = "".join(c for c in s if c.isdigit())
                if digits:
                    try:
                        return (0, int(digits), idx)
                    except Exception:
                        pass
                return (0, s, idx)

            sorted_records = [r for _, r in sorted(enumerate(records), key=_rec_sort_key)]

            # Account number filter
            acct_set = []
            header_acct = fields.get("account_number")
            if header_acct:
                acct_set.append(str(header_acct).strip())
            for rec in sorted_records:
                v = rec.get("account_number")
                if v and str(v).strip() not in acct_set:
                    acct_set.append(str(v).strip())

            selected_acct = None
            if acct_set:
                selected_acct = st.selectbox(
                    "Account Number", options=["All"] + acct_set, index=0, key="hier_acct"
                )
            else:
                st.caption("No account_number field found.")

            if selected_acct and selected_acct != "All":
                display_records = [
                    (i, rec) for i, rec in enumerate(sorted_records)
                    if str(rec.get("account_number", "")).strip() == selected_acct
                    or (not rec.get("account_number") and selected_acct == header_acct)
                ]
            else:
                display_records = list(enumerate(sorted_records))

            # Account metric tile
            active_acct = selected_acct if (selected_acct and selected_acct != "All") else (acct_set[0] if acct_set else None)
            if active_acct:
                st.metric("Account Number", active_acct)

            st.divider()

            for i, rec in display_records:
                po_val = rec.get("po_number") or rec.get("po_num") or f"Record {i + 1}"
                with st.expander(f"PO: {po_val}", expanded=False):
                    part_codes = rec.get("part_code_before_each") or []
                    if isinstance(part_codes, str):
                        part_codes = [part_codes]

                    scalar_items = [
                        {"field": k, "value": to_str(v)}
                        for k, v in rec.items()
                        if k != "part_code_before_each"
                        and not (isinstance(v, list) and v and all(isinstance(x, dict) for x in v))
                    ]
                    if scalar_items:
                        st.dataframe(
                            pd.DataFrame(scalar_items),
                            use_container_width=True,
                            hide_index=True,
                        )

                    for k, v in rec.items():
                        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                            st.caption(f"↳ {k}")
                            df_sub = pd.DataFrame(v)
                            if k == "line_items" and part_codes:
                                aligned = (part_codes + [""] * len(df_sub))[: len(df_sub)]
                                df_sub.insert(0, "part_nbr", aligned)
                            for c in df_sub.columns:
                                df_sub[c] = df_sub[c].apply(to_str)
                            st.dataframe(df_sub, use_container_width=True, hide_index=True)

        # Raw JSON
        st.subheader("Raw JSON")
        st.code(json.dumps(result, indent=2, ensure_ascii=False), language="json")
        st.download_button(
            "Download result JSON",
            data=json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="result.json",
            mime="application/json",
        )
    else:
        st.info(f"Result file not found: `{result_load}`")

    # ── 7. Coverage report summary ───────────────────────────────────────────
    if os.path.exists(report_load):
        st.header("Coverage Report")
        report = load_json(report_load)
        st.json({
            "max_rounds": report.get("max_rounds"),
            "min_coverage": report.get("min_coverage"),
            "llm_provider": report.get("llm_provider"),
            "llm_model": report.get("llm_model"),
            "final_missing_fields": report.get("final_missing_fields"),
        })
