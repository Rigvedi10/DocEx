"""
small_app.py — Candidate explorer for canonical schema field matching.

Shows ALL candidate extracted fields for each canonical schema field,
with individual confidence scores, bounding box locations, and
the source document rendered alongside.

Run:  streamlit run intelligent_v1/small_app.py
"""

import io, os, sys, tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intelligent_v1.general_pipeline.orchestrator import run_up_to_stage
from intelligent_v1.general_pipeline.tokenizer import pdf_to_tokens, page_lines
from intelligent_v1.schema.schema import schema_store
from intelligent_v1.layout.profile_builder import _key_score, _value_type_score, _guess_transform
from intelligent_v1.layout.confidence_scorer import compute_confidence
from intelligent_v1.validation.rule_generator import value_passes_type

# ── Config ────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Candidate Explorer", layout="wide", page_icon="🔎")

st.markdown("""<style>
div[data-testid="stMetric"] {background:#f8f9fa;border-radius:8px;padding:10px;border-left:4px solid #667eea}
.pass {color:#28a745;font-weight:bold} .warn {color:#ffc107;font-weight:bold} .fail {color:#dc3545;font-weight:bold}
</style>""", unsafe_allow_html=True)


def _cc(c):
    if c >= 0.85: return "#28a745"
    if c >= 0.60: return "#ffc107"
    return "#dc3545"


def _badge(c):
    return f"<span style='color:{_cc(c)};font-weight:bold'>{c:.0%}</span>"


# ── Sidebar: inputs ───────────────────────────────────────────────────────────

st.sidebar.title("🔎 Candidate Explorer")
st.sidebar.caption("See ALL candidates for each canonical schema field")

all_schemas = schema_store.list_all()
if not all_schemas:
    st.error("No schemas found in schema_store/. Create one first.")
    st.stop()

schema_id = st.sidebar.selectbox(
    "Canonical Schema",
    [s.schema_id for s in all_schemas],
    format_func=lambda sid: f"{sid} ({next((s.doc_info_type for s in all_schemas if s.schema_id==sid),'?')})",
)
sel_schema = schema_store.get(schema_id)

uploaded = st.sidebar.file_uploader("Upload document", type=["pdf", "csv", "xlsx", "png", "jpg", "tiff"])

if not uploaded:
    st.title("🔎 Candidate Explorer")
    st.info("Upload a document and select a schema to see all field candidates with confidences.")
    st.stop()

# ── Run pipeline ──────────────────────────────────────────────────────────────

tmp_dir = tempfile.mkdtemp()
tmp_path = os.path.join(tmp_dir, uploaded.name)
with open(tmp_path, "wb") as f:
    f.write(uploaded.getvalue())

with st.spinner("Extracting fields..."):
    data = run_up_to_stage("layout", tmp_path, doc_info_type=sel_schema.doc_info_type or "INVOICE")
    result = data.get("_result", {})
    fields = result.get("fields", {})
    fs = data.get("_fields_schema", {})

try:
    os.unlink(tmp_path)
except OSError:
    pass

# ── Header ────────────────────────────────────────────────────────────────────

st.title(f"🔎 Candidates for `{schema_id}`")
m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Schema Fields", len(sel_schema.fields))
with m2:
    st.metric("Extracted Fields", len(fields))
with m3:
    st.metric("File", uploaded.name[:30])

# ── Two columns: document left, candidates right ─────────────────────────────

doc_col, cand_col = st.columns([2, 3])

# ── Left: render document ─────────────────────────────────────────────────────

with doc_col:
    st.subheader("📄 Document")
    if uploaded.name.lower().endswith(".pdf"):
        try:
            import pdfplumber
            uploaded.seek(0)
            pdf = pdfplumber.open(io.BytesIO(uploaded.read()))
            for pi, pg in enumerate(pdf.pages[:3]):
                img = pg.to_image(resolution=130)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                st.image(buf.getvalue(), caption=f"Page {pi + 1}", use_container_width=True)
            pdf.close()
        except Exception as e:
            st.warning(f"Cannot render PDF: {e}")
    else:
        uploaded.seek(0)
        try:
            text = uploaded.read().decode("utf-8", errors="replace")[:3000]
            st.code(text, language=None)
        except Exception:
            st.info("Cannot preview this file type")

# ── Right: candidates per canonical field ─────────────────────────────────────

with cand_col:
    st.subheader("🏷️ Candidates per Schema Field")

    for cf in sel_schema.fields:
        ck = cf.field_key
        req_tag = "🔴" if cf.required_for_delivery else "⚪"

        # Score ALL extracted fields against this canonical field
        candidates = []
        for src_key, raw_value in fields.items():
            raw = str(raw_value)
            ks = _key_score(src_key, ck)
            vs = _value_type_score(raw, cf.type)
            algo_score = min(1.0, ks + vs)
            passes_type = value_passes_type(raw, cf.type)

            # Get bounding box + confidence from extraction
            info = fs.get(src_key, {})
            base_conf = info.get("confidence", 0.5)
            bbox = info.get("bounding_box")

            # Multi-signal confidence
            scored = compute_confidence(
                value=raw, canonical_key=ck, canonical_type=cf.type,
                base_confidence=base_conf, source_key=src_key,
                validation_rules=cf.validation_rules,
                total_schema_fields=len(sel_schema.fields),
                matched_count=len(fields),
            )

            # Apply transform to get clean value
            tfm_type, tfm_config = _guess_transform(raw, cf.type)
            clean = raw
            if tfm_type == "regex_capture":
                import re
                m = re.search(tfm_config.get("pattern", ""), raw)
                if m:
                    clean = m.group(tfm_config.get("group", 0))
            elif tfm_type == "date_parse":
                try:
                    from datetime import datetime
                    clean = datetime.strptime(raw, tfm_config.get("input_format", "")).strftime(
                        tfm_config.get("output_format", "%Y-%m-%d"))
                except Exception:
                    pass

            candidates.append({
                "source_key": src_key,
                "raw_value": raw[:50],
                "clean_value": clean[:50],
                "key_score": round(ks, 2),
                "type_score": round(vs, 2),
                "algo_total": round(algo_score, 2),
                "passes_type": passes_type,
                "multi_conf": scored["score"],
                "signals": scored["signals"],
                "bbox": bbox,
                "transform": tfm_type or "—",
            })

        # Sort by algo_total descending
        candidates.sort(key=lambda x: -x["algo_total"])

        # Filter: only show candidates with some relevance
        relevant = [c for c in candidates if c["algo_total"] > 0.1]
        top = relevant[0] if relevant else None

        # Display
        with st.expander(
            f"{req_tag} **{ck}** ({cf.type}) — "
            f"{'`' + top['clean_value'][:30] + '`' if top else '*no match*'} "
            f"{'— ' + _badge(top['multi_conf']) if top else ''}",
            expanded=False,
        ):
            if not relevant:
                st.caption("No candidates found for this field.")
                continue

            # Table of all candidates
            rows = []
            for i, c in enumerate(relevant[:15]):
                rows.append({
                    "#": i + 1,
                    "Source Key": c["source_key"][:30],
                    "Value": c["clean_value"][:35],
                    "Key Score": c["key_score"],
                    "Type Score": c["type_score"],
                    "Algo Total": c["algo_total"],
                    "Type OK": "✅" if c["passes_type"] else "❌",
                    "Confidence": f"{c['multi_conf']:.0%}",
                    "Transform": c["transform"],
                    "BBox": str(c["bbox"])[:25] if c["bbox"] else "—",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Signal breakdown for top candidate
            if top:
                st.caption("**Top candidate signal breakdown:**")
                sig_parts = " | ".join(f"`{k[:12]}`={v:.0%}" for k, v in top["signals"].items())
                st.markdown(sig_parts)

    # ── Summary table ─────────────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Summary")
    summary_rows = []
    for cf in sel_schema.fields:
        ck = cf.field_key
        # Find best candidate
        best_src, best_val, best_conf = None, None, 0.0
        for src_key, raw_value in fields.items():
            raw = str(raw_value)
            ks = _key_score(src_key, ck)
            vs = _value_type_score(raw, cf.type)
            total = min(1.0, ks + vs)
            if total > best_conf and value_passes_type(raw, cf.type):
                best_conf = total
                best_src = src_key
                best_val = raw[:40]
        summary_rows.append({
            "Schema Field": ck,
            "Type": cf.type,
            "Required": "🔴" if cf.required_for_delivery else "⚪",
            "Best Match": best_src or "—",
            "Value": best_val or "—",
            "Score": f"{best_conf:.2f}" if best_src else "—",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
