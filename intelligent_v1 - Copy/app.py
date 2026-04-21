"""
app.py — Streamlit UI for the intelligent extraction pipeline.

4 pages:
  Pipeline:  Upload + doc_info_type + party_id → run stages → review session
  Screen 1:  Mapping Review — raw doc left, confidence-colored fields right
  Screen 2:  Review Queue — SLA-sorted jobs, badges, quick-approve
  Screen 3:  Profile Builder — browse/filter/create/edit/duplicate/status profiles

Run:  streamlit run intelligent_v1/app.py
"""

import copy, io, json, os, sys, tempfile, time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intelligent_v1.general_pipeline.orchestrator import run_pipeline, run_up_to_stage, STAGES
from intelligent_v1.general_pipeline.human_review import (
    create_session, get_session, list_sessions, update_field,
    bulk_accept, approve_session, reject_session, get_final_extraction,
)
from intelligent_v1.general_pipeline.store import job_store, profile_store
from intelligent_v1.general_pipeline.models import (
    ReviewJob, ReviewStatus, PartyProfile, FieldMapping, MappingOrigin,
    LayoutProfile, AnchorMapping, ProfileStatus,
)
from intelligent_v1.layout.promotion import promote_profile
from intelligent_v1.schema.schema import schema_store, CanonicalSchema, CanonicalField
from intelligent_v1.layout.profile_builder import map_to_schema, build_profile_from_review

# ── Config + theme ────────────────────────────────────────────────────────────

st.set_page_config(page_title="Intelligent Extraction", layout="wide", page_icon="🔍")

st.markdown("""<style>
.block-container {padding-top: 1.5rem;}
div[data-testid="stMetric"] {background: #f8f9fa; border-radius: 8px; padding: 12px; border-left: 4px solid #667eea;}
.stDivider {margin: 0.5rem 0;}
</style>""", unsafe_allow_html=True)

def _cc(c):
    """Confidence color."""
    if c >= 0.85: return "#28a745"
    if c >= 0.60: return "#ffc107"
    return "#dc3545"

def _conf_badge(c):
    color = _cc(c)
    return f"<span style='color:{color};font-weight:bold'>{c:.0%}</span>"

_SICONS = {"pending": "⏳", "accepted": "✅", "rejected": "❌",
           "edited": "✏️", "pending_review": "⏳", "approved": "✅"}
_PICONS = {"draft": "📝", "active": "✅", "deprecated": "🗄️"}

# Schemas auto-load from schema/schema_store/ on import — no seeding needed.

# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.image("https://img.icons8.com/fluency/48/document.png", width=40)
st.sidebar.title("Navigation")
page = st.sidebar.radio("", [
    "🚀 Pipeline", "📋 Screen 1: Mapping Review",
    "📊 Screen 2: Review Queue", "🔧 Screen 3: Profile Builder",
], label_visibility="collapsed")

profiles_list = [p for p in profile_store.list() if isinstance(p, LayoutProfile)]
st.sidebar.divider()
st.sidebar.caption(f"Profiles: {len(profiles_list)} | "
                   f"Sessions: {len(list_sessions())} | "
                   f"Queue: {job_store.count_by_status(ReviewStatus.PENDING)}")


# ═══════════════════════════════════════════════════════════════════════════════
#  PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

if page == "🚀 Pipeline":
    st.title("🚀 Document Extraction Pipeline")
    st.caption("Upload a document, specify its type and schema, then run extraction.")

    # ── Input row: doc info type, schema, party, LLM toggle ──────────────
    all_schemas = schema_store.list_all()
    schema_labels = {s.schema_id: f"{s.schema_id} (v{s.version}) — {s.doc_info_type}"
                     for s in all_schemas}

    with st.container():
        c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 1, 1])
        with c1:
            doc_info_type = st.selectbox("Document Information Type",
                                          ["INVOICE", "PO", "PACKING_LIST", "STATEMENT", "OTHER"])
        with c2:
            if all_schemas:
                # Filter schemas that match the selected doc_info_type, plus "Any"
                matching = [s for s in all_schemas
                            if s.doc_info_type.upper() == doc_info_type or not s.doc_info_type]
                other = [s for s in all_schemas if s not in matching]
                ordered = matching + other
                schema_ids = [s.schema_id for s in ordered]
                selected_schema_id = st.selectbox(
                    "Canonical Schema",
                    schema_ids,
                    format_func=lambda sid: schema_labels.get(sid, sid),
                )
            else:
                selected_schema_id = None
                st.info("No schemas in schema_store/. Create one below.")
        with c3:
            party_id = st.text_input("Party ID", placeholder="e.g. acme_corp")
        with c4:
            skip_llm = st.toggle("Skip LLM field extraction", value=True,
                                  help="Skip Ollama call for stage 7 field repair")
        with c5:
            skip_llm_match = st.toggle("Skip LLM matching", value=True,
                                        help="Skip Ollama call for canonical field matching")

    # ── Schema quick-create (if none exist) ──────────────────────────────
    if not all_schemas:
        with st.expander("Create a Schema"):
            with st.form("quick_schema"):
                qs_id = st.text_input("Schema ID", value="standard_invoice")
                qs_dit = st.selectbox("Doc Info Type", ["INVOICE", "PO", "PACKING_LIST", "STATEMENT"])
                qs_fields_str = st.text_area(
                    "Fields (one per line: field_key,type,required)",
                    value="invoice_number,string,true\ninvoice_date,date,true\ntotal,currency,true",
                )
                if st.form_submit_button("Create Schema"):
                    fields = []
                    for line in qs_fields_str.strip().split("\n"):
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 2:
                            fields.append(CanonicalField(
                                field_key=parts[0], type=parts[1],
                                required_for_delivery=parts[2].lower() == "true" if len(parts) > 2 else False,
                            ))
                    schema_store.save(CanonicalSchema(
                        schema_id=qs_id, doc_info_type=qs_dit, fields=fields))
                    st.success(f"Created schema '{qs_id}' with {len(fields)} fields")
                    st.rerun()

    uploaded = st.file_uploader("Upload document",
        type=["pdf", "csv", "tsv", "xlsx", "xls", "png", "jpg", "tiff", "txt"])

    if uploaded:
        tmp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp_dir, uploaded.name)
        with open(tmp_path, "wb") as f:
            f.write(uploaded.getvalue())
        persist_dir = Path(__file__).parent / "review_sessions" / "uploads"
        persist_dir.mkdir(parents=True, exist_ok=True)
        persist_path = persist_dir / uploaded.name
        persist_path.write_bytes(uploaded.getvalue())

        ctx = {"doc_info_type": doc_info_type}
        if party_id:
            ctx["submitter"] = party_id

        # Load the selected canonical schema for field mapping
        sel_schema = schema_store.get(selected_schema_id) if selected_schema_id else None

        # ── Progress-tracked pipeline ─────────────────────────────────
        progress = st.progress(0, text="Starting pipeline...")
        t0 = time.time()
        stages = None
        try:
            from intelligent_v1.general_pipeline.orchestrator import run_up_to_stage as _up
            from intelligent_v1.general_pipeline.human_review import create_session as _cs
            from intelligent_v1.general_pipeline.llm_phases import Tokens as _Tk

            progress.progress(10, text="Stage 1-2: Tokenizing & classifying...")
            data = _up("classify", tmp_path, **ctx)

            progress.progress(25, text="Stage 3: Identifying party...")
            data = _up("party_id", tmp_path, **ctx)

            progress.progress(35, text="Stage 4: Resolving profile...")
            data = _up("profile", tmp_path, **ctx)

            progress.progress(50, text="Stage 5: Extracting fields...")
            data = _up("layout", tmp_path, **ctx)

            if not skip_llm:
                progress.progress(70, text="Stage 7: LLM audit & repair...")
                data = _up("llm", tmp_path, **ctx)

            progress.progress(80, text="Building schema mapping...")

            result = data.get("_result", {})
            recs = result.get("records", [])
            rc = len(recs) if isinstance(recs, list) else sum(len(v) for v in recs.values())
            fields = result.get("fields", {})
            fs = data.get("_fields_schema", {})

            # ── Map fields: use saved profile if available, else algo ──
            mapped_fields = {}
            profile_used = None
            if sel_schema:
                # Check if a saved profile exists for this party + doc type
                from intelligent_v1.general_pipeline.models import LayoutProfile as _LP
                saved = [p for p in profile_store.list()
                         if isinstance(p, _LP)
                         and p.party_id.lower() == (party_id or "").lower()
                         and (p.doc_info_type or "").upper() == doc_info_type.upper()
                         and p.anchor_mappings]
                if saved:
                    profile_used = saved[-1]
                    progress.progress(85, text=f"Applying saved profile: {profile_used.profile_id}...")
                    from intelligent_v1.layout.profile_applier import apply_profile
                    td_for_apply = data.get("_tokens", {})
                    applied = apply_profile(profile_used, td_for_apply)
                    for ck, info in applied.items():
                        mapped_fields[ck] = {
                            "value": info.get("value"),
                            "raw_value": info.get("value"),
                            "raw_source": info.get("source_key", ck),
                            "confidence": info.get("confidence", 0.8),
                            "bounding_box": None,
                            "transform_type": None,
                            "transform_config": {},
                            "required": any(f.field_key == ck and f.required_for_delivery
                                            for f in sel_schema.fields),
                            "canonical_type": next((f.type for f in sel_schema.fields
                                                    if f.field_key == ck), "string"),
                            "strategy": info.get("strategy", ""),
                        }
                    progress.progress(90, text="Profile applied!")
                elif fields:
                    progress.progress(85, text="No saved profile — using algo mapping...")
                    from intelligent_v1.layout.profile_builder import map_to_schema
                    mapped_fields = map_to_schema(sel_schema, fields, fs,
                                                   skip_llm_matching=skip_llm_match)
                    progress.progress(90, text="Schema mapping complete...")

            stages = {
                "phase0": {"name": "Classification", "file_type": data.get("_ftype", "?"),
                           "doc_type": data.get("_doc_type", "?"), "doc_info_type": doc_info_type,
                           "filename": Path(tmp_path).name},
                "phase1_party": data.get("_party", {"party_id": party_id or None}),
                "phase1_profile": ({"profile_id": data["_profile"].profile_id,
                                    "strategy": data.get("_resolution_strategy", "")}
                                   if data.get("_profile") else {"matched": False}),
                "phase2": {"name": "Extraction", "fields_count": len(fields),
                           "records_count": rc},
                "phase3_audit": data.get("_audit", {"name": "LLM", "skipped": skip_llm}),
                "phase3_repair": {"name": "LLM Repair", "skipped": True},
                "phase4": {"name": "Summary", "fields_count": len(fields),
                           "records_count": rc},
                "tokens": data.get("_tokens_used", _Tk().to_dict()),
                "elapsed": round(time.time() - t0, 2),
                "extraction": {k: v for k, v in result.items() if not k.startswith("_")},
                "fields_schema": fs,
                "source_filepath": str(persist_path),
                "mapped_fields": mapped_fields,
                "schema_id": selected_schema_id,
                "profile_used": profile_used.profile_id if profile_used else None,
            }
            review = _cs(stages)
            stages["review"] = {"session_id": review["session_id"],
                                "status": review["status"],
                                "field_count": len(review["fields"])}

            progress.progress(100, text="Done!")
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            import traceback; st.code(traceback.format_exc())
        finally:
            try: os.unlink(tmp_path)
            except: pass

        if stages:
            extraction = stages.get("extraction", {})
            tokens = stages.get("tokens", {})
            review = stages.get("review", {})
            ph0 = stages.get("phase0", {})

            mapped = stages.get("mapped_fields", {})
            schema_id_used = stages.get("schema_id", "")

            pu = stages.get("profile_used")
            if pu:
                st.success(f"Using saved profile **{pu}** — values extracted via anchor lookup")
            else:
                st.info("No saved profile — using algorithmic best-guess mapping. Correct values in Screen 1 to build a profile.")

            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1: st.metric("Type", f"{ph0.get('file_type','?')} / {ph0.get('doc_info_type','?')}")
            with mc2: st.metric("Fields Mapped", f"{sum(1 for v in mapped.values() if v.get('value'))}/{len(sel_schema.fields) if sel_schema else '?'}")
            with mc3: st.metric("Records", stages.get("phase4", {}).get("records_count", 0))
            with mc4: st.metric("Elapsed", f"{stages.get('elapsed', 0)}s")

            tabs = st.tabs(["📋 Schema Fields", "📊 Stages", "📦 Records", "🔗 Review", "🔎 All Raw Fields"])

            # ── Tab 1: Schema-mapped fields ONLY ─────────────────────
            with tabs[0]:
                if sel_schema and mapped:
                    st.caption(f"Schema: **{schema_id_used}** — showing only canonical fields")
                    for cf in sel_schema.fields:
                        ck = cf.field_key
                        info = mapped.get(ck, {})
                        val = info.get("value")
                        if val:
                            conf = info.get("confidence", 0)
                            src = info.get("raw_source", "?")
                            req = "🔴 required" if cf.required_for_delivery else "⚪ optional"
                            signals = info.get("confidence_signals", {})
                            st.markdown(
                                f"**{ck}** = `{str(val)[:80]}` {_conf_badge(conf)} "
                                f"<small style='color:gray'>← {src} | {req}</small>",
                                unsafe_allow_html=True)
                            # Show signal breakdown as a compact line
                            if signals:
                                parts = " | ".join(f"{k[:8]}={v:.0%}" for k, v in signals.items())
                                st.caption(f"Signals: {parts}")
                        else:
                            if cf.required_for_delivery:
                                st.markdown(f"**{ck}** = ❌ *not found* 🔴 required",
                                            unsafe_allow_html=True)
                            else:
                                st.markdown(f"**{ck}** = ⚪ *not found (optional)*")
                elif not sel_schema:
                    st.info("No schema selected — showing all extracted fields")
                    for k, v in extraction.get("fields", {}).items():
                        st.markdown(f"**{k}** = `{str(v)[:80]}`")
                else:
                    st.warning("No fields could be mapped to the schema")

            with tabs[1]:
                for k in ["phase0", "phase1_party", "phase1_profile", "phase2", "phase3_audit", "phase4"]:
                    d = stages.get(k)
                    if d:
                        with st.expander(k, expanded=(k == "phase0")): st.json(d)
            with tabs[2]:
                recs = extraction.get("records", [])
                if isinstance(recs, list):
                    for sec in recs[:10]:
                        if isinstance(sec, dict) and "line_items" in sec and sec["line_items"]:
                            st.dataframe(pd.DataFrame(sec["line_items"]), use_container_width=True, hide_index=True)
            with tabs[3]:
                sid = review.get("session_id")
                if sid:
                    st.success(f"Session **{sid}** created — go to Screen 1 to review")
                    st.session_state["active_session"] = sid
            with tabs[4]:
                st.caption(f"All {len(extraction.get('fields', {}))} raw extracted fields (before schema mapping)")
                for k, v in sorted(extraction.get("fields", {}).items()):
                    fs_info = stages.get("fields_schema", {}).get(k, {})
                    conf = fs_info.get("confidence", 0)
                    st.markdown(f"`{k}` = `{str(v)[:70]}` {_conf_badge(conf)}", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  SCREEN 1: Mapping Review — full doc + dropdown edit + highlight tracing
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📋 Screen 1: Mapping Review":
    st.title("📋 Mapping Review")
    sessions = list_sessions()
    if not sessions:
        st.info("No sessions. Upload a document in the Pipeline tab first.")
    else:
        active = st.session_state.get("active_session", "")
        opts = [s["session_id"] for s in sessions]
        idx = opts.index(active) if active in opts else 0
        def _fmt_session(sid):
            s = next((x for x in sessions if x["session_id"] == sid), {})
            schema = s.get("schema_id", "")
            tag = f" [{schema}]" if schema else " [no schema]"
            return f"{sid} — {s.get('filename','?')}{tag} ({s.get('field_count',0)} fields)"
        sid = st.selectbox("Session", opts, index=idx, format_func=_fmt_session)
        session = get_session(sid)
        if session:
            doc = session.get("document", {})
            st.markdown(f"**{doc.get('filename','?')}** | "
                        f"`{doc.get('file_type','?')}` / `{doc.get('doc_info_type','')}` | "
                        f"{_SICONS.get(session['status'],'?')} {session['status']}")

            ba1, ba2, _ = st.columns([1, 1, 2])
            with ba1:
                thr = st.slider("Bulk threshold", 0.5, 1.0, 0.90, 0.05)
                if st.button("⚡ Bulk Accept", type="primary"):
                    n = bulk_accept(sid, thr); st.success(f"Accepted {n}"); st.rerun()

            st.divider()

            # ── Build value index: all unique values from the extraction ──────
            extraction = session.get("extraction", {})
            all_values = set()
            ext_fields = extraction.get("fields", {})
            for v in ext_fields.values():
                sv = str(v).strip()
                if sv and len(sv) < 100:
                    all_values.add(sv)
            # Also add record values (PO numbers, line item values, etc.)
            for rec in extraction.get("records", []):
                if isinstance(rec, dict):
                    for k, v in rec.items():
                        if isinstance(v, list):
                            for row in v:
                                if isinstance(row, dict):
                                    for rv in row.values():
                                        sv = str(rv).strip()
                                        if sv and len(sv) < 80:
                                            all_values.add(sv)
                        elif k != "block_id":
                            sv = str(v).strip()
                            if sv and len(sv) < 80:
                                all_values.add(sv)
            all_values_sorted = sorted(all_values)

            # ── Build page text index for highlighting ────────────────────────
            src = session.get("source_filepath", "")
            page_texts = []  # [(page_num, text_lines)]
            if src and Path(src).exists() and src.lower().endswith(".pdf"):
                try:
                    from intelligent_v1.general_pipeline.tokenizer import pdf_to_tokens, page_lines as _pl
                    _td = pdf_to_tokens(src)
                    for pi, pg in enumerate(_td.get("pages", [])):
                        lines = _pl(pg)
                        page_texts.append((pi + 1, lines))
                except Exception:
                    pass

            def _find_value_page(value):
                """Find which page a value appears on. Returns (page_num, line_idx) or None."""
                if not value or not page_texts:
                    return None
                target = str(value).strip()
                for pnum, lines in page_texts:
                    for li, line in enumerate(lines):
                        if target in line or target.replace(",", "") in line.replace(",", ""):
                            return (pnum, li)
                return None

            # ── Track which value to highlight ────────────────────────────────
            if "highlight_value" not in st.session_state:
                st.session_state["highlight_value"] = None
            if "highlight_page" not in st.session_state:
                st.session_state["highlight_page"] = 1

            highlight_val = st.session_state.get("highlight_value")
            highlight_page = st.session_state.get("highlight_page", 1)

            # ── Two columns: document LEFT, fields RIGHT ──────────────────────
            doc_col, field_col = st.columns([1, 1])

            with doc_col:
                st.subheader("📄 Document")
                if src and Path(src).exists() and src.lower().endswith(".pdf"):
                    try:
                        import pdfplumber
                        pdf = pdfplumber.open(src)
                        n_pages = len(pdf.pages)

                        # Page selector — jump to highlighted page
                        show_page = st.number_input(
                            "Page", min_value=1, max_value=n_pages,
                            value=min(highlight_page, n_pages), key="doc_page")

                        # Render the selected page
                        pg = pdf.pages[show_page - 1]
                        img = pg.to_image(resolution=150)
                        buf = io.BytesIO()
                        img.save(buf, format="PNG")
                        st.image(buf.getvalue(), caption=f"Page {show_page} of {n_pages}",
                                 use_container_width=True)

                        # Show text of this page with highlighting
                        if page_texts and show_page <= len(page_texts):
                            pnum, lines = page_texts[show_page - 1]
                            st.markdown("**Page text:**")
                            for line in lines:
                                if highlight_val and (highlight_val in line or
                                        highlight_val.replace(",", "") in line.replace(",", "")):
                                    # Highlight the matched portion
                                    import html as _html
                                    safe = _html.escape(line)
                                    hl = _html.escape(highlight_val)
                                    safe = safe.replace(hl,
                                        f"<mark style='background:#fef08a;padding:1px 3px;border-radius:2px'>{hl}</mark>")
                                    st.markdown(f"<code style='font-size:12px'>{safe}</code>",
                                                unsafe_allow_html=True)
                                else:
                                    st.caption(line[:120])

                        pdf.close()
                    except Exception as e:
                        st.warning(f"Cannot render: {e}")
                elif src and Path(src).exists():
                    text = Path(src).read_text(encoding="utf-8", errors="replace")
                    if highlight_val:
                        import html as _html
                        safe = _html.escape(text[:5000])
                        hl = _html.escape(highlight_val)
                        safe = safe.replace(hl,
                            f"<mark style='background:#fef08a'>{hl}</mark>")
                        st.markdown(f"<pre style='font-size:12px;white-space:pre-wrap'>{safe}</pre>",
                                    unsafe_allow_html=True)
                    else:
                        st.code(text[:5000], language=None)
                else:
                    st.info("No preview available")

            # ── Generate AI reasoning for each field (once, cached) ────────
            reasoning_key = f"reasoning_{sid}"
            if reasoning_key not in st.session_state:
                reasons = {}
                for f in session.get("fields", []):
                    fk = f["field_key"]
                    src = f.get("raw_source") or "unknown"
                    val = f.get("raw_value") or "(empty)"
                    conf = f.get("confidence", 0)
                    ctype = f.get("canonical_type", "string")
                    # Build a human-readable explanation from metadata
                    parts = []
                    if src and src != fk:
                        parts.append(f"Matched source field `{src}` to canonical field `{fk}`")
                    else:
                        parts.append(f"Direct key match for `{fk}`")
                    if ctype == "currency" and ("$" in str(val) or "," in str(val)):
                        parts.append("Value looks like a currency amount — stripped formatting")
                    elif ctype == "date":
                        parts.append("Value recognized as a date — may need format normalization")
                    if conf >= 0.85:
                        parts.append(f"High confidence ({conf:.0%}) — auto-accepted")
                    elif conf >= 0.6:
                        parts.append(f"Medium confidence ({conf:.0%}) — review recommended")
                    else:
                        parts.append(f"Low confidence ({conf:.0%}) — likely needs manual correction")
                    if not val or val == "(empty)" or val == "None":
                        parts = [f"No value found for `{fk}` — field may not exist in this document"]
                    reasons[fk] = ". ".join(parts) + "."
                # Try a single small LLM call to improve reasoning (optional, non-blocking)
                try:
                    from intelligent_v1.general_pipeline.llm_phases import make_client, llm_call, parse_json, Tokens
                    client, model = make_client()
                    if client:
                        field_summary = "\n".join(
                            f"- {f['field_key']}: source='{f.get('raw_source','?')}' value='{str(f.get('raw_value',''))[:30]}' conf={f.get('confidence',0):.0%}"
                            for f in session.get("fields", []))
                        tk = Tokens()
                        raw = llm_call(client, model,
                            f"For each field mapping below, write a one-sentence explanation of why the AI chose this value. Be specific about the source label.\n\n{field_summary}\n\nReturn JSON: {{\"field_key\": \"explanation\"}}",
                            tk, max_tok=300)
                        parsed = parse_json(raw)
                        if isinstance(parsed, dict):
                            for k, v in parsed.items():
                                if k in reasons and v:
                                    reasons[k] = str(v)
                except Exception:
                    pass  # LLM unavailable — use algorithmic reasons
                st.session_state[reasoning_key] = reasons
            reasons = st.session_state[reasoning_key]

            with field_col:
                st.subheader(f"🏷️ Schema Fields ({len(session.get('fields', []))})")

                for fi, f in enumerate(session.get("fields", [])):
                    fk = f["field_key"]
                    conf = f.get("confidence", 0)
                    status = f.get("status", "pending")
                    raw_val = f.get("raw_value", "")
                    src_key = f.get("raw_source", "")
                    color = _cc(conf)

                    # ── Card: canonical → source → value → reasoning ──────
                    st.markdown(f"""
                    <div style="background:white;border:1px solid #e5e7eb;border-radius:8px;
                                padding:12px;border-left:4px solid {color};margin-bottom:4px">
                      <div style="font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:0.5px">
                        Canonical Field</div>
                      <div style="font-size:16px;font-weight:700;color:#0f172a;font-family:monospace">
                        {_SICONS.get(status,'?')} {fk}</div>
                      <div style="font-size:12px;color:#64748b;margin-top:6px">
                        <b>Source:</b> <code>{src_key or '—'}</code>
                        &nbsp;→&nbsp; <code>{str(raw_val)[:50] or '(empty)'}</code>
                      </div>
                      <div style="height:4px;background:#e5e7eb;border-radius:2px;margin:8px 0">
                        <div style="height:4px;border-radius:2px;width:{int(conf*100)}%;background:{color}"></div>
                      </div>
                      <div style="font-size:11px;color:#94a3b8;text-align:right">{conf:.0%}</div>
                    </div>""", unsafe_allow_html=True)

                    # AI reasoning
                    reason = reasons.get(fk, "")
                    if reason:
                        st.caption(f"💡 {reason}")

                    if f.get("edited_value"):
                        st.success(f"✏️ Edited → {f['edited_value']}")

                    if status == "pending":
                        tc1, tc2 = st.columns([1, 4])
                        with tc1:
                            if st.button("✅ Accept", key=f"a{fi}"):
                                update_field(sid, fk, "accept"); st.rerun()
                        with tc2:
                            if st.button("🔍 Show in doc", key=f"trace_{fi}"):
                                loc = _find_value_page(raw_val)
                                st.session_state["highlight_value"] = str(raw_val)
                                st.session_state["highlight_page"] = loc[0] if loc else 1
                                st.rerun()

                        # Dropdown with all extracted values
                        dropdown_opts = ["(keep current)", "(type custom)"] + all_values_sorted
                        chosen = st.selectbox(f"Edit {fk}", dropdown_opts, key=f"dd_{fi}",
                                              label_visibility="collapsed")

                        if chosen == "(type custom)":
                            custom = st.text_input("Custom value", key=f"cust_{fi}",
                                                    placeholder="Type value...")
                            sc1, sc2 = st.columns([1, 1])
                            with sc1:
                                if custom and st.button("💾 Save", key=f"save_{fi}"):
                                    update_field(sid, fk, "edit", custom); st.rerun()
                            with sc2:
                                if custom and st.button("🔍 Find", key=f"find_{fi}"):
                                    loc = _find_value_page(custom)
                                    st.session_state["highlight_value"] = custom
                                    st.session_state["highlight_page"] = loc[0] if loc else 1
                                    st.rerun()
                        elif chosen != "(keep current)":
                            sc1, sc2 = st.columns([1, 1])
                            with sc1:
                                if st.button(f"💾 Use '{chosen[:20]}'", key=f"use_{fi}"):
                                    update_field(sid, fk, "edit", chosen); st.rerun()
                            with sc2:
                                if st.button("🔍 Show", key=f"show_{fi}"):
                                    loc = _find_value_page(chosen)
                                    st.session_state["highlight_value"] = chosen
                                    st.session_state["highlight_page"] = loc[0] if loc else 1
                                    st.rerun()

                    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

                # ── Approve button at the BOTTOM ──────────────────────────
                st.divider()
                if session["status"] == "pending_review":
                    pending_count = sum(1 for f in session["fields"] if f.get("status") == "pending")
                    if pending_count > 0:
                        st.button(f"Approve Session ({pending_count} fields still pending)",
                                  disabled=True, use_container_width=True)
                    else:
                        if st.button("✅ Approve Session", type="primary", use_container_width=True):
                            p = approve_session(sid)
                            st.success(f"Profile saved: {p['profile_id']}")
                            st.balloons()
                            st.rerun()

            if session["status"] == "approved":
                st.subheader("Final Extraction")
                final = get_final_extraction(sid)
                if final: st.json(final.get("fields", {}))


# ═══════════════════════════════════════════════════════════════════════════════
#  SCREEN 2: Review Queue
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Screen 2: Review Queue":
    st.title("📊 Review Queue")
    now = datetime.now()
    pending = job_store.list(status=ReviewStatus.PENDING)

    mc1, mc2, mc3 = st.columns(3)
    with mc1: st.metric("Pending", len(pending))
    with mc2: st.metric("Overdue", sum(1 for j in pending if j.sla_deadline < now),
                         delta=f"-{sum(1 for j in pending if j.sla_deadline < now)}" if any(j.sla_deadline < now for j in pending) else None,
                         delta_color="inverse")
    with mc3:
        rem = [(j.sla_deadline - now).total_seconds() for j in pending]
        st.metric("Avg SLA", f"{sum(rem)/len(rem)/3600:.1f}h" if rem else "—")

    if not pending:
        st.info("Queue empty.")
        if st.button("🎲 Create demo jobs"):
            for i in range(3):
                job_store.put(ReviewJob(
                    job_id=f"demo-{i+1}", party_id="acme_corp" if i < 2 else None,
                    document_id=f"doc-{i+1}",
                    ai_mappings=[FieldMapping(source_key=f"f{i}", canonical_key=f"field_{i}",
                                              confidence_threshold=0.95-i*0.2, origin=MappingOrigin.AI)],
                    sla_deadline=now + timedelta(hours=4-i*3)))
            st.rerun()
    else:
        for job in pending:
            avg = (sum(m.confidence_threshold for m in job.ai_mappings)/len(job.ai_mappings)
                   if job.ai_mappings else 0)
            rem_s = (job.sla_deadline - now).total_seconds()
            with st.container():
                l, r = st.columns([4, 1])
                with l:
                    time_str = f"**OVERDUE** ({abs(rem_s)/3600:.1f}h)" if rem_s < 0 else f"{rem_s/3600:.1f}h left"
                    st.markdown(f"**{job.job_id}** | `{job.party_id or 'unknown'}` | "
                                f"{time_str} | Conf: {_conf_badge(avg)}", unsafe_allow_html=True)
                with r:
                    if avg >= 0.85 and st.button("⚡ Approve", key=f"qa_{job.job_id}"):
                        job.status = ReviewStatus.APPROVED; job_store.put(job)
                        if job.party_id: promote_profile(job.party_id, job.ai_mappings, job.document_id)
                        st.rerun()
                st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  SCREEN 3: Profile Builder
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔧 Screen 3: Profile Builder":
    st.title("🔧 Profile Builder")

    all_lp = [p for p in profile_store.list() if isinstance(p, LayoutProfile)]

    # ── Filter bar ────────────────────────────────────────────────────────────
    st.markdown("##### 🔎 Filter Profiles")
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        f_party = st.selectbox("Party ID", ["All"] + sorted(set(p.party_id for p in all_lp)))
    with fc2:
        f_schema = st.selectbox("Schema", ["All"] + sorted(set(p.schema_id or "—" for p in all_lp)))
    with fc3:
        f_dit = st.selectbox("Doc Info Type", ["All"] + sorted(set(p.doc_info_type or "—" for p in all_lp)))
    with fc4:
        f_ft = st.selectbox("File Type", ["All"] + sorted(set(p.file_type or "—" for p in all_lp)))

    filtered = all_lp
    if f_party != "All":   filtered = [p for p in filtered if p.party_id == f_party]
    if f_schema != "All":  filtered = [p for p in filtered if (p.schema_id or "—") == f_schema]
    if f_dit != "All":     filtered = [p for p in filtered if (p.doc_info_type or "—") == f_dit]
    if f_ft != "All":      filtered = [p for p in filtered if (p.file_type or "—") == f_ft]

    # ── Profile table ─────────────────────────────────────────────────────────
    if filtered:
        rows = [{
            "Status": f"{_PICONS.get(p.status.value, '?')} {p.status.value}",
            "Party": p.party_id, "Doc Info": p.doc_info_type or "—",
            "File": p.file_type or "—", "Schema": p.schema_id or "—",
            "Anchors": len(p.anchor_mappings),
            "Version": p.version,
            "Updated": p.last_updated.strftime("%Y-%m-%d %H:%M") if p.last_updated else "—",
        } for p in filtered]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No profiles match the filters.")

    st.divider()

    # ── Profile detail / editor ───────────────────────────────────────────────
    if filtered:
        st.markdown("##### 📝 Profile Detail")
        pids = [f"{p.profile_id} ({p.party_id})" for p in filtered]
        sel_idx = st.selectbox("Select profile", range(len(pids)), format_func=lambda i: pids[i])
        sel = filtered[sel_idx]

        # Status + actions bar
        st.markdown(f"**{sel.profile_id}** v{sel.version} — "
                    f"{_PICONS.get(sel.status.value,'')} **{sel.status.value.upper()}** | "
                    f"Party: `{sel.party_id}` | Schema: `{sel.schema_id}` | "
                    f"DIT: `{sel.doc_info_type}` | FT: `{sel.file_type}`")

        ac1, ac2, ac3, ac4 = st.columns(4)
        with ac1:
            if sel.status != ProfileStatus.ACTIVE:
                if st.button("✅ Activate", key="act_prof"):
                    sel.status = ProfileStatus.ACTIVE; sel.last_updated = datetime.now()
                    profile_store.put(sel); st.rerun()
        with ac2:
            if sel.status != ProfileStatus.DRAFT:
                if st.button("📝 Set Draft", key="draft_prof"):
                    sel.status = ProfileStatus.DRAFT; sel.last_updated = datetime.now()
                    profile_store.put(sel); st.rerun()
        with ac3:
            if sel.status != ProfileStatus.DEPRECATED:
                if st.button("🗄️ Deprecate", key="dep_prof"):
                    sel.status = ProfileStatus.DEPRECATED; sel.last_updated = datetime.now()
                    profile_store.put(sel); st.rerun()
        with ac4:
            dup_id = st.text_input("", placeholder="New party ID...", key="dup_id",
                                    label_visibility="collapsed")
            if st.button("📋 Duplicate", key="dup_btn") and dup_id:
                new_p = sel.model_copy(deep=True)
                new_p.party_id = dup_id
                new_p.profile_id = f"{dup_id}_{sel.doc_info_type or 'doc'}_{datetime.now().strftime('%H%M%S')}"
                new_p.status = ProfileStatus.DRAFT
                new_p.created_at = datetime.now()
                new_p.last_updated = datetime.now()
                for am in new_p.anchor_mappings:
                    am.confidence *= 0.9  # duplicated = slightly less confident
                profile_store.put(new_p)
                st.success(f"Duplicated to **{new_p.profile_id}**"); st.rerun()

        # ── Anchor mappings with context ──────────────────────────────────
        st.markdown("**Anchor Mappings** (raw field → canonical field + how to find it)")
        if sel.anchor_mappings:
            for ai, am in enumerate(sel.anchor_mappings):
                ctx = am.anchor_context
                ctx_label = ""
                if ctx:
                    ctx_label = f' — 📍 {ctx.label_position}: "{ctx.label_text}"' if ctx.label_text else ""
                with st.expander(
                    f"`{am.source_key}` → `{am.canonical_key}` "
                    f"{_conf_badge(am.confidence)}{ctx_label}",
                    expanded=False,
                ):
                    # Anchor context display
                    if ctx:
                        st.markdown("**Anchor Context** (how to find this value in any doc from this party)")
                        cc1, cc2 = st.columns(2)
                        with cc1:
                            st.markdown(f"- **Label:** `{ctx.label_text or '—'}`")
                            st.markdown(f"- **Position:** {ctx.label_position or '—'}")
                            st.markdown(f"- **Page:** {ctx.page_number}")
                            st.markdown(f"- **Region:** {ctx.region or '—'}")
                        with cc2:
                            st.markdown(f"- **Row:** `{(ctx.row_text or '')[:80]}`")
                            st.markdown(f"- **Nearby:** {', '.join(f'`{t}`' for t in ctx.nearby_tokens)}")
                            if am.bounding_box:
                                st.markdown(f"- **BBox:** `{am.bounding_box}`")
                    elif am.bounding_box:
                        st.caption(f"BBox: {am.bounding_box} (no text anchor inferred)")
                    else:
                        st.caption("No anchor context (manually added)")

                    # Editable fields
                    ec1, ec2, ec3 = st.columns(3)
                    with ec1:
                        new_src = st.text_input("Source Key", value=am.source_key, key=f"src_{ai}")
                    with ec2:
                        new_can = st.text_input("Canonical Key", value=am.canonical_key, key=f"can_{ai}")
                    with ec3:
                        new_tfm = st.selectbox("Transform", ["None", "regex_capture", "date_parse", "strip_currency",
                                               "lookup_table", "arithmetic", "slice"],
                                               index=["None", "regex_capture", "date_parse", "strip_currency",
                                                      "lookup_table", "arithmetic", "slice"
                                                      ].index(am.transform_type or "None"),
                                               key=f"tfm_{ai}")
                    sc1, sc2 = st.columns([1, 1])
                    with sc1:
                        if st.button("💾 Save", key=f"save_am_{ai}"):
                            am.source_key = new_src
                            am.canonical_key = new_can
                            am.transform_type = new_tfm if new_tfm != "None" else None
                            sel.last_updated = datetime.now()
                            profile_store.put(sel); st.success("Updated"); st.rerun()
                    with sc2:
                        if st.button("🗑️ Delete", key=f"del_am_{ai}"):
                            sel.anchor_mappings.pop(ai)
                            sel.last_updated = datetime.now()
                            profile_store.put(sel); st.rerun()
        else:
            st.caption("No anchor mappings yet.")

        # Add new mapping
        st.markdown("**Add Mapping**")
        with st.form(f"add_am_{sel.profile_id}"):
            nc1, nc2, nc3, nc4 = st.columns(4)
            with nc1: new_src = st.text_input("Source Key (from doc)")
            with nc2: new_can = st.text_input("Canonical Key (schema field)")
            with nc3: new_tfm = st.selectbox("Transform", ["None", "regex_capture", "date_parse", "strip_currency",
                                              "lookup_table", "arithmetic", "slice"])
            with nc4: new_conf = st.slider("Confidence", 0.0, 1.0, 0.80)
            if st.form_submit_button("➕ Add Mapping"):
                if new_src and new_can:
                    sel.anchor_mappings.append(AnchorMapping(
                        source_key=new_src, canonical_key=new_can,
                        confidence=new_conf,
                        transform_type=new_tfm if new_tfm != "None" else None,
                    ))
                    sel.last_updated = datetime.now()
                    profile_store.put(sel)
                    st.success(f"Added `{new_src}` → `{new_can}`"); st.rerun()

        # Min confidences
        if sel.min_confidences:
            with st.expander("Minimum Confidences"):
                st.json(sel.min_confidences)

        # Validation rules per field — editable inline
        st.markdown("**Validation Rules** (per canonical field)")
        # Collect all canonical keys from anchor mappings
        all_canonical_keys = sorted(set(
            am.canonical_key for am in sel.anchor_mappings
        ))
        # Also include any keys that already have rules
        for fk in sel.validation_rules:
            if fk not in all_canonical_keys:
                all_canonical_keys.append(fk)

        if all_canonical_keys:
            for fk in all_canonical_keys:
                rules = sel.validation_rules.get(fk, [])
                rules_str = ", ".join(rules) if rules else "(none)"
                rc1, rc2, rc3 = st.columns([2, 3, 1])
                with rc1:
                    st.markdown(f"`{fk}`")
                with rc2:
                    st.caption(rules_str)
                with rc3:
                    if rules and st.button("🗑️", key=f"delrule_{fk}", help=f"Clear rules for {fk}"):
                        sel.validation_rules.pop(fk, None)
                        sel.last_updated = datetime.now()
                        profile_store.put(sel); st.rerun()
        else:
            st.caption("No anchor mappings — add mappings first.")

        with st.form(f"add_val_{sel.profile_id}"):
            vc1, vc2 = st.columns(2)
            with vc1:
                field_options = all_canonical_keys + ["(other)"]
                vr_pick = st.selectbox("Canonical Field", field_options, key="vr_pick")
                vr_custom = st.text_input("Or type field name", key="vr_custom",
                                           placeholder="Only if (other) selected")
            with vc2:
                st.caption("Available rules: `presence`, `format_numeric`, `format_iso8601`, "
                           "`range_positive`, `range_non_negative`, `regex:<pattern>`")
                vr_rules = st.text_input("Rules (comma-separated)", key="vr_rules",
                                          placeholder="e.g. range_positive, format_numeric")
            if st.form_submit_button("➕ Add Validation Rules"):
                vr_field = vr_custom.strip() if vr_pick == "(other)" and vr_custom else vr_pick
                if vr_field and vr_field != "(other)" and vr_rules:
                    rules_list = [r.strip() for r in vr_rules.split(",") if r.strip()]
                    sel.validation_rules[vr_field] = sel.validation_rules.get(vr_field, []) + rules_list
                    sel.last_updated = datetime.now()
                    profile_store.put(sel)
                    st.success(f"Added rules to `{vr_field}`: {rules_list}"); st.rerun()

    st.divider()

    # ── Generate profile from session ─────────────────────────────────────────
    st.markdown("##### 🤖 Auto-Generate Profile from Extraction")
    sessions = list_sessions()
    usable = [s for s in sessions if s.get("status") in ("approved", "pending_review")]
    if usable:
        sel_sid = st.selectbox("Session", [s["session_id"] for s in usable],
                               format_func=lambda s: f"{s} — {next((x['filename'] for x in usable if x['session_id']==s),'?')}",
                               key="gen_session")
        session = get_session(sel_sid)
        if session:
            gc1, gc2, gc3 = st.columns(3)
            with gc1: gp = st.text_input("Party ID", value=session.get("party", {}).get("party_id") or "", key="gp")
            with gc2: gd = st.selectbox("Doc Info Type", ["INVOICE", "PO", "PACKING_LIST", "STATEMENT"], key="gd")
            with gc3:
                sids = [s.schema_id for s in schema_store.list_all()]
                gs = st.selectbox("Schema", sids, key="gs") if sids else None
            if st.button("⚙️ Generate", type="primary") and gp and gs:
                schema = schema_store.get(gs)
                ext = session.get("extraction", {})
                fs = {f["field_key"]: {"raw_value": f.get("raw_value", ""), "confidence": f.get("confidence", 0),
                                        "bounding_box": f.get("bounding_box")} for f in session.get("fields", [])}
                np = build_profile_from_review(session)
                profile_store.put(np)
                st.success(f"**{np.profile_id}** — {len(np.anchor_mappings)} mappings"); st.rerun()
    else:
        st.caption("No sessions available for profile generation.")

    st.divider()

    # ── Create empty ──────────────────────────────────────────────────────────
    st.markdown("##### ➕ Create Empty Profile")
    with st.form("new_empty"):
        ne1, ne2, ne3 = st.columns(3)
        with ne1: np_party = st.text_input("Party ID", key="ne_p")
        with ne2: np_dit = st.selectbox("Doc Info Type", ["INVOICE", "PO", "PACKING_LIST", "STATEMENT"], key="ne_d")
        with ne3: np_ft = st.selectbox("File Type", ["pdf", "csv", "excel", "image"], key="ne_f")
        if st.form_submit_button("Create"):
            if np_party:
                profile_store.put(LayoutProfile(
                    party_id=np_party, profile_id=f"{np_party}_{np_dit}_{np_ft}",
                    doc_info_type=np_dit, file_type=np_ft))
                st.success(f"Created empty profile for {np_party}"); st.rerun()
