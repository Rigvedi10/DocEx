"""
app.py — Streamlit UI for the intelligent extraction pipeline.

Combines all 3 screens + pipeline stage viewer in a single app:
  - Pipeline:  Upload a document, watch each stage execute, see results
  - Screen 1:  Mapping Review — per-field accept/reject/edit with AI reasoning
  - Screen 2:  Review Queue  — SLA-sorted job list, badges, quick-approve
  - Screen 3:  Profile Builder — view/edit/clone party layout profiles

Run from the project root:
    streamlit run intelligent_v1/app.py
"""

import json, os, sys, tempfile, time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Fix imports: ensure parent dir is on sys.path ─────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intelligent_v1.orchestrator import (
    run_pipeline, run_up_to_stage, stage_tokenize, STAGES,
)
from intelligent_v1.human_review import (
    create_session, get_session, list_sessions, update_field,
    bulk_accept, approve_session, reject_session, get_final_extraction,
)
from intelligent_v1.store import job_store, profile_store
from intelligent_v1.models import (
    ReviewJob, ReviewStatus, PartyProfile, FieldMapping, MappingOrigin,
)
from intelligent_v1.promotion import promote_profile

# ═══════════════════════════════════════════════════════════════════════════════
#  Page config
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(page_title="Intelligent Extraction", layout="wide", page_icon="🔍")

CONF_COLORS = {
    "high": "#28a745",   # >= 0.85
    "mid":  "#ffc107",   # >= 0.60
    "low":  "#dc3545",   # < 0.60
}
STATUS_ICONS = {
    "pending": "⏳", "accepted": "✅", "rejected": "❌", "edited": "✏️",
    "pending_review": "⏳", "approved": "✅",
}

def _conf_color(c: float) -> str:
    if c >= 0.85: return CONF_COLORS["high"]
    if c >= 0.60: return CONF_COLORS["mid"]
    return CONF_COLORS["low"]

# ═══════════════════════════════════════════════════════════════════════════════
#  Sidebar navigation
# ═══════════════════════════════════════════════════════════════════════════════

page = st.sidebar.radio(
    "Navigate",
    ["🚀 Pipeline", "📋 Screen 1: Mapping Review",
     "📊 Screen 2: Review Queue", "🔧 Screen 3: Profile Builder"],
)

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: Pipeline — upload + stage-by-stage extraction
# ═══════════════════════════════════════════════════════════════════════════════

if page == "🚀 Pipeline":
    st.title("🚀 Document Extraction Pipeline")
    st.markdown("Upload any document to run all 8 stages and create a review session.")

    uploaded = st.file_uploader(
        "Upload a document",
        type=["pdf", "csv", "tsv", "xlsx", "xls", "png", "jpg", "tiff", "txt"],
    )

    if uploaded:
        # Save to temp file
        tmp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp_dir, uploaded.name)
        with open(tmp_path, "wb") as f:
            f.write(uploaded.getvalue())

        with st.spinner("Running pipeline stages 1-7..."):
            t0 = time.time()
            try:
                stages = run_pipeline(tmp_path)
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                stages = None
            finally:
                try: os.unlink(tmp_path)
                except: pass

        if stages:
            elapsed = stages.get("elapsed", round(time.time() - t0, 2))
            extraction = stages.get("extraction", {})
            tokens = stages.get("tokens", {})
            review = stages.get("review", {})

            # ── Top metrics ──────────────────────────────────────────
            c1, c2, c3, c4 = st.columns(4)
            ph0 = stages.get("phase0", {})
            with c1: st.metric("Type", f"{ph0.get('file_type','?')} / {ph0.get('doc_type','?')}")
            with c2: st.metric("Fields", stages.get("phase4", {}).get("fields_count", 0))
            with c3: st.metric("Records", stages.get("phase4", {}).get("records_count", 0))
            with c4: st.metric("LLM Tokens", tokens.get("total", 0))

            st.caption(f"Elapsed: {elapsed}s")

            # ── Stage tabs ───────────────────────────────────────────
            tabs = st.tabs(["Stages", "Fields", "Records", "Review Session", "Raw JSON"])

            with tabs[0]:
                for key in ["phase0", "phase1_party", "phase1_profile", "phase2",
                            "phase3_audit", "phase3_repair", "phase4", "review"]:
                    data = stages.get(key)
                    if data is None:
                        continue
                    name = data.get("name", key)
                    skipped = data.get("skipped", False)
                    icon = "⏭️" if skipped else "✅"
                    with st.expander(f"{icon} {key}: {name}", expanded=(key == "review")):
                        if isinstance(data, dict):
                            st.json(data)

                st.subheader("Token Usage")
                tc1, tc2, tc3 = st.columns(3)
                with tc1: st.metric("LLM Calls", tokens.get("calls", 0))
                with tc2: st.metric("Prompt", tokens.get("prompt", 0))
                with tc3: st.metric("Completion", tokens.get("completion", 0))

            with tabs[1]:
                fields = extraction.get("fields", {})
                if fields:
                    df = pd.DataFrame([{"Field": k, "Value": str(v)[:120]}
                                       for k, v in fields.items()])
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("No fields extracted")

                schema = stages.get("fields_schema", {})
                if schema:
                    st.subheader("Confidence Scores")
                    for k, v in schema.items():
                        conf = v.get("confidence", 0)
                        color = _conf_color(conf)
                        st.markdown(
                            f"**{k}**: `{v.get('raw_value','')[:60]}` "
                            f"<span style='color:{color};font-weight:bold'>"
                            f"{conf:.0%}</span>",
                            unsafe_allow_html=True,
                        )

            with tabs[2]:
                recs = extraction.get("records", [])
                if isinstance(recs, list) and recs:
                    for sec in recs[:20]:
                        if isinstance(sec, dict) and "line_items" in sec:
                            n = len(sec["line_items"])
                            st.markdown(f"**Section {sec.get('section','#')}** — {n} items")
                            if sec["line_items"]:
                                st.dataframe(pd.DataFrame(sec["line_items"]),
                                             use_container_width=True, hide_index=True)
                        elif isinstance(sec, dict) and "block_id" in sec:
                            with st.expander(f"Block {sec.get('block_id','?')}"):
                                for sk, sv in sec.items():
                                    if isinstance(sv, list) and sv:
                                        st.dataframe(pd.DataFrame(sv),
                                                     use_container_width=True, hide_index=True)
                elif isinstance(recs, dict):
                    for sheet, rows in recs.items():
                        st.subheader(sheet)
                        if rows:
                            st.dataframe(pd.DataFrame(rows),
                                         use_container_width=True, hide_index=True)
                else:
                    st.info("No records")

            with tabs[3]:
                sid = review.get("session_id")
                if sid:
                    st.success(f"Review session created: **{sid}**")
                    st.markdown("Switch to **Screen 1: Mapping Review** in the sidebar "
                                "to review and approve fields.")
                    # Store session_id for Screen 1
                    st.session_state["active_session"] = sid
                else:
                    st.info("No review session")

            with tabs[4]:
                clean = {k: v for k, v in stages.items()
                         if k not in ("extraction", "fields_schema")}
                st.json(clean)


# ═══════════════════════════════════════════════════════════════════════════════
#  SCREEN 1: Mapping Review — per-field accept/reject/edit
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📋 Screen 1: Mapping Review":
    st.title("📋 Mapping Review")

    # Session picker
    sessions = list_sessions()
    if not sessions:
        st.info("No review sessions yet. Upload a document in the Pipeline tab first.")
    else:
        # Pre-select active session from pipeline
        active = st.session_state.get("active_session", "")
        sid_options = [s["session_id"] for s in sessions]
        default_idx = sid_options.index(active) if active in sid_options else 0

        sid = st.selectbox("Select session", sid_options, index=default_idx,
                           format_func=lambda s: f"{s} — {next((x['filename'] for x in sessions if x['session_id']==s),'?')}")

        session = get_session(sid)
        if not session:
            st.error("Session not found")
        else:
            # Header
            doc = session.get("document", {})
            st.markdown(f"**{doc.get('filename','?')}** | "
                        f"Type: {doc.get('file_type','?')}/{doc.get('doc_type','?')} | "
                        f"Status: {STATUS_ICONS.get(session['status'],'?')} {session['status']}")

            # Bulk actions
            col_a, col_b, col_c = st.columns([1, 1, 2])
            with col_a:
                threshold = st.slider("Bulk-accept threshold", 0.5, 1.0, 0.90, 0.05)
                if st.button("Bulk Accept", type="primary"):
                    n = bulk_accept(sid, threshold)
                    st.success(f"Accepted {n} fields >= {threshold:.0%}")
                    st.rerun()
            with col_b:
                if session["status"] == "pending_review":
                    if st.button("Approve Session", type="primary"):
                        profile = approve_session(sid)
                        st.success(f"Approved! Profile: {profile['profile_id']}")
                        st.rerun()
                    if st.button("Reject Session"):
                        reject_session(sid)
                        st.warning("Session rejected")
                        st.rerun()

            st.divider()

            # Field-by-field review
            for fi, field in enumerate(session.get("fields", [])):
                fk = field["field_key"]
                conf = field.get("confidence", 0)
                status = field.get("status", "pending")
                color = _conf_color(conf)
                icon = STATUS_ICONS.get(status, "?")

                with st.container():
                    left, mid, right = st.columns([3, 2, 1])

                    with left:
                        st.markdown(
                            f"### {icon} `{fk}`\n"
                            f"**Value:** {field.get('raw_value','')[:80]}\n\n"
                            f"**Confidence:** <span style='color:{color};font-weight:bold'>"
                            f"{conf:.0%}</span>",
                            unsafe_allow_html=True,
                        )
                        if field.get("ai_reasoning"):
                            st.caption(f"AI: {field['ai_reasoning']}")
                        if field.get("edited_value"):
                            st.info(f"Edited to: {field['edited_value']}")

                    with mid:
                        if field.get("bounding_box"):
                            bb = field["bounding_box"]
                            st.caption(f"BBox: [{bb[0]}, {bb[1]}, {bb[2]}, {bb[3]}]")

                    with right:
                        if status == "pending":
                            if st.button("Accept", key=f"acc_{fi}"):
                                update_field(sid, fk, "accept")
                                st.rerun()
                            if st.button("Reject", key=f"rej_{fi}"):
                                update_field(sid, fk, "reject")
                                st.rerun()
                            new_val = st.text_input("Edit", key=f"edit_{fi}",
                                                     placeholder="New value...")
                            if new_val:
                                if st.button("Save Edit", key=f"save_{fi}"):
                                    update_field(sid, fk, "edit", new_val)
                                    st.rerun()

                    st.divider()

            # Final extraction
            if session["status"] == "approved":
                st.subheader("Final Extraction (with corrections)")
                final = get_final_extraction(sid)
                if final:
                    st.json(final.get("fields", {}))


# ═══════════════════════════════════════════════════════════════════════════════
#  SCREEN 2: Review Queue — SLA-sorted job list
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Screen 2: Review Queue":
    st.title("📊 Review Queue")

    # Stats header
    now = datetime.now()
    pending = job_store.list(status=ReviewStatus.PENDING)
    overdue = [j for j in pending if j.sla_deadline < now]
    remaining = [(j.sla_deadline - now).total_seconds() for j in pending]
    avg_remaining = sum(remaining) / len(remaining) if remaining else 0

    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Pending", len(pending))
    with c2: st.metric("Overdue", len(overdue), delta=f"-{len(overdue)}" if overdue else None,
                        delta_color="inverse")
    with c3: st.metric("Avg SLA Remaining", f"{avg_remaining / 3600:.1f}h")

    st.divider()

    if not pending:
        st.info("Queue is empty. Upload documents in the Pipeline tab to create review jobs.")

        # Demo: create sample jobs
        if st.button("Create sample jobs (demo)"):
            for i in range(3):
                job = ReviewJob(
                    job_id=f"demo-{i+1}",
                    party_id="acme_corp" if i < 2 else None,
                    document_id=f"doc-{i+1}",
                    extracted_fields={"field_1": f"value_{i}"},
                    ai_mappings=[
                        FieldMapping(source_key=f"f{i}", canonical_key=f"field_{i}",
                                     confidence_threshold=0.95 - i * 0.2,
                                     origin=MappingOrigin.AI,
                                     ai_reasoning="Demo mapping"),
                    ],
                    sla_deadline=now + timedelta(hours=4 - i * 3),
                    badges=[],
                )
                job_store.put(job)
            st.rerun()
    else:
        # Job list
        for job in pending:
            remaining_s = (job.sla_deadline - now).total_seconds()
            is_overdue = remaining_s < 0
            avg_conf = (sum(m.confidence_threshold for m in job.ai_mappings)
                        / len(job.ai_mappings)) if job.ai_mappings else 0

            # Compute badges
            badges = list(job.badges)
            if job.party_id is None:
                badges.append("new_party")
            elif profile_store.get(job.party_id):
                p = profile_store.get(job.party_id)
                if job.document_id not in p.document_fingerprints:
                    badges.append("layout_changed")
            if avg_conf < 0.60:
                badges.append("low_confidence")

            badge_str = " ".join(f"`{b}`" for b in set(badges))
            time_str = f"**OVERDUE** ({abs(remaining_s)/3600:.1f}h ago)" if is_overdue \
                       else f"{remaining_s/3600:.1f}h remaining"
            conf_color = _conf_color(avg_conf)

            with st.container():
                left, mid, right = st.columns([3, 2, 1])
                with left:
                    st.markdown(f"### {job.job_id}")
                    st.markdown(f"Party: `{job.party_id or 'Unknown'}` | "
                                f"Doc: `{job.document_id}` | {badge_str}")
                with mid:
                    st.markdown(f"SLA: {time_str}")
                    st.markdown(f"Avg confidence: "
                                f"<span style='color:{conf_color}'>{avg_conf:.0%}</span>",
                                unsafe_allow_html=True)
                with right:
                    if avg_conf >= 0.85:
                        if st.button("Quick Approve", key=f"qa_{job.job_id}"):
                            job.status = ReviewStatus.APPROVED
                            job_store.put(job)
                            if job.party_id:
                                promote_profile(job.party_id, job.ai_mappings,
                                                job.document_id)
                            st.success(f"Approved {job.job_id}")
                            st.rerun()
                    else:
                        st.caption("Open in Screen 1")
                st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  SCREEN 3: Profile Builder — CRUD for party profiles
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔧 Screen 3: Profile Builder":
    st.title("🔧 Profile Builder")

    profiles = profile_store.list()

    if not profiles:
        st.info("No profiles yet. Approve a review session to create one, "
                "or add a profile manually below.")

    # Profile list
    if profiles:
        st.subheader("Party Profiles")
        rows = []
        for p in profiles:
            ai = sum(1 for m in p.mappings if m.origin == MappingOrigin.AI)
            human = sum(1 for m in p.mappings if m.origin == MappingOrigin.HUMAN)
            rows.append({
                "Party ID": p.party_id,
                "Mappings": len(p.mappings),
                "AI": ai,
                "Human": human,
                "Last Updated": p.last_updated.strftime("%Y-%m-%d %H:%M"),
                "Fingerprints": len(p.document_fingerprints),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()

    # Profile detail / editor
    if profiles:
        party_ids = [p.party_id for p in profiles]
        selected = st.selectbox("Select profile to view/edit", party_ids)
        profile = profile_store.get(selected)

        if profile:
            st.subheader(f"Profile: {profile.party_id}")

            # Mappings table
            mapping_rows = []
            for m in profile.mappings:
                mapping_rows.append({
                    "Source Key": m.source_key,
                    "Canonical Key": m.canonical_key,
                    "Confidence": m.confidence_threshold,
                    "Origin": m.origin.value,
                    "Transform": m.transform or "",
                })
            if mapping_rows:
                st.dataframe(pd.DataFrame(mapping_rows),
                             use_container_width=True, hide_index=True)

            # Actions
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Add Manual Mapping**")
                with st.form("add_mapping"):
                    src = st.text_input("Source Key")
                    canon = st.text_input("Canonical Key")
                    conf = st.slider("Confidence Threshold", 0.0, 1.0, 0.90)
                    if st.form_submit_button("Add (Human Origin)"):
                        if src and canon:
                            exists = any(m.source_key == src for m in profile.mappings)
                            if exists:
                                st.error(f"'{src}' already exists")
                            else:
                                profile.mappings.append(FieldMapping(
                                    source_key=src, canonical_key=canon,
                                    confidence_threshold=conf,
                                    origin=MappingOrigin.HUMAN,
                                ))
                                profile.last_updated = datetime.now()
                                profile_store.put(profile)
                                st.success(f"Added {src} -> {canon}")
                                st.rerun()

            with col2:
                st.markdown("**Clone Profile**")
                new_id = st.text_input("New Party ID", key="clone_id")
                if st.button("Clone"):
                    if new_id:
                        if profile_store.get(new_id):
                            st.error(f"'{new_id}' already exists")
                        else:
                            cloned = PartyProfile(
                                party_id=new_id,
                                mappings=[
                                    FieldMapping(
                                        source_key=m.source_key,
                                        canonical_key=m.canonical_key,
                                        transform=m.transform,
                                        confidence_threshold=m.confidence_threshold,
                                        origin=MappingOrigin.AI,
                                        ai_reasoning=f"Cloned from {selected}",
                                    ) for m in profile.mappings
                                ],
                            )
                            profile_store.put(cloned)
                            st.success(f"Cloned to {new_id}")
                            st.rerun()

            # Delete individual mappings
            st.markdown("**Delete Mapping**")
            del_key = st.selectbox("Select mapping to delete",
                                    [m.source_key for m in profile.mappings],
                                    key="del_key")
            if st.button("Delete Selected Mapping"):
                profile.mappings = [m for m in profile.mappings
                                    if m.source_key != del_key]
                profile.last_updated = datetime.now()
                profile_store.put(profile)
                st.success(f"Deleted {del_key}")
                st.rerun()

            # Document fingerprints
            if profile.document_fingerprints:
                with st.expander("Known Document Fingerprints"):
                    for fp in profile.document_fingerprints:
                        st.code(fp)

    # Create new profile manually
    st.divider()
    st.subheader("Create New Profile")
    with st.form("new_profile"):
        new_party = st.text_input("Party ID")
        if st.form_submit_button("Create Empty Profile"):
            if new_party:
                if profile_store.get(new_party):
                    st.error(f"'{new_party}' already exists")
                else:
                    profile_store.put(PartyProfile(party_id=new_party))
                    st.success(f"Created profile for {new_party}")
                    st.rerun()
