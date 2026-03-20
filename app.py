import json
import os
import tempfile
from typing import Any, Dict, List, Tuple, Optional

import pandas as pd
import streamlit as st

from extract import extract as run_extract  # your extract.py entrypoint


st.set_page_config(page_title="Plan-Driven Extractor", layout="wide")
st.title("Plan-Driven Extractor — PDF / Tokens / Plan → Sorted Outputs")

# Parent fields shown at the top of the hierarchy; everything else is a child field.
PARENT_FIELDS = ["account_number"]


# -----------------------------
# Helpers
# -----------------------------


def save_uploaded_file(uploaded, suffix: str) -> str:
    tmp_dir = tempfile.mkdtemp(prefix="docextract_")
    out_path = os.path.join(tmp_dir, f"upload{suffix}")
    with open(out_path, "wb") as f:
        f.write(uploaded.getbuffer())
    return out_path


def to_display_value(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def flatten(obj: Any, prefix: str = "") -> List[Tuple[str, Any]]:
    """
    Flatten nested dict/list structures into (path, value) rows.
    - dict => prefix.key
    - list => prefix[i]
    Scalars => (prefix, scalar)
    """
    rows: List[Tuple[str, Any]] = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            new_prefix = f"{prefix}.{k}" if prefix else k
            rows.extend(flatten(v, new_prefix))

    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            new_prefix = f"{prefix}[{i}]" if prefix else f"[{i}]"
            rows.extend(flatten(v, new_prefix))

    else:
        rows.append((prefix if prefix else "value", obj))

    return rows


def record_sort_key(
    rec: Dict[str, Any],
    primary: Optional[str],
    numeric: bool,
    fallback_index: int,
):
    """
    Build a sortable key for a record.
    - If primary exists in record and is numeric-like, sort numerically (optional)
    - Else sort by string value
    - Always fall back to original index to keep stable order
    """
    if not primary:
        return (fallback_index,)

    val = rec.get(primary)
    if val is None:
        return (1, fallback_index)  # push missing to bottom, keep stable

    s = str(val).strip()

    if numeric:
        # Extract digits only for numeric sort (handles "PO#: 12345" loosely too)
        digits = "".join(ch for ch in s if ch.isdigit())
        if digits:
            try:
                return (0, int(digits), fallback_index)
            except Exception:
                pass

    return (0, s, fallback_index)


def maybe_extract_tokens_from_pdf(pdf_path: str) -> str:
    """
    OPTIONAL: If you have a PDF->tokens script/module, wire it here.
    For now, this raises to make it obvious you need to connect your converter.
    Replace this function body with your real call, e.g.:

        from pdf_to_tokens import pdf_to_tokens_json
        tokens_path = os.path.join(os.path.dirname(pdf_path), "tokens.json")
        pdf_to_tokens_json(pdf_path, tokens_path)
        return tokens_path
    """
    raise RuntimeError(
        "PDF->tokens not wired. Upload tokens.json, or connect your converter "
        "inside maybe_extract_tokens_from_pdf()."
    )


# -----------------------------
# UI
# -----------------------------

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    plan_file = st.file_uploader("Upload plan.json", type=["json"])

with col2:
    tokens_file = st.file_uploader("Upload tokens.json", type=["json"])

with col3:
    pdf_file = st.file_uploader("OR Upload PDF (if you wire pdf→tokens)", type=["pdf"])

st.divider()

st.subheader("Sorting + display options")

c1, c2, c3, c4 = st.columns([1, 1, 1, 1])

with c1:
    show_header_fields = st.checkbox("Show header fields table", value=True)

with c2:
    show_records_table = st.checkbox("Show records (blocks) table", value=True)

with c3:
    show_items_table = st.checkbox("Show nested items table (if present)", value=True)

with c4:
    show_flattened_table = st.checkbox("Also show fully-flattened table", value=False)

show_hierarchical = st.checkbox("Show hierarchical parent → child view", value=True)

record_sort_field = st.text_input(
    "Record sort field (e.g., po_number). Leave blank to keep extraction order.",
    value="po_number",
)

sort_numeric = st.checkbox("Sort record field numerically when possible", value=True)

run_btn = st.button("Run Extraction", type="primary", use_container_width=True)

# -----------------------------
# Run
# -----------------------------

if run_btn:
    if not plan_file:
        st.error("Upload plan.json.")
        st.stop()

    plan_path = save_uploaded_file(plan_file, "_plan.json")

    # tokens can come from uploaded tokens.json OR from PDF->tokens (if wired)
    tokens_path = None
    if tokens_file:
        tokens_path = save_uploaded_file(tokens_file, "_tokens.json")
    elif pdf_file:
        pdf_path = save_uploaded_file(pdf_file, "_input.pdf")
        try:
            tokens_path = maybe_extract_tokens_from_pdf(pdf_path)
        except Exception as e:
            st.exception(e)
            st.stop()
    else:
        st.error("Upload tokens.json OR upload a PDF (and wire pdf→tokens).")
        st.stop()

    # Run extraction
    try:
        result = run_extract(plan_path=plan_path, tokens_path=tokens_path)
    except Exception as e:
        st.exception(e)
        st.stop()

    # -----------------------------
    # Header fields table
    # -----------------------------
    if show_header_fields:
        st.subheader("Header fields")
        fields = result.get("fields", {}) or {}
        def _field_sort_key(name: str) -> tuple:
            try:
                return (0, PARENT_FIELDS.index(name), name)
            except ValueError:
                return (1, 0, name)

        sorted_fields = sorted(fields.items(), key=lambda kv: _field_sort_key(kv[0]))
        df_fields = pd.DataFrame(
            [{"field": k, "value": to_display_value(v)} for k, v in sorted_fields]
        )
        st.dataframe(df_fields, use_container_width=True, hide_index=True)

        st.download_button(
            "Download header fields as CSV",
            data=df_fields.to_csv(index=False).encode("utf-8"),
            file_name="header_fields.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # -----------------------------
    # Records (block-wise) table
    # -----------------------------
    records = result.get("records", []) or []

    # Sort records once — used by both the table and hierarchical views
    sorted_records = sorted(
        list(enumerate(records)),
        key=lambda rec_idx: record_sort_key(
            rec=rec_idx[1],
            primary=record_sort_field.strip()
            if record_sort_field.strip()
            else None,
            numeric=sort_numeric,
            fallback_index=rec_idx[0],
        ),
    )
    sorted_records = [r for _, r in sorted_records]

    if show_records_table:
        st.subheader("Block records (sorted)")

        # Records table: include only scalar-ish keys by default
        # (Keep dict/list columns as JSON strings so it stays one row per record)
        df_records = pd.DataFrame(sorted_records)
        if not df_records.empty:
            for col in df_records.columns:
                df_records[col] = df_records[col].apply(to_display_value)
        st.dataframe(df_records, use_container_width=True, hide_index=True)

        st.download_button(
            "Download records as CSV",
            data=df_records.to_csv(index=False).encode("utf-8"),
            file_name="records.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # -----------------------------
    # Nested items table (common in invoices)
    # Looks for any key whose value is a list[dict] (e.g., 'items', 'line_items')
    # and explodes it into a separate table with parent record id.
    # -----------------------------
    if show_items_table and records:
        st.subheader("Nested items table (exploded)")

        # Choose a parent id column if it exists
        parent_id_field = (
            record_sort_field.strip() if record_sort_field.strip() else None
        )

        item_rows: List[Dict[str, Any]] = []
        for rec_i, rec in enumerate(records):
            parent_id = rec.get(parent_id_field) if parent_id_field else rec_i

            for k, v in rec.items():
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    # explode
                    for j, item in enumerate(v):
                        row = {
                            "_parent_index": rec_i,
                            "_parent_id": parent_id,
                            "_list_name": k,
                            "_item_index": j,
                        }
                        row.update(item)
                        item_rows.append(row)

        if not item_rows:
            st.info("No nested list-of-dict fields found inside records (e.g., items).")
        else:
            df_items = pd.DataFrame(item_rows)
            # Make everything display-safe
            for col in df_items.columns:
                df_items[col] = df_items[col].apply(to_display_value)

            # Sort items: parent then item index
            df_items = df_items.sort_values(
                ["_parent_index", "_item_index"]
            ).reset_index(drop=True)

            st.dataframe(df_items, use_container_width=True, hide_index=True)

            st.download_button(
                "Download items as CSV",
                data=df_items.to_csv(index=False).encode("utf-8"),
                file_name="items.csv",
                mime="text/csv",
                use_container_width=True,
            )


    # -----------------------------
    # Hierarchical parent → child view
    # -----------------------------
    if show_hierarchical:
        st.subheader("Hierarchical View — Parent → Child")

        fields = result.get("fields", {}) or {}

        # Collect all unique account numbers (from header fields + from each record)
        acct_set: list = []
        header_acct = fields.get("account_number")
        if header_acct:
            acct_set.append(str(header_acct).strip())
        for rec in sorted_records:
            v = rec.get("account_number")
            if v and str(v).strip() not in acct_set:
                acct_set.append(str(v).strip())

        # Dropdown — only show when there are account numbers to choose from
        selected_acct = None
        if acct_set:
            selected_acct = st.selectbox(
                "Account Number",
                options=["All"] + acct_set,
                index=0,
            )
        else:
            st.caption("No account_number field found in extracted data.")

        # Filter records by selected account number
        if selected_acct and selected_acct != "All":
            display_records = [
                (i, rec) for i, rec in enumerate(sorted_records)
                if str(rec.get("account_number", "")).strip() == selected_acct
                or (not rec.get("account_number") and selected_acct == header_acct)
            ]
        else:
            display_records = list(enumerate(sorted_records))

        # Resolve the active account for metric display
        active_acct = selected_acct if (selected_acct and selected_acct != "All") else (acct_set[0] if acct_set else None)

        # Parent fields as metric tiles
        parent_cols = st.columns(len(PARENT_FIELDS))
        for col, pf in zip(parent_cols, PARENT_FIELDS):
            with col:
                label = pf.replace("_", " ").title()
                if pf == "account_number":
                    val = active_acct or "—"
                else:
                    val = to_display_value(fields.get(pf)) or "—"
                st.metric(label=label, value=val)

        st.divider()

        if not display_records:
            st.info("No child records found for the selected account number.")
        else:
            for i, rec in display_records:
                po_val = rec.get("po_number") or rec.get("po_num") or f"Record {i + 1}"
                with st.expander(f"PO: {po_val}", expanded=True):
                    # part_code_before_each is moved into the line items table as part_nbr
                    part_codes = rec.get("part_code_before_each") or []
                    if isinstance(part_codes, str):
                        part_codes = [part_codes]

                    # Scalar child fields — exclude part_code_before_each and list-of-dict sub-tables
                    scalar_items = [
                        {"field": k, "value": to_display_value(v)}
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

                    # Nested list-of-dict sub-tables (e.g. line items)
                    for k, v in rec.items():
                        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                            st.caption(f"↳ {k}")
                            df_sub = pd.DataFrame(v)
                            # Inject part_nbr only into line_items, not invoice_rows
                            if k == "line_items" and part_codes:
                                aligned = (part_codes + [""] * len(df_sub))[: len(df_sub)]
                                df_sub.insert(0, "part_nbr", aligned)
                            for c in df_sub.columns:
                                df_sub[c] = df_sub[c].apply(to_display_value)
                            st.dataframe(df_sub, use_container_width=True, hide_index=True)

    # -----------------------------
    # Optional: fully flattened single table (debug view)
    # -----------------------------
    if show_flattened_table:
        st.subheader("Fully flattened output (debug)")
        flat_rows = flatten(result)
        df_flat = pd.DataFrame(flat_rows, columns=["field_path", "value"])
        df_flat["value"] = df_flat["value"].apply(to_display_value)
        df_flat = df_flat.sort_values("field_path").reset_index(drop=True)
        st.dataframe(df_flat, use_container_width=True, hide_index=True)

        st.download_button(
            "Download flattened table as CSV",
            data=df_flat.to_csv(index=False).encode("utf-8"),
            file_name="extraction_flattened.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # -----------------------------
    # Raw JSON download
    # -----------------------------
    st.subheader("Raw JSON")
    st.code(json.dumps(result, indent=2, ensure_ascii=False), language="json")

    st.download_button(
        "Download raw JSON",
        data=json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name="result.json",
        mime="application/json",
        use_container_width=True,
    )
