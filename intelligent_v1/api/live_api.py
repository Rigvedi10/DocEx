"""
live_api.py — Production extraction endpoint for live service integration.

Contract
--------
Callers submit (party_id, doc_type, file) and get back canonical-field JSON
with per-field confidences. If *any* field's confidence is below the
threshold defined at the top of this file, the request enters exception
review and the caller polls (or registers a webhook) for the final result
once a human reviewer finishes.

Endpoints
---------
  POST /api/live/extract                 → {status, canonical_fields, ...}
  GET  /api/live/extract/{session_id}    → current status + final fields when done
  POST /api/live/extract/{session_id}/cancel  → abandon a pending-review job

A callback_url form field on POST fires an HTTP POST to that URL with the
final payload once review is approved or rejected — for asynchronous
integrations that don't want to poll.
"""
from __future__ import annotations
from ..logger.trace import trace

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION — top-of-file knob the rest of the file reads.
#
#  Any canonical field whose confidence is strictly below this value sends
#  the whole extraction into exception review. 0.95 = only fully confident
#  extractions are returned to the caller immediately.
# ═══════════════════════════════════════════════════════════════════════════════
EXCEPTION_REVIEW_CONFIDENCE_THRESHOLD: float = 0.95


import json
import re
import threading
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..general_pipeline.orchestrator import run_pipeline
from ..general_pipeline.human_review import (
    SESSIONS_DIR,
    _build_mapped_fields,
    _save_session,
    get_session,
    get_final_extraction,
)


router = APIRouter(prefix="/api/live", tags=["live"])


# ── Upload storage (shared with the rest of the API) ───────────────────────

_UPLOADS_DIR = Path(__file__).parent.parent / "review_sessions" / "uploads"


@trace
def _save_upload(file: UploadFile, content: bytes) -> str:
    _UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    name = file.filename or "upload.bin"
    target = _UPLOADS_DIR / name
    if target.exists():
        stem, suffix = Path(name).stem, Path(name).suffix
        i = 1
        while (_UPLOADS_DIR / f"{stem}_{i}{suffix}").exists():
            i += 1
        target = _UPLOADS_DIR / f"{stem}_{i}{suffix}"
    target.write_bytes(content)
    return str(target)


@trace
def _tokens_sidecar_path(session_id: str) -> Path:
    return SESSIONS_DIR / f"{session_id}.tokens.json"


# ── Per-record flattening ──────────────────────────────────────────────────

@trace
def _flatten_record(rec: dict) -> dict:
    """Fold a pipeline record (with `section_N` row arrays) into a flat
    `key → value` dict the canonical mapper can consume. Record-level
    scalars win over section-row keys with the same name so a block's
    own `tax_total` isn't clobbered by a line-item `tax` column."""
    if not isinstance(rec, dict):
        return {}
    flat: dict[str, object] = {}
    # Section rows first so scalar block fields override them.
    for k, v in rec.items():
        if not k.startswith("section_"):
            continue
        if isinstance(v, list) and v and isinstance(v[0], dict):
            for rk, rv in v[0].items():
                if rk not in flat:
                    flat[str(rk)] = rv
    # Scalar / non-section record fields (block-level totals etc.).
    for k, v in rec.items():
        if k.startswith("section_") or k in ("line_items", "invoice_rows"):
            continue
        if isinstance(v, (list, dict)):
            continue
        flat[str(k)] = v
    # `invoice_rows` / `line_items` carry invoice numbers — pull the first.
    for nested_key in ("invoice_rows", "line_items"):
        rows = rec.get(nested_key)
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            for rk, rv in rows[0].items():
                if rk not in flat:
                    flat[str(rk)] = rv
    return flat


@trace
def _map_record_to_canonical(
    stages: dict, record: dict, schema_id: str
) -> dict:
    """Run the canonical mapper on a single record by temporarily treating
    its flattened fields as the `extraction.fields` dict. Returns a
    `{canonical_key: {value, confidence, ...}}` mapping."""
    flat = _flatten_record(record)
    if not flat:
        return {}
    phase0 = stages.get("phase0", {})
    # Deep-enough copy so we don't mutate the real stages dict.
    fake_stages = {**stages}
    fake_ext = dict(stages.get("extraction") or {})
    fake_ext["fields"] = flat
    fake_ext["records"] = []  # avoid feeding the records loop back in
    fake_stages["extraction"] = fake_ext
    # Drop _tokens_data so the mapper picks the tabular (no-pages) path
    # and actually invokes LLM matching on abbreviated column names.
    fake_stages["_tokens_data"] = None
    try:
        return _build_mapped_fields(fake_stages, phase0, schema_id) or {}
    except Exception:
        return {}


@trace
def _record_instances(session: dict, stages_snapshot: dict) -> list[dict]:
    """For each record in the session's extraction, produce a
    `{canonical_fields, block_id, po_number, record_index}` entry."""
    ext = session.get("extraction") or {}
    records = ext.get("records") or []
    if isinstance(records, dict):
        records = next(iter(records.values()), [])
    if not isinstance(records, list):
        return []

    schema_id = session.get("schema_id") or ""
    instances: list[dict] = []
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        mapped = _map_record_to_canonical(stages_snapshot, rec, schema_id)
        canonical: dict[str, dict] = {}
        for ck, info in mapped.items():
            if not isinstance(info, dict):
                continue
            canonical[ck] = {
                "value": info.get("value") or "",
                "confidence": round(float(info.get("confidence") or 0.0), 4),
                "canonical_type": info.get("canonical_type", "string"),
            }
        # Only surface instances that mapped at least one field with a value.
        if not any(v["value"] for v in canonical.values()):
            continue
        instances.append({
            "record_index": i,
            "block_id": rec.get("block_id") or rec.get("po_number"),
            "po_number": rec.get("po_number"),
            "canonical_fields": canonical,
        })
    return instances


# ── Per-block LLM extraction (generic repeating-section detector) ─────────
# The block splitter auto-detects whatever "record starts here" label the
# document actually uses (e.g. "PURCHASE ORDER #: 461155", "INVOICE #:",
# "TRANSACTION ID:") and cuts the text into one chunk per record. We then
# ask the LLM to extract canonical fields from each chunk independently.
# Works across any multi-record document type — no hardcoded patterns.

@trace
def _block_instances(stages_snapshot: dict, schema_id: str) -> list[dict]:
    """Detect repeating section headers, split the doc into record-blocks,
    and run the LLM canonical extractor on each block. Returns empty list
    when the doc has no detectable repeating anchor (caller then falls
    back to per-page extraction)."""
    tokens = stages_snapshot.get("_tokens_data") or {}
    pages = tokens.get("pages") or []
    if len(pages) < 1:
        return []

    try:
        from ..general_pipeline.block_splitter import (
            detect_section_anchor, split_into_blocks_with_rows, build_pseudo_page,
            _detect_page_header_lines, _normalise_line,
        )
        from ..general_pipeline.llm_phases import (
            make_client, phase_refine_canonical, Tokens,
        )
        from ..schema.schema import schema_store
        from ..layout.confidence_scorer import compute_confidence
        from ..layout.column_aligner import (
            align_block_columns, assign_column_values_to_canonical,
        )
    except Exception:
        return []

    schema = schema_store.get(schema_id) if schema_id else None
    if not schema:
        return []

    anchor = detect_section_anchor(pages)
    if not anchor or anchor["count"] < 3:
        return []

    blocks = split_into_blocks_with_rows(pages, anchor["positions"])
    if not blocks:
        return []

    # When blocks cross page boundaries, the next page's header (logo,
    # batch number, page x-of-N) gets pulled into the block and confuses
    # LLM extraction (e.g. summary-bill number being picked as invoice
    # number). Compute the page-header line set once and strip it from
    # every block before sending to the LLM.
    header_lines = _detect_page_header_lines(pages)

    try:
        client, model = make_client()
    except Exception:
        return []

    # Schema field types — reused for structural-alignment merge. We only
    # trust column alignment for currency-typed fields; string fields like
    # customer_name / vendor_name should still come from LLM extraction.
    schema_field_types = {f.field_key: f.type for f in schema.fields}
    money_keys = [
        f.field_key for f in schema.fields if f.type in ("currency", "float")
    ]

    instances: list[dict] = []
    for i, block in enumerate(blocks):
        cleaned_lines = [
            line for line in block["lines"]
            if _normalise_line(line) not in header_lines
        ] if header_lines else block["lines"]
        pseudo = build_pseudo_page(cleaned_lines)
        if not pseudo["words"]:
            continue
        tk = Tokens()
        try:
            mapped = phase_refine_canonical(
                schema=schema,
                current_mapped={},
                problems=[],
                td={"pages": [pseudo]},
                client=client,
                model=model,
                tracker=tk,
                pass_num=1,
            ) or {}
        except Exception:
            continue

        # Structural column extraction — finds the money-column row in
        # the block (NET / SHIPPING / TAX / TOTAL) and reads each value
        # from its x-position under the header. Bypasses the LLM for
        # this one signal, which is where 3B most often swaps columns.
        struct_values: dict[str, str] = {}
        if money_keys and block.get("rows"):
            try:
                aligned = align_block_columns(block["rows"])
                struct_values = assign_column_values_to_canonical(
                    aligned, money_keys,
                )
            except Exception:
                struct_values = {}

        # Merge: structural value wins for money-typed fields when we got
        # one; LLM value is kept for everything else.
        if struct_values:
            for k, v in struct_values.items():
                if v and str(v).strip():
                    mapped[k] = v

        if not any(v for v in mapped.values() if v):
            continue

        canonical: dict[str, dict] = {}
        for f in schema.fields:
            val = mapped.get(f.field_key)
            if val is None or str(val).strip() == "":
                canonical[f.field_key] = {
                    "value": "",
                    "confidence": 0.0,
                    "canonical_type": f.type,
                }
                continue
            # Structural-alignment extractions get boosted confidence
            # because they're positionally exact (no LLM guesswork).
            source = "column_aligned" if f.field_key in struct_values else "llm_block_extract"
            try:
                scored = compute_confidence(
                    value=str(val),
                    canonical_key=f.field_key,
                    canonical_type=f.type,
                    validation_rules=f.validation_rules,
                    source_key=source,
                    party_id=None,
                    all_mapped={},
                )
                conf = float(scored.get("score", 0.5))
            except Exception:
                conf = 0.5
            # Bump slightly for structural hits — but cap at 1.0
            if source == "column_aligned":
                conf = min(1.0, conf + 0.05)
            canonical[f.field_key] = {
                "value": str(val),
                "confidence": round(conf, 4),
                "canonical_type": f.type,
            }

        instances.append({
            "record_index": i,
            "block_id": block["block_id"],
            "block_anchor": anchor["pattern"],
            "start_page": block["start_page"] + 1,
            "end_page": block["end_page"] + 1,
            "canonical_fields": canonical,
        })
    return instances


# ── Single-document line-item extraction (LLM array + structural merge) ───

@trace
def _extract_line_items_single_doc(
    stages_snapshot: dict, schema,
) -> list[dict]:
    """Extract every line item from a single-record PDF (one PO, no
    detectable repeating section anchor). Returns a list of per-item
    dicts matching the `line_item_canonical_schema`.

    Strategy:
      1. Ask the LLM to return a JSON array of line items — the schema's
         per-field `description` strings are included in the prompt so it
         knows what each canonical key means.
      2. Run the column aligner on every page and extract positional
         values from any multi-row table it finds.
      3. For each LLM-extracted item, overwrite currency / float / integer
         fields with the structurally-aligned value whose total-price (or
         whichever field matches) is closest.

    Emits one element per item dict — `live_api`'s `_canonical_payload`
    and `shape_response` flatten these into `line_items[]`.
    """
    tokens = stages_snapshot.get("_tokens_data") or {}
    pages = tokens.get("pages") or []
    if not pages or not schema or not schema.fields:
        return []

    try:
        from ..general_pipeline.tokenizer import page_lines, page_line_tokens
        from ..general_pipeline.llm_phases import (
            make_client, llm_call, parse_json, Tokens, _SYSTEM_MSG,
        )
        from ..layout.confidence_scorer import compute_confidence
        from ..layout.column_aligner import (
            extract_line_item_rows, line_items_to_canonical,
        )
    except Exception:
        return []

    canonical_keys = [f.field_key for f in schema.fields]
    field_types = {f.field_key: f.type for f in schema.fields}
    field_rules = {f.field_key: f.validation_rules for f in schema.fields}

    # ── Preferred path: structural per-page row extraction ────────────
    # When pdfplumber tokenises the document cleanly (most native PDFs),
    # the column-aligner finds the line-item table by x-position — far
    # more reliable than asking a 3B model to produce a JSON array from
    # scratch. We fall back to the LLM array path when structural yields
    # nothing (OCR scans, heavily scrambled tokenisation).
    structural_raw: list[dict] = []
    for page in pages:
        rows = page_line_tokens(page)
        structural_raw.extend(extract_line_item_rows(rows))
    structural_items: list[dict[str, Any]] = []
    if structural_raw:
        mapped = line_items_to_canonical(
            structural_raw, canonical_keys, field_types,
        )
        # Filter out rows that look like table footers / disclaimers
        # rather than real line items. A row without ≥ 2 numeric-shaped
        # values (quantity + price, or unit + total, etc.) in the
        # canonical keys is almost certainly not a line item.
        numeric_types = {"currency", "float", "integer"}
        for row in mapped:
            if not any(v not in (None, "") for v in row.values()):
                continue
            numeric_hits = 0
            for k, v in row.items():
                if field_types.get(k) in numeric_types and v not in (None, ""):
                    # Must actually PARSE as numeric, not just be non-empty.
                    try:
                        float(str(v).replace(",", "").replace("$", ""))
                        numeric_hits += 1
                    except ValueError:
                        pass
            if numeric_hits >= 2:
                structural_items.append(dict(row))

    # If structural captured every required canonical field for every
    # row, skip the LLM entirely — numeric columns are already positionally
    # exact and the description has been carried across continuation lines.
    all_required_filled = bool(structural_items) and all(
        all(
            (item.get(k) not in (None, ""))
            for k in canonical_keys
            if field_types.get(k) in ("currency", "float", "integer")
        )
        for item in structural_items
    )

    final_items: list[dict[str, Any]]
    if all_required_filled:
        final_items = structural_items
    else:
        # ── Fallback: LLM pass — ask for a JSON array ────────────────
        all_lines: list[str] = []
        for p in pages:
            all_lines.extend(page_lines(p))
        doc_text = "\n".join(all_lines)
        if len(doc_text.strip()) < 40:
            return []

        field_spec_lines = []
        for f in schema.fields:
            hint = (f.description or "").strip()[:160]
            field_spec_lines.append(
                f'  - {f.field_key} ({f.type}){": " + hint if hint else ""}'
            )

        prompt = (
            "Extract every line item from the document below. Line items "
            "are the rows of a table where each row is one product, part, "
            "or service being ordered — NOT the header block, NOT totals, "
            "NOT the footer.\n\n"
            "Each item must be an object with these fields:\n"
            + "\n".join(field_spec_lines)
            + "\n\n"
            "Rules:\n"
            "- Return ONLY a JSON array. No prose, no keys besides those "
            "listed above.\n"
            "- Every value must come directly from the document text. If "
            "a field is not present on a row, use null.\n"
            "- For numeric fields, return just the number (no $ or commas).\n"
            "- Do NOT include summary / totals rows.\n"
            "- Do NOT invent items.\n\n"
            f"DOCUMENT TEXT:\n{doc_text}\n\n"
            "JSON array:"
        )

        try:
            client, model = make_client()
        except Exception:
            return structural_items  # may be empty but at least honest

        tk = Tokens()
        try:
            raw = llm_call(
                client, model, prompt, tk, max_tok=1400, system=_SYSTEM_MSG,
            )
        except Exception:
            return structural_items

        parsed = parse_json(raw)
        if isinstance(parsed, dict):
            for k in ("line_items", "items", "results", "data"):
                if k in parsed and isinstance(parsed[k], list):
                    parsed = parsed[k]
                    break
            else:
                parsed = None
        if not isinstance(parsed, list):
            m = re.search(r"\[.*\]", raw or "", re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group())
                except Exception:
                    parsed = []
            else:
                parsed = []

        llm_items: list[dict[str, Any]] = []
        for raw_item in parsed:
            if not isinstance(raw_item, dict):
                continue
            item: dict[str, Any] = {}
            for k in canonical_keys:
                v = raw_item.get(k)
                if isinstance(v, (int, float)):
                    item[k] = str(v)
                elif isinstance(v, str):
                    item[k] = v.strip() or None
                else:
                    item[k] = None
            if any(item.values()):
                llm_items.append(item)

        # Merge structural numerics onto LLM items where they line up by
        # total_price (positional values are more accurate than LLM-parsed
        # ones for currency columns).
        numeric_types = {"currency", "float", "integer"}
        money_keys = [
            f.field_key for f in schema.fields if f.type in numeric_types
        ]
        if llm_items and structural_items and money_keys:
            anchor = (
                "total_price" if "total_price" in money_keys else money_keys[0]
            )
            used: set[int] = set()
            for item in llm_items:
                llm_val = _as_float(item.get(anchor))
                if llm_val is None:
                    continue
                best_idx = -1
                best_diff = float("inf")
                for j, sr in enumerate(structural_items):
                    if j in used:
                        continue
                    sv = _as_float(sr.get(anchor))
                    if sv is None:
                        continue
                    diff = abs(sv - llm_val)
                    if diff < best_diff:
                        best_diff = diff
                        best_idx = j
                if best_idx >= 0 and best_diff <= max(1.0, llm_val * 0.02):
                    used.add(best_idx)
                    sr = structural_items[best_idx]
                    for k in money_keys:
                        sv = sr.get(k)
                        if sv is not None and str(sv).strip():
                            item[k] = str(sv).strip()

        final_items = llm_items or structural_items

    # ── Math-consistency pass: qty × unit_price ≈ total_price ──────
    # Catch mis-assigned line-item values via arithmetic. For each row
    # we collect EVERY numeric value in the item (canonical slots +
    # any extras the structural extractor captured) and search for a
    # triple (q, u, t) where q * u ≈ t within 1 %. Applied only when
    # the current (quantity, unit_price, total_price) violates the
    # relation — consistent rows pass through untouched, so this can
    # never regress a correctly-extracted document. Cross-row median
    # of price/qty ratios could also be used as a prior but the
    # per-row check alone fixes the common "columns shuffled" case.
    final_items = _fix_line_math(
        final_items, canonical_keys, field_types,
        fallback_rows=structural_items,
    )

    # ── Score confidence per item, wrap in instance shape ──────────
    instances: list[dict] = []
    for i, item in enumerate(final_items):
        canonical: dict[str, dict] = {}
        for k in canonical_keys:
            val = item.get(k)
            if val is None or str(val).strip() == "":
                canonical[k] = {
                    "value": "",
                    "confidence": 0.0,
                    "canonical_type": field_types.get(k, "string"),
                }
                continue
            try:
                scored = compute_confidence(
                    value=str(val),
                    canonical_key=k,
                    canonical_type=field_types.get(k, "string"),
                    validation_rules=field_rules.get(k, []),
                    source_key="llm_line_item_array",
                    party_id=None,
                    all_mapped={},
                )
                conf = float(scored.get("score", 0.5))
            except Exception:
                conf = 0.5
            canonical[k] = {
                "value": str(val),
                "confidence": round(conf, 4),
                "canonical_type": field_types.get(k, "string"),
            }
        instances.append({
            "record_index": i,
            "canonical_fields": canonical,
        })
    return instances


@trace
def _as_float(v):
    if v is None:
        return None
    try:
        return float(str(v).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


@trace
def _fix_line_math(
    items: list[dict],
    canonical_keys: list[str],
    field_types: dict[str, str],
    fallback_rows: list[dict] | None = None,
) -> list[dict]:
    """For each line-item row, enforce `quantity × unit_price ≈
    total_price` by searching for a valid triple (q, u, t) among the
    numeric values actually present in the row.

    Search set for each row (deduped, numeric-parseable):
      • `quantity`, `unit_price`, `total_price` from the current item
      • `quantity`, `unit_price`, `total_price` from the parallel
        `fallback_rows[i]` entry if provided (typically the structural
        extraction of the same line). This lets the math check draw
        from EVERY numeric the structural extractor captured, not just
        the three currently mapped — so a row whose structural mapping
        grabbed four numerics and shuffled three of them can still be
        fixed by finding the right triple.

    Rows that already satisfy the relation are untouched.
    """
    required = ("quantity", "unit_price", "total_price")
    numeric_types = {"currency", "float", "integer"}
    if not all(
        k in canonical_keys and field_types.get(k) in numeric_types
        for k in required
    ):
        return items

    from itertools import permutations

    tol = 0.01
    out: list[dict] = []
    for i, item in enumerate(items):
        qty = _as_float(item.get("quantity"))
        up = _as_float(item.get("unit_price"))
        tp = _as_float(item.get("total_price"))

        @trace
        def _ok(q, u, t):
            if q is None or u is None or t is None:
                return False
            if abs(t) < 1e-9:
                return abs(q * u) < 0.01
            return abs(q * u - t) / abs(t) <= tol

        if _ok(qty, up, tp):
            out.append(item)
            continue

        # Gather candidate numeric values: current item's three slots
        # plus the parallel fallback row's three slots if available.
        candidates: list[float] = []
        seen_vals: set[float] = set()
        @trace
        def _add(v):
            f = _as_float(v)
            if f is None:
                return
            # Dedup with a small tolerance so float("10") and int(10)
            # don't appear twice.
            for s in seen_vals:
                if abs(s - f) < 1e-6:
                    return
            seen_vals.add(f)
            candidates.append(f)
        for v in (qty, up, tp):
            _add(v)
        if fallback_rows and i < len(fallback_rows):
            fb = fallback_rows[i] or {}
            for k in required:
                _add(fb.get(k))

        # Two-of-three fallback: if we know any two of (q, u, t) we can
        # derive the third via qty × unit_price = total_price. Forestry-
        # style POs often have only qty and unit_price printed, and
        # total_price is either missing or hallucinated by the LLM — so
        # permutation search won't trigger (only 2 candidates after
        # dedup). Solve directly for the missing slot using whichever
        # pair we have, preferring values pulled from the structural
        # extractor over the LLM output when both are present.
        @trace
        def _prefer(slot):
            v = _as_float(item.get(slot))
            if v is not None:
                return v
            if fallback_rows and i < len(fallback_rows):
                fb = fallback_rows[i] or {}
                return _as_float(fb.get(slot))
            return None

        q_known = _prefer("quantity")
        u_known = _prefer("unit_price")
        t_known = _prefer("total_price")
        known_count = sum(1 for v in (q_known, u_known, t_known) if v is not None)
        if known_count == 2:
            if q_known is None and u_known is not None and t_known is not None and u_known != 0:
                q_known = t_known / u_known
                # Round to integer if it comes out clean (expected for
                # quantity) — avoids returning 9.999999 artefacts from
                # float division.
                if abs(q_known - round(q_known)) < 0.01:
                    q_known = round(q_known)
            elif u_known is None and q_known is not None and t_known is not None and q_known != 0:
                u_known = t_known / q_known
            elif t_known is None and q_known is not None and u_known is not None:
                t_known = q_known * u_known
            if all(v is not None for v in (q_known, u_known, t_known)):
                fixed = dict(item)
                fixed["quantity"] = (
                    int(q_known) if q_known == int(q_known) else q_known
                )
                fixed["unit_price"] = u_known
                fixed["total_price"] = t_known
                out.append(fixed)
                continue

        if len(candidates) < 3:
            out.append(item)
            continue

        base_triple = (qty, up, tp)
        best_perm: tuple[float, float, float] | None = None
        best_score = float("inf")
        # Explicitly iterate permutations of 3 from the candidate set.
        for perm in permutations(candidates, 3):
            q2, u2, t2 = perm
            if not _ok(q2, u2, t2):
                continue
            # Prefer the permutation whose values are CLOSEST to the
            # original triple — minimises disruption, only swapping
            # what the math forces us to change.
            hamming = sum(
                1 for a, b in zip(perm, base_triple)
                if (a is None) != (b is None) or (
                    a is not None and b is not None and abs(a - b) > 1e-6
                )
            )
            if hamming < best_score:
                best_score = hamming
                best_perm = perm

        if best_perm is None:
            out.append(item)
            continue

        fixed = dict(item)
        q2, u2, t2 = best_perm
        fixed["quantity"] = int(q2) if q2 == int(q2) else q2
        fixed["unit_price"] = u2
        fixed["total_price"] = t2
        out.append(fixed)
    return out


# ── Re-run instances with a different schema ──────────────────────────────

@trace
def _rerun_instances_with_schema(
    stages_snapshot: dict,
    schema,  # CanonicalSchema for line items (or whatever)
    previous_instances: list[dict],
) -> list[dict]:
    """Given already-computed block instances (which carry start/end_page
    and block_id), re-run the LLM extraction on each block's text using a
    *different* schema — typically the JSON Schema's line-item shape.
    Returns a parallel list with canonical_fields keyed by the new schema's
    field names. Preserves `record_index`, `block_id`, and page info."""
    tokens = stages_snapshot.get("_tokens_data") or {}
    pages = tokens.get("pages") or []
    if not pages or not previous_instances:
        return previous_instances

    try:
        from ..general_pipeline.block_splitter import (
            detect_section_anchor, split_into_blocks_with_rows, build_pseudo_page,
            _detect_page_header_lines, _normalise_line,
        )
        from ..general_pipeline.llm_phases import (
            make_client, phase_refine_canonical, Tokens,
        )
        from ..layout.confidence_scorer import compute_confidence
        from ..layout.column_aligner import (
            align_block_columns, assign_column_values_to_canonical,
        )
    except Exception:
        return previous_instances

    anchor = detect_section_anchor(pages)
    blocks: list[dict] = []
    if anchor:
        blocks = split_into_blocks_with_rows(pages, anchor["positions"])
    if not blocks:
        return previous_instances

    header_lines = _detect_page_header_lines(pages)
    try:
        client, model = make_client()
    except Exception:
        return previous_instances

    money_keys = [
        f.field_key for f in schema.fields if f.type in ("currency", "float")
    ]

    relabelled: list[dict] = []
    for i, (block, prev) in enumerate(zip(blocks, previous_instances)):
        cleaned = [
            line for line in block["lines"]
            if _normalise_line(line) not in header_lines
        ] if header_lines else block["lines"]
        pseudo = build_pseudo_page(cleaned)
        if not pseudo["words"]:
            relabelled.append(prev)
            continue
        tk = Tokens()
        try:
            mapped = phase_refine_canonical(
                schema=schema,
                current_mapped={},
                problems=[],
                td={"pages": [pseudo]},
                client=client,
                model=model,
                tracker=tk,
                pass_num=1,
            ) or {}
        except Exception:
            relabelled.append(prev)
            continue

        # Structural column alignment — overrides the LLM for money-typed
        # line-item fields (unit_price / total_price / quantity), which
        # the small model frequently swaps across the NET / UNIT PRICE /
        # TOTAL PRICE row. The column aligner reads them by x-position
        # which is unambiguous.
        struct_values: dict[str, str] = {}
        if money_keys and block.get("rows"):
            try:
                aligned = align_block_columns(block["rows"])
                struct_values = assign_column_values_to_canonical(
                    aligned, money_keys,
                )
            except Exception:
                struct_values = {}
        if struct_values:
            for k, v in struct_values.items():
                if v and str(v).strip():
                    mapped[k] = v

        canonical: dict[str, dict] = {}
        for f in schema.fields:
            val = mapped.get(f.field_key)
            if val is None or str(val).strip() == "":
                canonical[f.field_key] = {
                    "value": "",
                    "confidence": 0.0,
                    "canonical_type": f.type,
                }
                continue
            source = "column_aligned" if f.field_key in struct_values else "llm_line_item"
            try:
                scored = compute_confidence(
                    value=str(val),
                    canonical_key=f.field_key,
                    canonical_type=f.type,
                    validation_rules=f.validation_rules,
                    source_key=source,
                    party_id=None,
                    all_mapped={},
                )
                conf = float(scored.get("score", 0.5))
            except Exception:
                conf = 0.5
            if source == "column_aligned":
                conf = min(1.0, conf + 0.05)
            canonical[f.field_key] = {
                "value": str(val),
                "confidence": round(conf, 4),
                "canonical_type": f.type,
            }

        relabelled.append({
            "record_index": prev.get("record_index", i),
            "block_id": prev.get("block_id") or block.get("block_id"),
            "block_anchor": prev.get("block_anchor"),
            "start_page": prev.get("start_page", block["start_page"] + 1),
            "end_page": prev.get("end_page", block["end_page"] + 1),
            "canonical_fields": canonical,
        })
    return relabelled


# ── Per-page LLM extraction (fallback when no repeating anchor found) ─────
# When a PDF has a separate PO / invoice on each page, the block_repeat_algo
# record extractor tends to misalign (blocks bleed across pages). Running the
# LLM refine prompt once per page pulls each page's canonical fields from
# the actual page text, which is much more reliable.

@trace
def _page_instances(stages_snapshot: dict, schema_id: str) -> list[dict]:
    """Run phase_refine_canonical on each page separately. Returns one
    instance per page that yielded at least one canonical value."""
    tokens = stages_snapshot.get("_tokens_data") or {}
    pages = tokens.get("pages") or []
    if len(pages) < 2:
        return []

    # Lazy imports so this module stays importable in lightweight test contexts.
    try:
        from ..schema.schema import schema_store
        from ..general_pipeline.llm_phases import (
            make_client, phase_refine_canonical, Tokens,
        )
        from ..layout.confidence_scorer import compute_confidence
    except Exception:
        return []

    schema = schema_store.get(schema_id) if schema_id else None
    if not schema:
        return []

    try:
        client, model = make_client()
    except Exception:
        return []

    instances: list[dict] = []
    for i, page in enumerate(pages):
        sub_td = {"pages": [page]}
        tk = Tokens()
        try:
            # Single pass — we only need the fresh-read extraction; the full
            # multi-pass refine loop is overkill for a one-page PO block.
            mapped = phase_refine_canonical(
                schema=schema,
                current_mapped={},
                problems=[],
                td=sub_td,
                client=client,
                model=model,
                tracker=tk,
                pass_num=1,
            ) or {}
        except Exception:
            continue

        if not any(v for v in mapped.values() if v):
            continue

        # Rescore each returned value with the standard confidence scorer
        # so per-page instances share the scoring model of document-level
        # fields. Tiny scoring loop — no LLM calls.
        canonical: dict[str, dict] = {}
        for f in schema.fields:
            val = mapped.get(f.field_key)
            if val is None or str(val).strip() == "":
                canonical[f.field_key] = {
                    "value": "",
                    "confidence": 0.0,
                    "canonical_type": f.type,
                }
                continue
            try:
                scored = compute_confidence(
                    value=str(val),
                    canonical_key=f.field_key,
                    canonical_type=f.type,
                    validation_rules=f.validation_rules,
                    source_key="llm_page_extract",
                    party_id=None,
                    all_mapped={},
                )
                conf = float(scored.get("score", 0.5))
            except Exception:
                conf = 0.5
            canonical[f.field_key] = {
                "value": str(val),
                "confidence": round(conf, 4),
                "canonical_type": f.type,
            }

        instances.append({
            "record_index": i,
            "page": page.get("page") or i + 1,
            "canonical_fields": canonical,
        })
    return instances


# ── Confidence shaping ─────────────────────────────────────────────────────

@trace
def _canonical_payload(session: dict, stages_snapshot: dict | None = None) -> dict:
    """Reduce a review session to the stable client contract.

    Returns:
        {
          "canonical_fields": {
            "<field_key>": {
               "value": <str>,
               "confidence": <float>,
               "canonical_type": <str>,
               "required": <bool>,
               "status": "pending" | "accepted" | "rejected" | "edited",
               "edited_value": <str | None>
            },
            ...
          },
          "low_confidence_fields": [<field_key>, ...],
          "meets_threshold": <bool>
        }
    """
    fields = session.get("fields", [])
    out: dict[str, dict] = {}
    low: list[str] = []
    for f in fields:
        key = f.get("field_key")
        if not key:
            continue
        value = (
            f.get("edited_value")
            if f.get("status") == "edited" and f.get("edited_value") is not None
            else f.get("raw_value", "")
        )
        conf = float(f.get("confidence") or 0.0)
        out[key] = {
            "value": value,
            "confidence": round(conf, 4),
            "canonical_type": f.get("canonical_type", "string"),
            "required": bool(f.get("required", False)),
            "status": f.get("status", "pending"),
            "edited_value": f.get("edited_value"),
        }
        # Threshold rules (in priority order):
        #   • Accepted / edited fields — already human-approved, skip.
        #   • Required field with no value — always low-confidence.
        #   • Non-required field with no value — fine, skip.
        #   • Any pending field with a value but conf < threshold — low.
        status = f.get("status", "pending")
        required = bool(f.get("required", False))
        has_value = bool(str(value).strip()) if value is not None else False
        if status in ("accepted", "edited"):
            continue
        if not has_value:
            if required:
                low.append(key)
            continue
        if conf < EXCEPTION_REVIEW_CONFIDENCE_THRESHOLD:
            low.append(key)

    # ── Per-record instances (multi-PO / multi-invoice docs) ────────────
    # Only compute when we have a fresh stages snapshot from the current
    # pipeline run. When we're re-serving a polled session we skip the
    # expensive per-record LLM mapping — the record-level mapping was
    # already applied during the original /extract call and the output
    # is deterministic from the persisted session data.
    instances: list[dict] = []
    if stages_snapshot is not None:
        # Extraction strategy, in order of preference:
        #   1. Block-split: detect a repeating section-start label and run
        #      the LLM per record block. Best for summary bills and batch
        #      documents where the block boundary is explicit in text.
        #   2. Per-page: no repeating anchor found. Each page becomes its
        #      own instance. Good for multi-page docs that aren't batches.
        #   3. Per-record: tabular / non-paginated sources fall back to
        #      the pipeline's own record extraction.
        tokens = stages_snapshot.get("_tokens_data") or {}
        pages = tokens.get("pages") or []
        schema_id = session.get("schema_id") or ""
        if schema_id and pages:
            instances = _block_instances(stages_snapshot, schema_id)
        if not instances and len(pages) >= 2 and schema_id:
            instances = _page_instances(stages_snapshot, schema_id)
        if not instances:
            instances = _record_instances(session, stages_snapshot)

    # Promote per-instance canonical values into the top-level
    # canonical_fields dict with numbered suffixes so a caller that just
    # iterates `canonical_fields` sees every batch — `tax_1, tax_2, …,
    # total_1, total_2, …`. Document-level fields keep their bare key.
    for inst_i, inst in enumerate(instances, start=1):
        for ck, info in inst["canonical_fields"].items():
            numbered = f"{ck}_{inst_i}"
            if numbered in out:
                continue
            out[numbered] = {
                "value": info["value"],
                "confidence": info["confidence"],
                "canonical_type": info.get("canonical_type", "string"),
                "required": False,     # per-instance fields never block
                "status": "pending",
                "edited_value": None,
            }
            if info["value"] and info["confidence"] < EXCEPTION_REVIEW_CONFIDENCE_THRESHOLD:
                low.append(numbered)

    return {
        "canonical_fields": out,
        "instances": instances,
        "low_confidence_fields": low,
        "meets_threshold": len(low) == 0,
    }


@trace
def _envelope(
    session: dict,
    extra: dict | None = None,
    stages_snapshot: dict | None = None,
) -> dict:
    """Wrap a _canonical_payload in the standard response envelope.

    Pass `stages_snapshot` on the initial /extract call so per-record
    canonical mapping can run while the pipeline result is still in
    memory. On polled GETs we don't have it and `instances` will come
    back empty (the envelope still carries any flat numbered fields
    that were surfaced on the original call)."""
    payload = _canonical_payload(session, stages_snapshot=stages_snapshot)
    body = {
        "session_id": session.get("session_id"),
        "status": session.get("status"),
        "party_id": (session.get("party") or {}).get("party_id"),
        "doc_info_type": (session.get("document") or {}).get("doc_info_type"),
        "schema_id": session.get("schema_id"),
        "filename": (session.get("document") or {}).get("filename"),
        **payload,
    }
    if extra:
        body.update(extra)
    return body


# ── Webhook registry ────────────────────────────────────────────────────────
# Persisted inline on the session JSON so callbacks survive a process
# restart. Fire-and-forget POST — a webhook failure never blocks the API
# response path.

_CALLBACK_KEY = "_live_callback_url"


@trace
def register_callback(session_id: str, callback_url: str) -> None:
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")
    session[_CALLBACK_KEY] = callback_url
    _save_session(session)


@trace
def _fire_callback(session: dict) -> None:
    """POST the final envelope to the caller's callback URL.

    Runs in a background thread — this never blocks the review approve/
    reject path. A non-2xx response is logged but doesn't retry; the
    caller can still GET the session for the final result.
    """
    url = session.get(_CALLBACK_KEY)
    if not url:
        return

    body = _envelope(session)

    @trace
    def _send() -> None:
        try:
            with httpx.Client(timeout=10.0) as client:
                client.post(url, json=body)
        except Exception:
            # Best-effort webhook; caller can always poll.
            pass

    threading.Thread(target=_send, daemon=True).start()


# Hook into approve/reject so any registered callback fires when a human
# reviewer closes out the session. We patch at import time instead of
# editing human_review.py because the hook is specific to the live-service
# use case — the mapping-review UI doesn't need it.

from ..general_pipeline import human_review as _hr  # noqa: E402

_original_approve = _hr.approve_session
_original_reject = _hr.reject_session


@trace
def _approve_with_callback(session_id: str):
    result = _original_approve(session_id)
    session = get_session(session_id)
    if session:
        _fire_callback(session)
    return result


@trace
def _reject_with_callback(session_id: str):
    result = _original_reject(session_id)
    session = get_session(session_id)
    if session:
        _fire_callback(session)
    return result


# Only patch once — repeated imports during tests must not double-wrap.
if not getattr(_hr, "_live_callback_patched", False):
    _hr.approve_session = _approve_with_callback
    _hr.reject_session = _reject_with_callback
    _hr._live_callback_patched = True


# ═══════════════════════════════════════════════════════════════════════════════
#  Endpoints
# ═══════════════════════════════════════════════════════════════════════════════


@router.post("/extract")
@trace
async def live_extract(
    file: UploadFile = File(...),
    party_id: str = Form(...),
    doc_type: str = Form(...),
    schema_id: Optional[str] = Form(None),
    callback_url: Optional[str] = Form(None),
):
    """Submit a document for live canonical-field extraction.

    Response
    --------
    HTTP 200 — all fields cleared the confidence threshold:
      {
        "status": "complete",
        "session_id": "...",
        "canonical_fields": {...},
        "meets_threshold": true
      }

    HTTP 202 — at least one field needs human review:
      {
        "status": "pending_review",
        "session_id": "...",
        "canonical_fields": {...},          # best-guess values so far
        "low_confidence_fields": [...],     # which ones triggered review
        "meets_threshold": false,
        "poll_url": "/api/live/extract/{id}"
      }
    Poll `poll_url` until status flips to "complete" or "rejected", OR
    register `callback_url` to have the final payload POSTed to your
    server automatically once review finishes.
    """
    content = await file.read()
    filepath = _save_upload(file, content)

    ctx = {
        "submitter": party_id,
        "doc_info_type": doc_type,
    }
    if schema_id:
        ctx["schema_id"] = schema_id

    try:
        stages = run_pipeline(filepath, **ctx)
    except Exception as e:
        raise HTTPException(500, f"Pipeline failure: {e}")

    sid = stages.get("review", {}).get("session_id")
    if not sid:
        raise HTTPException(500, "Pipeline did not produce a review session")

    # Cache tokens sidecar so the review UI / tracing endpoints stay fast.
    tokens_in_mem = stages.get("_tokens_data")
    if tokens_in_mem is not None:
        try:
            _tokens_sidecar_path(sid).write_text(
                json.dumps(tokens_in_mem, default=str), encoding="utf-8"
            )
        except Exception:
            pass

    # Reflect caller-supplied identifiers onto the session so the review
    # screen and downstream LayoutProfile are attributed correctly.
    session = get_session(sid)
    if session is None:
        raise HTTPException(500, f"Session {sid} missing after extraction")
    session.setdefault("party", {})["party_id"] = party_id
    session["party"]["party_name"] = party_id
    session["schema_id"] = schema_id or session.get("schema_id", "")
    session.setdefault("document", {})["doc_info_type"] = doc_type
    if callback_url:
        session[_CALLBACK_KEY] = callback_url
    _save_session(session)

    # Build the full envelope (incl. per-record instances) using the
    # still-in-memory stages. Also re-derive meets_threshold from that
    # envelope — `payload` above only saw document-level fields.
    full_envelope = _envelope(
        session,
        extra={"threshold": EXCEPTION_REVIEW_CONFIDENCE_THRESHOLD},
        stages_snapshot=stages,
    )
    meets = full_envelope.get("meets_threshold", False)

    if meets:
        full_envelope["status"] = "complete"
        try:
            _original_approve(sid)
        except Exception:
            pass
        return JSONResponse(status_code=200, content=json.loads(json.dumps(full_envelope, default=str)))

    full_envelope["status"] = "pending_review"
    full_envelope["poll_url"] = f"/api/live/extract/{sid}"
    return JSONResponse(status_code=202, content=json.loads(json.dumps(full_envelope, default=str)))


@router.get("/extract/{session_id}")
@trace
def live_extract_status(session_id: str):
    """Poll the status of a live-extract request.

    Once review is approved, returns the final canonical fields — edited
    values replace originals, rejected fields are dropped, and `status`
    flips to "complete".
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    state = session.get("status", "pending_review")
    if state == "approved":
        final = get_final_extraction(session_id) or {}
        payload = _canonical_payload(session)
        # When approved, status to the caller is "complete" — the internal
        # "approved" label is a review-lifecycle term, the live contract
        # uses a noun the caller can act on.
        body = {
            "session_id": session_id,
            "status": "complete",
            "party_id": (session.get("party") or {}).get("party_id"),
            "doc_info_type": (session.get("document") or {}).get("doc_info_type"),
            "schema_id": session.get("schema_id"),
            "filename": (session.get("document") or {}).get("filename"),
            "canonical_fields": payload["canonical_fields"],
            "final_values": final.get("canonical_fields", {}),
            "meets_threshold": True,
        }
        return JSONResponse(status_code=200, content=json.loads(json.dumps(body, default=str)))

    if state == "rejected":
        body = _envelope(session, extra={"status": "rejected"})
        return JSONResponse(status_code=200, content=json.loads(json.dumps(body, default=str)))

    # Still pending review
    body = _envelope(
        session,
        extra={
            "status": "pending_review",
            "threshold": EXCEPTION_REVIEW_CONFIDENCE_THRESHOLD,
            "poll_url": f"/api/live/extract/{session_id}",
        },
    )
    return JSONResponse(status_code=202, content=json.loads(json.dumps(body, default=str)))


class CallbackBody(BaseModel):
    callback_url: str


@router.post("/extract/{session_id}/callback")
@trace
def live_extract_set_callback(session_id: str, body: CallbackBody):
    """Attach (or replace) a webhook URL on an existing live-extract session.

    Useful if the caller couldn't provide one at submission time. Fires once
    per session on approve or reject; a failed webhook does NOT retry.
    """
    register_callback(session_id, body.callback_url)
    return {"session_id": session_id, "callback_url": body.callback_url}


@router.post("/extract/{session_id}/cancel")
@trace
def live_extract_cancel(session_id: str):
    """Abandon a pending-review live-extract session.

    Marks the session rejected so the review queue clears it and any
    registered callback fires with the rejection payload.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")
    if session.get("status") != "pending_review":
        raise HTTPException(400, f"Session already {session.get('status')}")
    _reject_with_callback(session_id)
    return {"session_id": session_id, "status": "cancelled"}


# ═══════════════════════════════════════════════════════════════════════════════
#  Structured extraction — caller supplies a JSON Schema describing the
#  output they want back, e.g. a nested {header, line_items[]} PO schema.
# ═══════════════════════════════════════════════════════════════════════════════


@router.post("/extract-structured")
@trace
async def live_extract_structured(
    file: UploadFile = File(...),
    party_id: str = Form(...),
    doc_type: str = Form(...),
    json_schema: str = Form(
        ..., description="JSON-Schema Draft 2020-12 document describing the "
                         "desired output shape (e.g. {header, line_items[]}).",
    ),
    callback_url: Optional[str] = Form(None),
):
    """Run the pipeline using a caller-supplied JSON Schema.

    The schema can be any Draft 2020-12 document with:
      • a `header` object (or top-level scalar properties) describing
        document-level fields;
      • an optional `line_items` array of objects describing per-record
        line items (one entry per pipeline-detected block / record).

    Returns a response shaped to the schema itself:
        {
          "session_id": "...",
          "status": "complete" | "pending_review",
          "extraction": {
            "header": { ... },
            "line_items": [ ... ],
            "_meta": { confidences, schema_id, ... }
          },
          "meets_threshold": <bool>,
          "low_confidence_fields": [ ... ]
        }
    """
    from ..schema.json_schema_adapter import (
        JsonSchemaAdapter, looks_like_json_schema,
    )
    from ..schema.schema import schema_store

    try:
        schema_doc = json.loads(json_schema)
    except json.JSONDecodeError as e:
        raise HTTPException(400, f"json_schema is not valid JSON: {e}")

    if not looks_like_json_schema(schema_doc):
        raise HTTPException(
            400,
            "json_schema must be a JSON Schema Draft 2020-12 document "
            "(missing $schema / type:object / properties).",
        )

    # Derive a stable schema_id from the party + schema title. This lets
    # the pipeline reuse the schema on repeat documents from the same
    # party and lets us persist it for the review UI.
    title_slug = re.sub(
        r"[^a-z0-9]+", "_",
        str(schema_doc.get("title", "custom_schema")).lower(),
    ).strip("_") or "custom_schema"
    derived_schema_id = f"{party_id}__{title_slug}"

    adapter = JsonSchemaAdapter(derived_schema_id, schema_doc)
    canonical = adapter.to_canonical_schema()
    if not canonical.fields:
        raise HTTPException(
            400,
            "The supplied JSON Schema has no extractable header properties. "
            "Define at least one scalar property under `header` or at the "
            "top level.",
        )

    # Register the derived schema in the in-memory store so the pipeline
    # and the review UI can look it up by id. Not persisted to disk to
    # keep caller-supplied schemas out of the shared catalog.
    schema_store._schemas[(canonical.schema_id, canonical.version)] = canonical

    # Run extraction — identical to /extract, just with our derived schema.
    content = await file.read()
    filepath = _save_upload(file, content)
    ctx = {
        "submitter": party_id,
        "doc_info_type": doc_type or adapter.doc_info_type,
        "schema_id": canonical.schema_id,
    }
    try:
        stages = run_pipeline(filepath, **ctx)
    except Exception as e:
        raise HTTPException(500, f"Pipeline failure: {e}")

    sid = stages.get("review", {}).get("session_id")
    if not sid:
        raise HTTPException(500, "Pipeline did not produce a review session")

    tokens_in_mem = stages.get("_tokens_data")
    if tokens_in_mem is not None:
        try:
            _tokens_sidecar_path(sid).write_text(
                json.dumps(tokens_in_mem, default=str), encoding="utf-8"
            )
        except Exception:
            pass

    session = get_session(sid)
    if session is None:
        raise HTTPException(500, f"Session {sid} missing after extraction")
    session.setdefault("party", {})["party_id"] = party_id
    session["party"]["party_name"] = party_id
    session["schema_id"] = canonical.schema_id
    session.setdefault("document", {})["doc_info_type"] = ctx["doc_info_type"]
    if callback_url:
        session[_CALLBACK_KEY] = callback_url
    # Persist the original JSON Schema on the session so the review UI
    # and future polls can reshape the response without the caller
    # needing to resubmit it.
    session["_live_json_schema"] = schema_doc
    _save_session(session)

    # Reuse live_api's own scoring path to compute instances + thresholds,
    # then reshape into the JSON Schema output structure.
    envelope = _envelope(
        session,
        extra={"threshold": EXCEPTION_REVIEW_CONFIDENCE_THRESHOLD},
        stages_snapshot=stages,
    )
    header_values = envelope.get("canonical_fields", {}) or {}
    instances = envelope.get("instances", []) or []

    # Two paths for line_items, depending on whether the document has a
    # repeating record anchor (multi-PO batch bill like grainger) or is a
    # single-PO document:
    #
    # • Multi-block: per-block LLM pass using the line-item schema →
    #   one line_items entry per block. shape_response returns
    #   `documents[]` with one {header, line_items} per block.
    #
    # • Single-block: the whole document IS one PO. Run a single LLM
    #   array-extraction pass asking for every line item in the table.
    #   Structural column alignment provides numeric overrides so
    #   quantities and prices line up with the rendered columns.
    header_instances = instances
    line_item_instances: list[dict] = []
    is_true_batch = False
    line_item_schema = adapter.line_item_canonical_schema()
    if line_item_schema:
        schema_store._schemas[
            (line_item_schema.schema_id, line_item_schema.version)
        ] = line_item_schema
        # Choose the line-item extraction path by whether the pipeline
        # actually found a repeating record-anchor. Per-page fallback
        # instances DO produce `len(header_instances) > 1` but the doc
        # is still logically one record — routing those through the
        # multi-block line-item re-run yields one empty line_item per
        # page. Only go multi-block when a real block anchor fired.
        from ..general_pipeline.block_splitter import detect_section_anchor
        _td = stages.get("_tokens_data") or {}
        _pages = _td.get("pages") or []
        _anchor = detect_section_anchor(_pages) if _pages else None
        is_true_batch = bool(_anchor) and _anchor.get("count", 0) >= 3
        if is_true_batch:
            line_item_instances = _rerun_instances_with_schema(
                stages, line_item_schema, header_instances,
            )
        else:
            # Single-record document (single-PO, even across pages):
            # extract every line item structurally from the whole doc.
            line_item_instances = _extract_line_items_single_doc(
                stages, line_item_schema,
            )

    # Route to the multi-doc shape ONLY when a real batch anchor fired.
    # Per-page fallback instances on a single-record document are not
    # a batch — shape_response should use the single-doc layout with
    # doc-level canonical_fields as the header and all line items in
    # one array.
    shape_header_instances = header_instances if is_true_batch else []
    structured = adapter.shape_response(
        header_values=header_values,
        header_instances=shape_header_instances,
        line_item_instances=line_item_instances,
    )

    body = {
        "session_id": sid,
        "status": "complete" if envelope["meets_threshold"] else "pending_review",
        "party_id": party_id,
        "doc_info_type": ctx["doc_info_type"],
        "schema_id": canonical.schema_id,
        "filename": file.filename,
        "threshold": EXCEPTION_REVIEW_CONFIDENCE_THRESHOLD,
        "meets_threshold": envelope["meets_threshold"],
        "low_confidence_fields": envelope.get("low_confidence_fields", []),
        "extraction": structured,
    }
    if not envelope["meets_threshold"]:
        body["poll_url"] = f"/api/live/extract/{sid}"

    status_code = 200 if envelope["meets_threshold"] else 202

    if envelope["meets_threshold"]:
        try:
            _original_approve(sid)
        except Exception:
            pass

    return JSONResponse(
        status_code=status_code,
        content=json.loads(json.dumps(body, default=str)),
    )
