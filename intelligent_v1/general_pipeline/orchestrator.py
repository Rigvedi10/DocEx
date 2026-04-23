"""
orchestrator.py — Smart orchestrator with auto-prerequisite resolution.

Each stage can be called independently. If a stage is called on a raw file
instead of its expected input, the orchestrator automatically runs all
prerequisite stages first.

Stage dependency chain (8 stages):
  tokenize → classify → party_id → profile → fields → layout → llm → review
      1          2          3          4         5        6       7       8

Stages 1-7 are synchronous (algorithmic + LLM).
Stage 8 (review) is asynchronous — it creates a review session that a human
interacts with via API endpoints.

Entry points:
  run_pipeline(filepath, **ctx)     — Run stages 1-7, return results + review session
  run_from_stage(stage, input)      — Run a single stage on pre-computed input
  run_up_to_stage(stage, filepath)  — Run from raw file up to a stage

Standalone usage:
  python -m intelligent_v1.orchestrator <filepath>
  python -m intelligent_v1.orchestrator <filepath> --stage fields
  python -m intelligent_v1.orchestrator <filepath> --submitter acme-corp
"""

import contextlib, io, json, os, sys, tempfile, time
from pathlib import Path

from .tokenizer import (
    detect_file_type, pdf_to_tokens, image_to_tokens,
    extract_csv, extract_tsv, extract_excel, extract_text, page_lines,
)
from .classifier import classify_document, TokenPage, analyze_structure
from .field_extractor import (
    extract_all_fields, extract_all_fields_with_confidence, normalise_label,
)
from .layout_extractor import (
    run_extraction, extract_flat, extract_block_repeat,
    detect_table_start_y, extract_line_items_table,
)
from .llm_phases import (
    Tokens, make_client, phase_blueprint, phase_audit, phase_repair_fields,
)
from .party_identifier import stage_party_id
from ..layout.layout_profiler import stage_layout_profile
from ..logger.trace import trace


# ═══════════════════════════════════════════════════════════════════════════════
#  Pipeline hyperparameters
# ═══════════════════════════════════════════════════════════════════════════════

# Maximum number of LLM refinement passes before the document is handed to
# a human reviewer. Each pass re-examines only the fields that are still
# null or below their canonical threshold — cost scales with field count,
# not with pass number. Tune down for speed, up for stubborn document types.
LLM_REFINE_MAX_PASSES = 12

# Global minimum confidence for "resolved". When a field's canonical
# schema specifies its own `confidence_threshold`, that takes precedence.
LLM_REFINE_DEFAULT_THRESHOLD = 0.85
from .human_review import create_session as _create_review_session

# ── Stage names (in execution order) ─────────────────────────────────────────

STAGES = ["tokenize", "classify", "party_id", "profile", "fields", "layout", "llm", "refine", "review"]

@trace
def _stage_index(name: str) -> int:
    """Map a stage name (or alias) to its index. Raises on unknown."""
    aliases = {
        "tokenize": 0, "token": 0, "tok": 0, "1": 0,
        "classify": 1, "class": 1, "cls": 1, "2": 1,
        "party_id": 2, "party": 2, "sender": 2, "3": 2,
        "profile": 3, "layout_profile": 3, "4": 3,
        "fields": 4, "field": 4, "extract_fields": 4, "5": 4,
        "layout": 5, "extract": 5, "table": 5, "6": 5,
        "llm": 6, "audit": 6, "repair": 6, "7": 6,
        "refine": 7, "llm_refine": 7, "loop": 7, "8": 7,
        "review": 8, "human": 8, "hitl": 8, "9": 8,
    }
    idx = aliases.get(name.lower())
    if idx is not None:
        return idx
    raise ValueError(f"Unknown stage: {name!r}. Valid: {STAGES}")


# ── Single-stage runners ─────────────────────────────────────────────────────

@trace
def stage_tokenize(filepath: str) -> dict:
    """Stage 1: Detect file type and tokenize."""
    ftype = detect_file_type(filepath)
    if ftype == "pdf":
        return {"_ftype": "pdf", "_tokens": pdf_to_tokens(filepath),
                "_source": filepath}
    elif ftype == "image":
        return {"_ftype": "image", "_tokens": image_to_tokens(filepath),
                "_source": filepath}
    elif ftype == "csv":
        return {"_ftype": "csv", "_result": extract_csv(filepath),
                "_source": filepath}
    elif ftype == "tsv":
        return {"_ftype": "tsv", "_result": extract_tsv(filepath),
                "_source": filepath}
    elif ftype == "excel":
        return {"_ftype": "excel", "_result": extract_excel(filepath),
                "_source": filepath}
    else:
        return {"_ftype": "text", "_result": extract_text(filepath),
                "_source": filepath}


@trace
def stage_classify(data: dict) -> dict:
    """Stage 2: Classify document type."""
    td = data.get("_tokens")
    if td is None:
        data["_doc_type"] = data["_ftype"]
        return data
    doc_type = classify_document(td)
    data["_doc_type"] = doc_type
    pages = [TokenPage(p) for p in td["pages"]]
    data["_pages"] = pages
    data["_structure"] = analyze_structure(pages)
    return data


# stage_party_id is imported from party_identifier.py
# stage_layout_profile is imported from layout_profiler.py


@trace
def stage_fields(data: dict) -> dict:
    """Stage 5: Extract header fields with confidence scores.

    Profile-aware enhancements:
      - If layout_profile has row_filters → apply to CSV/tabular extraction
      - If layout_profile has section_anchors → restrict PDF extraction regions
      - If a source_key is missing, walk fallback_chains for alternatives
    """
    profile = data.get("_layout_profile")

    if data["_ftype"] not in ("pdf", "image"):
        raw_fields = data.get("_result", {}).get("fields", {})

        # Apply row_filters to structured data if profile says so
        if profile and profile.row_filters:
            recs = data.get("_result", {}).get("records", [])
            if isinstance(recs, list):
                skip = set()
                for rf in profile.row_filters:
                    skip.update(rf.skip_rows)
                if skip:
                    data["_result"]["records"] = [
                        r for i, r in enumerate(recs) if i not in skip
                    ]

        data["_fields"] = raw_fields
        data["_fields_schema"] = {}
        return data

    pages = data["_pages"]
    fields = {}
    schema = {}

    # Determine extraction regions from section_anchors
    anchors = profile.section_anchors if profile else []

    for page in pages:
        ty = detect_table_start_y(page)

        # If section_anchors exist, restrict field extraction to anchored regions
        if anchors:
            from .tokenizer import page_lines as _pl
            lines = _pl({"words": page.words, "boxes": page.boxes})
            for anchor in anchors:
                if not anchor.extract_after:
                    # Extract only ABOVE the anchor text
                    for li, line in enumerate(lines):
                        if anchor.anchor_text.upper() in line.upper():
                            # Approximate y from line index
                            ys = page.unique_ys(tol=8)
                            if li < len(ys):
                                ty = min(ty, ys[li])
                            break

        fields.update(extract_all_fields(page, ty))
        schema.update(extract_all_fields_with_confidence(page, ty))

    # Walk fallback chains for missing canonical fields
    if profile and profile.fallback_chains:
        for chain in profile.fallback_chains:
            if chain.canonical_key not in fields:
                for alt_key in chain.source_keys:
                    if alt_key in fields:
                        fields[chain.canonical_key] = fields[alt_key]
                        if alt_key in schema:
                            schema[chain.canonical_key] = dict(schema[alt_key])
                        break

    data["_fields"] = fields
    data["_fields_schema"] = schema
    return data


@trace
def _apply_transform(value: str, transform) -> str:
    """Apply a single Transform to a raw value string."""
    import re as _re
    from datetime import datetime as _dt

    t = transform.type
    cfg = transform.config

    if t == "regex_capture":
        m = _re.search(cfg.get("pattern", ""), str(value))
        if m:
            group = cfg.get("group", 0)
            return m.group(group)
    elif t == "date_parse":
        try:
            parsed = _dt.strptime(str(value), cfg.get("input_format", "%m/%d/%Y"))
            return parsed.strftime(cfg.get("output_format", "%Y-%m-%d"))
        except (ValueError, TypeError):
            pass
    elif t == "lookup_table":
        table = cfg.get("map", {})
        return table.get(str(value), str(value))
    elif t == "arithmetic":
        # Simple expression eval — only for trusted profile configs
        expr = cfg.get("expression", "")
        try:
            return str(eval(expr, {"__builtins__": {}}, {"value": float(value)}))
        except Exception:
            pass
    elif t == "slice":
        s, e = cfg.get("start", 0), cfg.get("end")
        return str(value)[s:e]

    return str(value)


@trace
def stage_layout(data: dict) -> dict:
    """Stage 6: Extract tables/blocks, then apply transforms + confidence tuning.

    Profile-aware enhancements:
      - Apply layout_profile.transforms to raw values
      - Apply confidence_overrides per canonical_key
      - Apply confidence_penalty from profile resolution
    """
    if data["_ftype"] not in ("pdf", "image"):
        return data

    td = data["_tokens"]
    tmp = tempfile.mkdtemp()
    tp = Path(tmp) / "tokens.json"
    tp.write_text(json.dumps(td))
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_extraction(str(tp))

    profile = data.get("_layout_profile")
    penalty = data.get("_confidence_penalty", 0.0)

    # Apply transforms to extracted field values
    if profile and profile.transforms:
        fields = result.get("fields", {})
        for tfm in profile.transforms:
            if tfm.source_key in fields:
                fields[tfm.source_key] = _apply_transform(
                    fields[tfm.source_key], tfm)

    # Apply confidence_overrides + penalty to the schema
    schema = data.get("_fields_schema", {})
    if profile and profile.confidence_overrides:
        for key, override in profile.confidence_overrides.items():
            if key in schema:
                schema[key]["confidence"] = override

    # Apply global confidence penalty (AI_FALLBACK = 0.20)
    if penalty > 0:
        for key in schema:
            schema[key]["confidence"] = max(0.0, schema[key]["confidence"] - penalty)

    data["_fields_schema"] = schema
    data["_result"] = result
    return data


@trace
def stage_llm(data: dict) -> dict:
    """Stage 6 — pass-through.

    Historical note:
    ----------------
    This stage used to run `phase_blueprint` + `phase_audit` +
    `phase_repair_fields` — up to three LLM calls on a fixed 60-line
    window of the document, touching only fields the audit thought were
    missing. That flow is now redundant:

      • Stage 7 (`stage_refine`) runs a single **holistic** LLM pass on
        pass #1 that shows the model every canonical field AND every
        current extraction. Its refinement loop (passes 2..N) then
        iteratively corrects anything still null, low-confidence, or
        mis-extracted — including high-confidence-but-wrong values
        that the old stage_llm repair could never catch.
      • Running the old audit/repair before stage_refine burns tokens
        and can seed stage_refine with bad values (e.g. ai_fallback
        zero-shot guesses that then need to be corrected).

    So stage 6 is now a no-op. Stage 7 is the sole LLM canonical-mapping
    step. The pipeline reads as:

        extract (stages 0-5) → LLM holistic refine (stage 7) → review (8)

    If you want the legacy blueprint/audit phases for debugging, call
    `phase_blueprint` / `phase_audit` / `phase_repair_fields` from
    `llm_phases.py` directly — they still exist untouched.
    """
    data["_tokens_used"] = data.get("_tokens_used") or Tokens().to_dict()
    # Explicit flag so downstream telemetry shows the stage ran but
    # intentionally did no LLM work.
    data["_stage_llm_skipped"] = True
    return data


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 7.5: iterative canonical refinement
# ═══════════════════════════════════════════════════════════════════════════════


@trace
def _normalise(s: str) -> str:
    """Loose equality for values we're comparing across passes — an LLM
    echo of '$ 1,600.55' should count as identical to the stored
    '1600.55'. Lowercase, strip whitespace and common currency noise."""
    if not s:
        return ""
    return (
        str(s).lower()
        .replace("$", "")
        .replace("€", "")
        .replace("£", "")
        .replace(",", "")
        .replace(" ", "")
        .strip()
    )


@trace
def _current_canonical_snapshot(data: dict) -> tuple[dict, object]:
    """Compute current canonical mapping using the same logic the review
    page uses. Returns (mapped_dict, schema_or_None)."""
    from .human_review import _build_mapped_fields, _resolve_schema

    phase0 = {
        "filename": data.get("_filename", ""),
        "file_type": data.get("_ftype", ""),
        "doc_type": data.get("_doc_type", ""),
        "doc_info_type": data.get("_doc_info_type", _PIPELINE_CTX.get("doc_info_type", "")),
    }
    schema_id = _PIPELINE_CTX.get("schema_id", "") or data.get("_schema_id", "")

    # Build a minimal pipeline_result-like dict so _build_mapped_fields can
    # read what it needs (extraction, fields_schema, tokens, forced party).
    result = data.get("_result", {}) or {}
    pseudo = {
        "phase0": phase0,
        "extraction": {k: v for k, v in result.items() if not k.startswith("_")},
        "fields_schema": data.get("_fields_schema", {}),
        "_tokens_data": data.get("_tokens"),
        "forced_party_id": _PIPELINE_CTX.get("submitter", "")
                          or (data.get("_party") or {}).get("party_id", ""),
        "phase1_party": data.get("_party") or {},
        "schema_id": schema_id,
    }
    mapped = _build_mapped_fields(pseudo, phase0, schema_id)
    schema = _resolve_schema(schema_id, phase0.get("doc_info_type", ""))
    return mapped, schema


@trace
def _extract_num(val):
    try:
        return float(str(val).replace(",", "").replace("$", "").strip())
    except (ValueError, TypeError):
        return None


@trace
def _collect_refinement_problems(mapped: dict, schema) -> list[dict]:
    """Return a list of fields that still need work. Includes:
      - Null / empty values
      - Values below confidence threshold
      - Cross-field math failures (e.g. total != subtotal + tax + shipping)
    Each entry becomes visible in the prompt so the LLM knows what to fix."""
    problems: list[dict] = []
    if not schema:
        return problems

    field_set = {f.field_key for f in schema.fields}

    for f in schema.fields:
        info = mapped.get(f.field_key) or {}
        val = str(info.get("value") or "").strip()
        conf = float(info.get("confidence", 0.0) or 0.0)
        threshold = f.confidence_threshold or LLM_REFINE_DEFAULT_THRESHOLD

        if not val:
            problems.append({
                "field_key": f.field_key,
                "type": f.type,
                "rules": list(f.validation_rules or []),
                "reason": "value is null — find it in the document",
            })
        elif conf < threshold:
            problems.append({
                "field_key": f.field_key,
                "type": f.type,
                "rules": list(f.validation_rules or []),
                "reason": (
                    f"current='{val[:40]}' confidence={conf:.2f} "
                    f"below threshold={threshold:.2f}"
                ),
            })

    # Cross-field math check: flag total if it doesn't add up.
    if "total" in field_set and "subtotal" in field_set:
        total_v = _extract_num((mapped.get("total") or {}).get("value"))
        sub_v = _extract_num((mapped.get("subtotal") or {}).get("value"))
        tax_v = _extract_num((mapped.get("tax") or {}).get("value")) if "tax" in field_set else None
        ship_v = _extract_num((mapped.get("shipping") or {}).get("value")) if "shipping" in field_set else None

        if total_v is not None and sub_v is not None:
            expected = sub_v + (tax_v or 0) + (ship_v or 0)
            if expected > 0 and abs(total_v - expected) / expected >= 0.02:
                # Flag total AND subtotal — we don't know which is wrong
                problem_keys = {p["field_key"] for p in problems}
                math_msg = (
                    f"MATH FAILURE: total={total_v} but "
                    f"subtotal({sub_v})+tax({tax_v or 0})+shipping({ship_v or 0})"
                    f"={expected:.2f}. One of these values is wrong."
                )
                if "total" not in problem_keys:
                    problems.append({
                        "field_key": "total",
                        "type": "currency",
                        "rules": [],
                        "reason": math_msg,
                    })
                if "subtotal" not in problem_keys:
                    problems.append({
                        "field_key": "subtotal",
                        "type": "currency",
                        "rules": [],
                        "reason": math_msg,
                    })

    return problems


@trace
def stage_refine(data: dict) -> dict:
    """Stage 7 — THE sole LLM canonical-mapping step.

    Single-responsibility contract after stage_llm was retired:

        Pass 1 is the **comprehensive initial LLM pass**. It shows the
        model every canonical field defined in the schema, every raw
        extraction we currently have (with confidences), and the
        document text. The model returns a value for each canonical
        field — either confirming the current one or supplying a
        correction. This replaces what stage_llm used to do
        (blueprint + audit + repair) with a single holistic call.

        Passes 2..N run the same holistic prompt again, each time
        seeing the updates merged in from the previous pass. They
        exist to drive null counts and low-confidence fields down.
        The loop stops early when:
          - no field is null or below its schema threshold, OR
          - two consecutive passes return identical output
            (convergence), OR
          - two consecutive passes return nothing usable.

    Upper bound: LLM_REFINE_MAX_PASSES (default 9). Each pass costs
    roughly one LLM call.

    The loop is holistic end-to-end — high-confidence wrong values get
    corrected on pass 1 just as readily as null fields do.

    Side effects on `data`:
      - `_result["fields"]` / `_fields_schema` patched with corrected
        values from successful refinements
      - `_refine_passes`          : int, how many passes actually ran
      - `_refine_problems_initial`: fields flagged BEFORE any LLM work
      - `_refine_problems_final`  : fields still flagged at exit
      - `_refine_corrections`     : every change the loop applied,
                                    with was_flagged telling you which
                                    ones were silent (high-conf wrong)
      - `_needs_human_review`     : True iff problems remain after N
                                    passes; False on clean exit
      - Token usage accumulates into `_tokens_used`
    """
    if data.get("_ftype") not in ("pdf", "image"):
        # Non-visual documents don't use the iterative LLM loop; trust
        # whatever map_to_schema produced and let a human triage if needed.
        mapped, schema = _current_canonical_snapshot(data)
        problems = _collect_refinement_problems(mapped, schema)
        data["_needs_human_review"] = bool(problems)
        data["_refine_passes"] = 0
        data["_refine_problems_final"] = problems
        return data

    mapped, schema = _current_canonical_snapshot(data)
    problems = _collect_refinement_problems(mapped, schema)

    data["_refine_passes"] = 0
    data["_refine_problems_initial"] = list(problems)

    if not schema:
        # No schema available — nothing to verify against
        data["_needs_human_review"] = bool(problems)
        data["_refine_problems_final"] = problems
        return data

    client, model = make_client()
    if not client:
        # No LLM available — can't verify, must defer to human
        data["_needs_human_review"] = bool(problems)
        data["_refine_problems_final"] = problems
        return data

    # Holistic rule: ALWAYS run at least one LLM pass, even when no
    # fields are flagged. A high-confidence-but-wrong value looks
    # indistinguishable from a correct one at the snapshot stage; the
    # only way to catch it is to ask the LLM to verify every field
    # against the document text. If the first pass confirms everything
    # (zero corrections, zero remaining problems), we exit after just
    # that one call — cheap insurance against silent failure.

    from .llm_phases import phase_refine_canonical

    tk_total = Tokens()
    # Fold in any tokens already tracked on this run
    prev = data.get("_tokens_used") or {}
    tk_total.calls = prev.get("calls", 0)
    tk_total.prompt = prev.get("prompt", 0)
    tk_total.completion = prev.get("completion", 0)

    td = data["_tokens"]
    result = data["_result"]
    fields_schema = data.setdefault("_fields_schema", {})

    # Track the LLM's output across passes so we can detect convergence
    # (two identical outputs in a row → no point continuing).
    last_signature: str | None = None
    # All high-to-low corrections the loop applied, for the telemetry.
    # Each entry: {field, from, to, pass, was_flagged}
    all_corrections: list[dict] = []

    for pass_num in range(1, LLM_REFINE_MAX_PASSES + 1):
        tk_pass = Tokens()
        patches = phase_refine_canonical(
            schema=schema,
            current_mapped=mapped,
            problems=problems,
            td=td,
            client=client,
            model=model,
            tracker=tk_pass,
            pass_num=pass_num,
            prior_corrections=all_corrections,
        )
        tk_total.calls += tk_pass.calls
        tk_total.prompt += tk_pass.prompt
        tk_total.completion += tk_pass.completion
        data["_refine_passes"] = pass_num

        # Holistic merge: the LLM returns values for EVERY canonical field
        # (or omits the ones it considers genuinely absent). Any value that
        # differs from what we currently have is a correction — apply it
        # whether the old value was high or low confidence. Identical
        # echoes are no-ops.
        applied_changes: list[str] = []
        flagged_keys = {p["field_key"] for p in problems}
        if patches:
            for k, v in patches.items():
                if v is None:
                    continue
                new_val = str(v).strip()
                if not new_val:
                    continue
                cur_val = str((mapped.get(k) or {}).get("value") or "").strip()
                if _normalise(new_val) == _normalise(cur_val):
                    continue  # LLM confirmed our value — no change
                applied_changes.append(k)
                all_corrections.append({
                    "field": k,
                    "from": cur_val or None,
                    "to": new_val,
                    "pass": pass_num,
                    "was_flagged": k in flagged_keys,  # True = was null/low-conf
                                                       # False = silent correction of
                                                       # a supposedly-confident value
                })
                result.setdefault("fields", {})[k] = new_val
                fields_schema[k] = {
                    "raw_value": new_val,
                    "confidence": 0.90,  # rescorer will replace this
                    "bounding_box": None,
                    "source": "llm_refine",
                }

        # Recompute canonical mapping & problems for the next iteration
        mapped, _ = _current_canonical_snapshot(data)
        problems = _collect_refinement_problems(mapped, schema)

        # Convergence detection: if the LLM's full output this pass is
        # identical to its previous full output AND no problems remain,
        # we're done. If it's identical but problems remain, more passes
        # won't help either — exit anyway.
        signature = json.dumps(patches, sort_keys=True, default=str) if patches else ""
        if signature and signature == last_signature:
            break
        last_signature = signature

        if not problems:
            break  # all fields resolved — early exit

        if not applied_changes:
            # No corrections AND LLM returned nothing — two such passes
            # in a row means further passes on the same text window are
            # unlikely to help.
            streak = data.get("_refine_empty_streak", 0) + 1
            data["_refine_empty_streak"] = streak
            if streak >= 2:
                break
        else:
            data["_refine_empty_streak"] = 0

    data["_tokens_used"] = tk_total.to_dict()
    data["_refine_problems_final"] = problems
    data["_refine_corrections"] = all_corrections
    data["_needs_human_review"] = bool(problems)
    return data


# ── Stage runner dispatch ─────────────────────────────────────────────────────

# Context kwargs that stage_party_id needs (submitter, sender_email)
_PIPELINE_CTX: dict = {}

@trace
def _run_stage(idx: int, data):
    """Dispatch to the right stage function."""
    if idx == 0:
        return stage_tokenize(data)  # data is a filepath here
    elif idx == 1:
        return stage_classify(data)
    elif idx == 2:
        return stage_party_id(data,
                              submitter=_PIPELINE_CTX.get("submitter"),
                              sender_email=_PIPELINE_CTX.get("sender_email"))
    elif idx == 3:
        # Pass doc_info_type from context to profile resolver
        data["_doc_info_type"] = _PIPELINE_CTX.get("doc_info_type", "")
        return stage_layout_profile(data)
    elif idx == 4:
        return stage_fields(data)
    elif idx == 5:
        return stage_layout(data)
    elif idx == 6:
        return stage_llm(data)
    elif idx == 7:
        return stage_refine(data)
    elif idx == 8:
        # Review is a no-op in the stage chain — it just marks that the
        # pipeline reached review stage. Actual review happens via API.
        data["_review_ready"] = True
        return data
    raise ValueError(f"Invalid stage index: {idx}")


# ── Auto-prerequisite runners ─────────────────────────────────────────────────

@trace
def run_up_to_stage(stage_name: str, filepath: str, **ctx) -> dict:
    """Run from raw file up to and including the named stage.
    Pass submitter= or sender_email= as context for party identification."""
    global _PIPELINE_CTX
    _PIPELINE_CTX = ctx
    target = _stage_index(stage_name)
    data = _run_stage(0, filepath)
    for i in range(1, target + 1):
        data = _run_stage(i, data)
    return data


@trace
def run_from_stage(stage_name: str, precomputed: dict, **ctx) -> dict:
    """Run a single stage on already-computed input."""
    global _PIPELINE_CTX
    _PIPELINE_CTX = ctx
    idx = _stage_index(stage_name)
    if idx == 0:
        raise ValueError("Use stage_tokenize(filepath) directly for stage 0")
    return _run_stage(idx, precomputed)


# ── Full pipeline ─────────────────────────────────────────────────────────────

@trace
def run_pipeline(filepath: str, **ctx) -> dict:
    """Run the full extraction + refinement pipeline.

    Stage layout (after stage_llm was retired to a pass-through):

        0  tokenize        raw bytes → word/box tokens
        1  classify        detect file type, doc_type, doc_info_type
        2  party_id        identify the sending party
        3  profile         resolve a saved LayoutProfile (if any)
        4  fields          algorithmic key/value + record extraction
        5  layout          apply profile transforms, section anchors
        6  llm             (pass-through — historical audit/repair,
                            now consolidated into stage 7)
        7  refine          HOLISTIC LLM CANONICAL-MAPPING LOOP
                             • Pass 1: model sees every canonical field
                               and every current extraction, returns a
                               value per field (confirm or correct).
                             • Passes 2..N: iterate until every field
                               clears its schema `confidence_threshold`
                               or the loop hits LLM_REFINE_MAX_PASSES.
        8  review          create the human review session (status is
                             "approved" iff refine cleared everything,
                             else "pending_review").

    Optional context kwargs:
      submitter      — HTTP header token for party identification
      sender_email   — Forwarding email address for party identification
      doc_info_type  — Document information type: "INVOICE", "PO", etc.
      schema_id      — Canonical schema to bind the extraction to
    """
    t0 = time.time()
    # Run through stage 7.5 (refine) — the iterative LLM loop that fills
    # null / low-confidence canonical fields before any human is asked.
    data = run_up_to_stage("refine", filepath, **ctx)

    result = data.get("_result", {})
    recs = result.get("records", [])
    rec_count = (len(recs) if isinstance(recs, list)
                 else sum(len(v) for v in recs.values()))

    stages = {
        "phase0": {
            "name": "Classification",
            "file_type": data.get("_ftype", "unknown"),
            "doc_type": data.get("_doc_type", "unknown"),
            "doc_info_type": data.get("_doc_info_type", ctx.get("doc_info_type", "")),
            "filename": Path(filepath).name,
        },
        "phase1_party": data.get("_party", {"party_id": None}),
        "phase1_profile": ({"profile_id": data["_profile"].profile_id,
                            "strategy": data.get("_resolution_strategy", "")}
                           if data.get("_profile") else {"matched": False}),
        "phase2": {
            "name": "Algorithmic Extraction",
            "fields_count": len(result.get("fields", {})),
            "records_count": rec_count,
        },
        "phase3_audit": {
            "name": "LLM Audit",
            "skipped": True,
            "note": "stage_llm is now a pass-through; see phase3_5_refine",
        },
        "phase3_repair": {
            "name": "LLM Repair",
            "skipped": True,
            "note": "stage_llm is now a pass-through; see phase3_5_refine",
        },
        "phase3_5_refine": {
            "name": "LLM Refinement Loop (holistic)",
            "passes": data.get("_refine_passes", 0),
            "max_passes": LLM_REFINE_MAX_PASSES,
            "initial_problems": [
                p["field_key"] for p in data.get("_refine_problems_initial", [])
            ],
            "final_problems": [
                p["field_key"] for p in data.get("_refine_problems_final", [])
            ],
            # Includes BOTH flagged fields that got filled AND high-
            # confidence fields the LLM decided were wrong. The latter
            # is the whole point of holistic refinement.
            "corrections": data.get("_refine_corrections", []),
            "needs_human_review": bool(data.get("_needs_human_review")),
        },
        "phase4": {
            "name": "Output Summary",
            "fields_count": len(result.get("fields", {})),
            "records_count": rec_count,
        },
        "tokens": data.get("_tokens_used", Tokens().to_dict()),
        "elapsed": round(time.time() - t0, 2),
        "extraction": {k: v for k, v in result.items() if not k.startswith("_")},
        "fields_schema": data.get("_fields_schema", {}),
        "source_filepath": str(filepath),
        # Propagate explicit schema_id so human_review.create_session can
        # restrict the review to canonical fields only.
        "schema_id": ctx.get("schema_id", "") or data.get("_schema_id", "") or "",
        # Caller-forced party_id (e.g. "Apply profile to new document").
        # Lets create_session look up the saved LayoutProfile and reuse
        # its anchor_mappings for direct source→canonical translation.
        "forced_party_id": ctx.get("submitter", "") or "",
        # The tokenized source document — kept out of the session JSON
        # (too large) but available to /extract for one-shot sidecar
        # caching so the reviewer never triggers a second tokenization.
        "_tokens_data": data.get("_tokens"),
        # True when the refinement loop couldn't resolve every canonical
        # field inside LLM_REFINE_MAX_PASSES. create_session uses this
        # to auto-approve clean sessions (skip human review) or keep
        # them as pending_review otherwise.
        "_needs_human_review": bool(data.get("_needs_human_review", True)),
    }

    # Stage 8: Create a review session for human-in-the-loop
    review = _create_review_session(stages)
    stages["review"] = {
        "session_id": review["session_id"],
        "status": review["status"],
        "field_count": len(review["fields"]),
        "review_url": f"/review/{review['session_id']}",
    }
    return stages


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="Run the extraction pipeline (full or partial)")
    ap.add_argument("filepath", help="Input file or tokens.json")
    ap.add_argument("--stage", default=None,
                    help=f"Run up to this stage: {', '.join(STAGES)}")
    ap.add_argument("--only", default=None,
                    help="Run ONLY this stage (input must be pre-computed JSON)")
    ap.add_argument("--submitter", default=None,
                    help="Submitter token for party identification")
    ap.add_argument("--email", default=None,
                    help="Sender email for party identification")
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    ctx = {}
    if args.submitter:
        ctx["submitter"] = args.submitter
    if args.email:
        ctx["sender_email"] = args.email

    if args.only:
        precomputed = json.loads(Path(args.filepath).read_text(encoding="utf-8"))
        data = run_from_stage(args.only, precomputed, **ctx)
        output = {}
        for k in ("_ftype", "_doc_type", "_fields", "_fields_schema",
                   "_party", "_profile"):
            if k in data:
                output[k.lstrip("_")] = data[k]
        if "_result" in data:
            output["extraction"] = {k: v for k, v in data["_result"].items()
                                     if not k.startswith("_")}
    elif args.stage:
        data = run_up_to_stage(args.stage, args.filepath, **ctx)
        output = {}
        for k in ("_ftype", "_doc_type", "_fields", "_fields_schema",
                   "_party", "_profile", "_tokens_used"):
            if k in data:
                output[k.lstrip("_")] = data[k]
        if "_result" in data:
            output["extraction"] = {k: v for k, v in data["_result"].items()
                                     if not k.startswith("_")}
    else:
        stages = run_pipeline(args.filepath, **ctx)
        output = stages
        ph = stages["phase0"]
        print(f"Type: {ph['file_type']} ({ph['doc_type']})")
        print(f"Party: {stages['phase1_party'].get('party_id', 'unknown')}")
        print(f"Fields: {stages['phase4']['fields_count']}  "
              f"Records: {stages['phase4']['records_count']}")
        print(f"LLM tokens: {stages['tokens']['total']}")
        print(f"Elapsed: {stages['elapsed']}s")

    if args.out:
        Path(args.out).write_text(
            json.dumps(output, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8")
        print(f"Written: {args.out}")
    elif args.stage or args.only:
        print(json.dumps(output, indent=2, default=str)[:3000])
