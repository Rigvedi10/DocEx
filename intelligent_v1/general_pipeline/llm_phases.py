"""
llm_phases.py — LLM extraction, audit, repair, and holistic refinement.

Architecture (after consolidation)
-----------------------------------
  phase_blueprint       — document structure description (used for debugging)
  phase_audit           — compare extraction to blueprint (used for debugging)
  phase_repair_fields   — fill missing fields from audit (used for debugging)
  phase_refine_canonical — **THE production LLM step**: holistic, iterative,
                           schema-aware refinement with cumulative context.

Default: Ollama at localhost:11434. Override with .env or env vars.
Token-minimised: prompts are structured, typed, and constraint-annotated.

Standalone usage:
    python -m final_general.llm_phases tokens.json extraction.json
"""

import json, os, re, sys
from pathlib import Path

from .tokenizer import page_lines
from ..logger.trace import trace

# ── Token tracker ─────────────────────────────────────────────────────────────

class Tokens:
    """Tracks LLM call count and token usage."""
    @trace
    def __init__(self):
        self.calls = 0
        self.prompt = 0
        self.completion = 0

    @trace
    def add(self, usage):
        self.calls += 1
        self.prompt += usage.prompt_tokens
        self.completion += usage.completion_tokens

    @property
    @trace
    def total(self):
        return self.prompt + self.completion

    @trace
    def to_dict(self):
        return {"calls": self.calls, "prompt": self.prompt,
                "completion": self.completion, "total": self.total}


# ── Client factory ────────────────────────────────────────────────────────────

_cached_client = None
_cached_model = None

@trace
def make_client(model_hint="llama3.2:3b"):
    """Create OpenAI-compatible client. Cached after first call."""
    global _cached_client, _cached_model
    if _cached_client is not None:
        return _cached_client, _cached_model

    # .env lives at backend/Final_pdf_planer/.env; this file is
    # backend/Final_pdf_planer/intelligent_v1/general_pipeline/llm_phases.py
    # so three .parent hops get us there.
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    env = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()

    api_key = (os.environ.get("OPENAI_API_KEY")
               or os.environ.get("GROQ_API_KEY")
               or env.get("GROQ_API_KEY")
               or env.get("OPENAI_API_KEY", ""))
    base_url = os.environ.get("OPENAI_BASE_URL") or env.get("OPENAI_BASE_URL")
    model = env.get("LLM_MODEL", "") or model_hint

    if not api_key:
        base_url = base_url or "http://localhost:11434/v1"
        api_key = "ollama"

    from openai import OpenAI
    kw = {"api_key": api_key}
    if base_url:
        kw["base_url"] = base_url
    _cached_client = OpenAI(**kw)
    _cached_model = model
    return _cached_client, _cached_model

# ── LLM call + JSON parser ───────────────────────────────────────────────────

_SYSTEM_MSG = (
    "You are a precise document data extraction system. You read document "
    "text carefully, match values to field labels, and return structured "
    "JSON. You never guess — if a value is not in the document, you say "
    "null. You never confuse vendors with customers, subtotals with totals, "
    "or dates with amounts. You always verify arithmetic constraints before "
    "returning your answer."
)


@trace
def llm_call(client, model, prompt, tracker, max_tok=400, system=None):
    """Single LLM call. Returns raw text response."""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    r = client.chat.completions.create(
        model=model, messages=msgs, temperature=0, max_tokens=max_tok)
    tracker.add(r.usage)
    return r.choices[0].message.content

@trace
def parse_json(text):
    """Robust JSON extractor: handles markdown fences, trailing commas."""
    if not text:
        return None
    # Strip markdown
    text = re.sub(r'^```(?:json)?\s*', '', text.strip())
    text = re.sub(r'\s*```\s*$', '', text.strip())
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try extracting JSON object substring
    m = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    # Try with trailing comma fix
    fixed = re.sub(r',\s*}', '}', text)
    fixed = re.sub(r',\s*]', ']', fixed)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Legacy phases (kept for debugging / offline use — NOT called by pipeline)
# ═══════════════════════════════════════════════════════════════════════════════

@trace
def phase_blueprint(td, client, model, tracker):
    """Ask LLM to describe the document's structure from page 1-2 text."""
    lines = []
    for p in td["pages"][:2]:
        lines.extend(page_lines(p))
    text = "\n".join(lines[:40])
    prompt = ("Describe the structure of this document in JSON. "
              "Include: document_type, has_header, has_table, has_footer, "
              "key_labels_seen (list of label strings like 'Invoice Number', 'Total').\n\n"
              f"Document:\n{text}")
    raw = llm_call(client, model, prompt, tracker, max_tok=300)
    return parse_json(raw) or {}


@trace
def _extraction_digest(result):
    """Compact digest of an extraction result for audit."""
    fs = result.get("fields", {})
    lines = []
    for k, v in list(fs.items())[:20]:
        lines.append(f'"{k}": "{str(v)[:30]}"')
    return "{\n  " + ",\n  ".join(lines) + "\n}"


@trace
def phase_audit(bp, result, td, client, model, tracker):
    """Compare extraction digest to blueprint. Find missing / wrong fields."""
    digest = _extraction_digest(result)
    bp_text = json.dumps(bp, indent=2)[:300]
    prompt = (f"Blueprint:\n{bp_text}\n\nExtraction:\n{digest}\n\n"
              "Is the extraction complete? Return JSON: "
              '{"is_complete": true/false, "issues": [{"type": "missing_field", '
              '"detail": "field_name"}, ...]}')
    raw = llm_call(client, model, prompt, tracker, max_tok=300)
    return parse_json(raw) or {"is_complete": True, "issues": []}


@trace
def phase_repair_fields(issues, td, result, client, model, tracker):
    """Extract fields the audit flagged as missing."""
    missing = [i for i in issues if i.get("type") == "missing_field"]
    if not missing:
        return {}
    names = [i["detail"] for i in missing]
    all_lines = []
    for p in td["pages"]:
        all_lines.extend(page_lines(p))
    raw_text = "\n".join(all_lines[:50])
    prompt = (f"Extract the following fields from the document. "
              f"Return ONLY a JSON object with field_name -> value.\n\n"
              f"Document:\n{raw_text}\n\nFields: {names}")
    content = llm_call(client, model, prompt, tracker, max_tok=300)
    return parse_json(content) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  phase_refine_canonical — THE production LLM refinement step
# ═══════════════════════════════════════════════════════════════════════════════


@trace
def _type_hint(field_type: str) -> str:
    """Return a format example for each canonical type. Generic — derived
    from the type name, not from any specific document."""
    hints = {
        "string": "plain text value",
        "date": "date like 01/15/2026 or 2026-01-15",
        "currency": "dollar amount like 1234.56 (digits and decimal only, no $ or commas)",
        "integer": "whole number like 42",
        "float": "decimal number like 3.14",
    }
    return hints.get(field_type, "text value")


@trace
def _cross_field_constraints(schema) -> list[str]:
    """Generate cross-field constraint sentences from the schema's field set.
    Purely generic — derived from field names, never from any specific doc."""
    fields = {f.field_key for f in schema.fields}
    field_types = {f.field_key: f.type for f in schema.fields}
    constraints = []

    # Arithmetic: total = subtotal + tax + shipping
    if "total" in fields and "subtotal" in fields:
        parts = ["subtotal"]
        if "tax" in fields:
            parts.append("tax")
        if "shipping" in fields:
            parts.append("shipping")
        constraints.append(
            f"CRITICAL MATH: total MUST equal {' + '.join(parts)}. "
            f"If your values don't add up, the WRONG document value "
            f"was assigned to one of these fields."
        )
        constraints.append(
            "total and subtotal MUST be DIFFERENT numbers. "
            "If your total equals your subtotal, you've assigned the "
            "same line in the document to both — re-read labels carefully."
        )

    # Uniqueness: no two currency fields should have the same value
    currency_fields = [fk for fk, ft in field_types.items() if ft == "currency"]
    if len(currency_fields) >= 2:
        constraints.append(
            "Every currency field must have a DISTINCT numeric value. "
            "If two currency fields share the same number, at least one is "
            "wrong — re-examine the document and pick the right line."
        )

    # Date disambiguation
    date_fields = [fk for fk, ft in field_types.items() if ft == "date"]
    if date_fields:
        constraints.append(
            "For date fields: if the document shows a date RANGE (e.g. "
            "'Date from: X  Date to: Y'), the invoice/bill date is the "
            "FIRST date (from), not the end date. A 'due date' or "
            "'bill due on' is payment_terms, not the invoice date."
        )

    # Payment terms
    if "payment_terms" in fields:
        constraints.append(
            "payment_terms: look for 'Due on', 'Net 30', 'payment due', "
            "or similar. It can be a date or a text term."
        )

    return constraints


@trace
def phase_refine_canonical(
    schema,
    current_mapped: dict,
    problems: list[dict],
    td: dict,
    client,
    model,
    tracker,
    pass_num: int = 1,
    prior_corrections: list[dict] | None = None,
) -> dict:
    """Single holistic LLM pass — verifies/corrects EVERY canonical field.

    Key design: the prompt is structured, typed, and constraint-annotated
    so the model can reason about value plausibility even on complex
    multi-page documents where many similar numbers appear.

    `prior_corrections` carries the cumulative correction log from
    earlier passes so the model learns from its own mistakes.
    """
    if not schema or not getattr(schema, "fields", None):
        return {}

    problem_keys = {p["field_key"] for p in (problems or [])}
    is_first_pass = (pass_num == 1)

    # ── Build the field checklist with typed examples ─────────────────
    field_lines: list[str] = []
    for f in schema.fields:
        fk = f.field_key
        t = f.type or "string"
        rules = list(f.validation_rules or [])
        type_ex = _type_hint(t)

        rule_desc = ""
        if rules:
            human_rules = [r.replace("_", " ") for r in rules
                           if not r.startswith("regex:") and r != "presence"]
            if human_rules:
                rule_desc = f"  (must be: {', '.join(human_rules)})"

        # If the caller's schema supplied a human-written description for
        # this field (e.g. via JSON Schema `description`), surface it so
        # the model knows what the field means semantically — this is the
        # single biggest lift on accuracy for custom schemas where the
        # field name alone (e.g. "carrier", "freight_terms") is ambiguous.
        desc_line = ""
        desc = (getattr(f, "description", None) or "").strip()
        if desc:
            # Bound to keep the prompt compact on 30-field schemas.
            desc_line = f"\n    meaning: {desc[:200]}"

        if is_first_pass:
            # Pass 1: clean-slate — NO current values shown, so the LLM
            # reads the document without bias from bad algo-mapper seeds.
            field_lines.append(
                f"- {fk} ({t}, expects {type_ex}){rule_desc}{desc_line}"
            )
        else:
            # Passes 2+: show the current value from the previous pass
            # so the LLM can iterate on its own output.
            cur = current_mapped.get(fk) or {}
            cur_val = str(cur.get("value") or "").strip()

            flag = ""
            if fk in problem_keys:
                if not cur_val:
                    flag = " ** MISSING — find this **"
                else:
                    flag = " ** SUSPICIOUS — re-check **"

            cur_display = f'"{cur_val[:60]}"' if cur_val else "(empty)"
            field_lines.append(
                f"- {fk} ({t}, expects {type_ex}){rule_desc}{desc_line}\n"
                f"    current: {cur_display}{flag}"
            )

    # ── Cross-field constraints ──────────────────────────────────────
    constraints = _cross_field_constraints(schema)
    constraint_block = ""
    if constraints:
        constraint_block = (
            "\nCROSS-FIELD RULES (check these BEFORE returning):\n"
            + "\n".join(f"  {c}" for c in constraints)
            + "\n"
        )

    # ── Cumulative correction log ────────────────────────────────────
    correction_block = ""
    if prior_corrections:
        lines = []
        for c in prior_corrections[-8:]:  # last 8 to keep prompt bounded
            lines.append(
                f"  pass {c['pass']}: {c['field']} changed from "
                f"{c['from']!r} to {c['to']!r}"
                f"{' (was flagged)' if c.get('was_flagged') else ' (silent fix)'}"
            )
        correction_block = (
            "\nPREVIOUS CORRECTIONS in this extraction session:\n"
            + "\n".join(lines)
            + "\nUse these to avoid repeating earlier mistakes.\n"
        )

    # ── Document text ───────────────────────────────────────────────
    # EVERY pass gets page 1 (where headers / summaries / totals live
    # on most business documents). Passes 2+ also get a supplementary
    # rotating window from later pages, so fields that live elsewhere
    # (e.g. payment terms on the last page) can still be found.
    # Page 1 is NEVER dropped — otherwise later-pass text from detail
    # pages can corrupt summary fields (e.g. block-level amounts
    # overriding the document-level total).
    all_lines: list[str] = []
    page_boundaries: list[int] = []
    for p in td.get("pages", []):
        page_boundaries.append(len(all_lines))
        all_lines.extend(page_lines(p))

    page1_end = page_boundaries[1] if len(page_boundaries) > 1 else len(all_lines)
    page1_text = "\n".join(all_lines[:page1_end])

    if pass_num == 1 or len(all_lines) <= page1_end + 10:
        # Pass 1 or short doc: just page 1 (+ peek into page 2)
        end = min(page1_end + 20, len(all_lines))
        doc_text = "\n".join(all_lines[:end])
    else:
        # Later passes: page 1 always included, plus a rotating window
        # from deeper pages (for finding fields that live further down).
        supplement_start = page1_end
        supplement_lines = all_lines[supplement_start:]
        window = 60
        if len(supplement_lines) > window:
            offset = ((pass_num - 2) * 25) % max(1, len(supplement_lines) - window + 1)
        else:
            offset = 0
        extra = "\n".join(supplement_lines[offset:offset + window])
        doc_text = (
            page1_text
            + "\n\n--- [additional pages, lines "
            + f"{supplement_start + offset}-{supplement_start + offset + window}] ---\n"
            + extra
        )

    # ── Assemble the prompt ──────────────────────────────────────────
    if is_first_pass:
        intro = (
            "You are a document extraction expert. Read the document text "
            "below and extract the value for EVERY field listed in the "
            "schema. This is a FRESH extraction — ignore any pre-existing "
            "values and find each field by reading the document.\n\n"
            "IMPORTANT RULES:\n"
            "- NEVER invent or guess values. Every value you return MUST "
            "come directly from the document text below. If the document "
            "text is empty or a field is not present, return null.\n"
            "- A field is 'present' only if the document has an EXPLICIT "
            "labelled value for it, or an obviously corresponding entry "
            "(e.g. a 'Via' row for a carrier). Do NOT pull an unrelated "
            "token from the page just because you need SOMETHING to put "
            "there — returning null is always better than returning the "
            "wrong text.\n"
            "- When the meaning hint on a field talks about 'customer', "
            "the customer is the company PLACING the PO (usually in the "
            "letterhead at the top, or the 'Bill To' block), NOT the "
            "'Ship To' destination, which may be a different company.\n"
            "- Read labels carefully. Map synonyms generously: "
            "'NET AMOUNT' / 'NET INVOICE AMOUNT' / 'SUBTOTAL' are the "
            "subtotal; 'PLEASE PAY THIS AMOUNT' / 'AMOUNT DUE' / 'TOTAL' "
            "are the total; 'SHIPPING CHARGES' / 'FREIGHT' / 'DELIVERY' "
            "are shipping; 'TAX' / 'VAT' / 'SALES TAX' are tax.\n"
            "- An invoice_number is an IDENTIFIER (letters and/or digits, "
            "usually 6-15 characters), never a dollar amount and never a "
            "tax ID (a label like 'F.E.I.', 'EIN', 'TAX ID' marks a tax "
            "ID, not an invoice number).\n"
            "- If the document shows BOTH an aggregator-level identifier "
            "(labels like 'SUMMARY BILL INVOICE', 'MASTER INVOICE', "
            "'STATEMENT NUMBER') and a line-item-level 'Invoice #' "
            "belonging to a single PO or shipment, invoice_number is the "
            "line-item value — the individual invoice — not the roll-up.\n"
            "- Return dates as plain calendar dates (MM/DD/YYYY or "
            "YYYY-MM-DD). Never return ISO datetimes with a time part "
            "like '2026-01-15T00:00:00Z'.\n"
            "- When a totals row prints four money columns under headers "
            "like 'NET AMOUNT / SHIPPING / TAX / INVOICE TOTAL', map each "
            "number to the column DIRECTLY ABOVE it. Do not guess from "
            "proximity to a label appearing elsewhere.\n"
            "- The vendor is the company SENDING the invoice — usually "
            "in the logo / letterhead at the top. The customer is the "
            "recipient, usually in a 'BILL TO' or 'SOLD TO' block.\n"
            "- 'FULL SUMMARY BILL DUE ON <date>' / 'Payable on' / "
            "'Net 30' give payment_terms.\n"
            "- For 'Date from' and 'Date to' ranges, invoice_date is "
            "the 'Date from' value; the 'Date to' is the billing-period "
            "end, not the invoice date.\n"
            "- Return values exactly as they appear in the document. "
            "For currency, return just the number (no $ or commas).\n"
            "- If a field genuinely does not appear, set it to null.\n"
        )
    else:
        intro = (
            "You are refining a document extraction. Your previous pass "
            "produced the 'current' values shown below. Some may be wrong "
            "or missing. Re-read the document text and correct any errors.\n\n"
            "IMPORTANT: Do NOT blindly echo current values. Re-verify "
            "each one against the document text. If a current value "
            "doesn't match what the document says, CHANGE it.\n"
        )

    # If document text is empty/trivial, skip the LLM call entirely —
    # the model would fabricate values from nothing.
    if len(doc_text.strip()) < 20:
        return {}

    prompt = (
        intro
        + f"SCHEMA: {schema.schema_id} ({schema.doc_info_type})\n\n"
        "FIELDS TO EXTRACT:\n"
        + "\n".join(field_lines)
        + "\n"
        + constraint_block
        + correction_block
        + "\n"
        f"DOCUMENT TEXT:\n{doc_text}\n\n"
        "Return ONLY a JSON object: {\"field_key\": \"value\", ...}. "
        "Include every field. Use null for genuinely absent fields."
    )

    raw = llm_call(client, model, prompt, tracker, max_tok=500,
                   system=_SYSTEM_MSG)
    parsed = parse_json(raw)
    if not isinstance(parsed, dict):
        return {}

    canonical_keys = {f.field_key for f in schema.fields}
    field_types = {f.field_key: f.type for f in schema.fields}
    out: dict = {}
    for k, v in parsed.items():
        if k not in canonical_keys:
            continue
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        # Generic post-processing: if the LLM returned an ISO 8601 datetime
        # for a date-typed field (e.g. '2026-01-15T00:00:00Z'), keep only
        # the calendar portion so downstream validators accept it.
        if field_types.get(k) == "date" and isinstance(v, str):
            m = re.match(r"^(\d{4}-\d{2}-\d{2})[T ]\d", v)
            if m:
                v = m.group(1)
        out[k] = v
    return out


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tokens_path = sys.argv[1]
    extraction_path = sys.argv[2] if len(sys.argv) > 2 else None

    td = json.loads(Path(tokens_path).read_text(encoding="utf-8"))
    tk = Tokens()
    client, model = make_client()

    bp = phase_blueprint(td, client, model, tk)
    print(f"Blueprint: {json.dumps(bp, indent=2)}")

    if extraction_path:
        result = json.loads(Path(extraction_path).read_text(encoding="utf-8"))
        audit = phase_audit(bp, result, td, client, model, tk)
        print(f"Audit: complete={audit.get('is_complete')} issues={len(audit.get('issues', []))}")

        if not audit.get("is_complete") and audit.get("issues"):
            patches = phase_repair_fields(audit["issues"], td, result, client, model, tk)
            print(f"Repair: {patches}")

    print(f"Tokens: {tk.to_dict()}")
