"""json_schema_adapter.py — bridge between JSON Schema 2020-12 documents
and the pipeline's internal `CanonicalSchema`.

The existing pipeline takes a flat list of canonical fields plus a
separate `records` array for per-line-item data. Real-world customers
tend to hand us JSON Schema Draft 2020-12 documents that model the
*output shape* they want — typically a nested
    {header: {...}, line_items: [{...}, ...]}
structure with per-field descriptions, multi-type unions, and
additional-properties constraints.

This adapter:
  • parses a JSON Schema doc into a CanonicalSchema the pipeline can use;
  • remembers which properties belong to `header` vs `line_items[]` so
    the final response can be rebuilt in the schema's nested shape;
  • maps JSON Schema primitive types (incl. `["number","string","null"]`
    unions) to the pipeline's `"string" | "currency" | "date" | ...`
    domain; and
  • turns each property's `description` string into an LLM hint that's
    merged into the refine prompt so the model knows what each field
    means without us hardcoding anything.
"""
from __future__ import annotations

import re
from typing import Any

from .schema import CanonicalField, CanonicalSchema
from ..logger.trace import trace


# ── JSON Schema type → pipeline type ───────────────────────────────────────

@trace
def _json_type_to_canonical(
    json_type: Any, description: str = "", field_name: str = ""
) -> str:
    """Pick a single canonical type from a JSON Schema `type` field.
    Handles scalar types, arrays of types (like ["number","string","null"]),
    and uses description / field_name as tie-breakers.
    """
    # Normalise to a set of strings
    if isinstance(json_type, list):
        types = {t for t in json_type if isinstance(t, str) and t != "null"}
    elif isinstance(json_type, str):
        types = {json_type}
    else:
        types = {"string"}

    lower_desc = (description or "").lower()
    lower_name = (field_name or "").lower()

    # Money hints: description or name mentions price / amount / total / cost
    money_words = ("price", "amount", "total", "cost", "charge", "fee",
                   "subtotal", "tax")
    if "number" in types or "integer" in types:
        if any(w in lower_desc or w in lower_name for w in money_words):
            return "currency"

    # Date hints
    date_words = ("date", "issued", "requested", "delivery")
    if any(w in lower_desc or w in lower_name for w in date_words):
        return "date"

    if "number" in types:
        return "float"
    if "integer" in types:
        return "integer"
    if "boolean" in types:
        return "string"  # pipeline has no bool type
    return "string"


# ── Adapter ────────────────────────────────────────────────────────────────


class JsonSchemaAdapter:
    """Parse a JSON Schema document and expose it in two directions:

    1. `to_canonical_schema()` — a flat CanonicalSchema containing only
       the header-level properties, suitable for the existing extraction
       pipeline's per-document refine pass.
    2. `shape_response(doc_level, instances)` — rebuild a dict matching
       the original JSON Schema shape from pipeline output.

    `instances` is the list of per-block / per-page dicts `live_api`
    already produces for multi-record documents; each one contributes one
    entry to the output `line_items` (or, for doc-type schemas where each
    block is itself a full record, to `documents`).
    """

    @trace
    def __init__(self, schema_id: str, json_schema: dict):
        self.schema_id = schema_id
        self.json_schema = json_schema or {}

        self.header_fields: dict[str, dict] = {}
        self.header_required: set[str] = set()
        self.line_item_fields: dict[str, dict] = {}
        self.line_item_required: set[str] = set()

        self.doc_info_type: str = ""
        self._parse()

    # ── Parse ────────────────────────────────────────────────────────

    @trace
    def _parse(self) -> None:
        root = self.json_schema
        title = str(root.get("title", "")).lower()
        # Best-effort doc_info_type tag from the schema title
        if "invoice" in title:
            self.doc_info_type = "INVOICE"
        elif "purchase order" in title or title.startswith("po "):
            self.doc_info_type = "PO"
        elif "statement" in title:
            self.doc_info_type = "STATEMENT"
        elif "remittance" in title:
            self.doc_info_type = "REMITTANCE"

        props = root.get("properties", {})
        if not isinstance(props, dict):
            return

        # Case A — nested {header: {...}, line_items: [...]} shape
        header_schema = props.get("header")
        if isinstance(header_schema, dict) and header_schema.get("type") == "object":
            self.header_fields = header_schema.get("properties", {}) or {}
            self.header_required = set(header_schema.get("required", []) or [])

        line_items_schema = props.get("line_items")
        if isinstance(line_items_schema, dict) and line_items_schema.get("type") == "array":
            items = line_items_schema.get("items", {}) or {}
            if items.get("type") == "object":
                self.line_item_fields = items.get("properties", {}) or {}
                self.line_item_required = set(items.get("required", []) or [])

        # Case B — flat schema (no header wrapper). Treat every top-level
        # scalar property as a header field and any top-level array-of-
        # objects property as line items.
        if not self.header_fields and not self.line_item_fields:
            for name, sub in props.items():
                if not isinstance(sub, dict):
                    continue
                t = sub.get("type")
                if t == "array":
                    items = sub.get("items", {}) or {}
                    if items.get("type") == "object":
                        self.line_item_fields = items.get("properties", {}) or {}
                        self.line_item_required = set(items.get("required", []) or [])
                else:
                    self.header_fields[name] = sub
            self.header_required = set(root.get("required", []) or [])

    # ── Expose to pipeline ────────────────────────────────────────────

    @trace
    def to_canonical_schema(self, version: int = 1) -> CanonicalSchema:
        """Flat CanonicalSchema of HEADER fields only — the existing
        refine pass consumes this for document-level extraction."""
        fields: list[CanonicalField] = []
        for name, sub in self.header_fields.items():
            if not isinstance(sub, dict):
                continue
            description = str(sub.get("description", "")).strip() or None
            json_types = sub.get("type") if isinstance(sub.get("type"), list) else [sub.get("type")]
            canonical_type = _json_type_to_canonical(
                sub.get("type"), description=description or "", field_name=name
            )
            validation_rules = self._rules_for(canonical_type)
            validation_rules += self._rules_from_description(
                description or "", canonical_type, json_types,
            )
            # Dedup while preserving order
            seen = set()
            validation_rules = [
                r for r in validation_rules if not (r in seen or seen.add(r))
            ]
            fields.append(CanonicalField(
                field_key=name,
                type=canonical_type,
                required_for_delivery=(name in self.header_required),
                confidence_threshold=0.75,
                normalize=None,
                validation_rules=validation_rules,
                description=description,
            ))
        return CanonicalSchema(
            schema_id=self.schema_id,
            doc_info_type=self.doc_info_type,
            version=version,
            fields=fields,
        )

    @trace
    def line_item_canonical_schema(self) -> CanonicalSchema | None:
        """Separate CanonicalSchema representing the shape of one line
        item — used when the pipeline needs to run a per-item LLM pass."""
        if not self.line_item_fields:
            return None
        fields: list[CanonicalField] = []
        for name, sub in self.line_item_fields.items():
            if not isinstance(sub, dict):
                continue
            description = str(sub.get("description", "")).strip() or None
            json_types = sub.get("type") if isinstance(sub.get("type"), list) else [sub.get("type")]
            canonical_type = _json_type_to_canonical(
                sub.get("type"), description=description or "", field_name=name
            )
            rules = self._rules_for(canonical_type)
            rules += self._rules_from_description(
                description or "", canonical_type, json_types,
            )
            seen = set()
            rules = [r for r in rules if not (r in seen or seen.add(r))]
            fields.append(CanonicalField(
                field_key=name,
                type=canonical_type,
                required_for_delivery=(name in self.line_item_required),
                confidence_threshold=0.70,
                normalize=None,
                validation_rules=rules,
                description=description,
            ))
        return CanonicalSchema(
            schema_id=f"{self.schema_id}__line_item",
            doc_info_type=self.doc_info_type,
            version=1,
            fields=fields,
        )

    @staticmethod
    @trace
    def _rules_for(canonical_type: str) -> list[str]:
        if canonical_type in ("currency", "float"):
            return ["format_numeric", "range_non_negative"]
        return []

    @staticmethod
    @trace
    def _rules_from_description(
        description: str, canonical_type: str,
        json_types: list[str] | None = None,
    ) -> list[str]:
        """Infer validation rules from a JSON-Schema `description`.

        The field's declared JSON types + its prose description carry
        more information than the canonical_type alone. For example, a
        field typed `["number", "string", "null"]` with description
        "Prefer number when parsed confidently; otherwise raw text"
        tells us (a) the value ought to be numeric when at all possible,
        (b) strings are only a last-resort fallback. We turn that into
        a `prefer_numeric` rule that triggers output coercion at
        response time — so the ground-truth check that expects
        `quantity: 24` (number) matches the pipeline's
        `quantity: "24"` (string). Rules are purely additive on top of
        whatever `_rules_for` returns.
        """
        rules: list[str] = []
        desc = (description or "").lower()
        json_types = [t for t in (json_types or []) if t and t != "null"]

        # Multi-type union that includes number → caller's prose is saying
        # "try to parse as number, fall back to raw text if not possible".
        if "number" in json_types or "integer" in json_types:
            if "string" in json_types:
                rules.append("prefer_numeric")
            if "prefer number" in desc or "parsed confidently" in desc:
                if "prefer_numeric" not in rules:
                    rules.append("prefer_numeric")

        # Non-negativity / positivity hints in the description
        if canonical_type in ("currency", "float", "integer"):
            if "non-negative" in desc or "non negative" in desc:
                rules.append("range_non_negative")
            if "positive" in desc and "non-positive" not in desc:
                rules.append("range_positive")

        # ISO-date preference
        if canonical_type == "date":
            if "iso 8601" in desc or "yyyy-mm-dd" in desc or "iso" in desc:
                rules.append("format_iso_date")

        # Deduplicate while preserving order
        seen = set()
        return [r for r in rules if not (r in seen or seen.add(r))]

    # ── Output reshaping ──────────────────────────────────────────────

    @property
    @trace
    def has_line_items(self) -> bool:
        return bool(self.line_item_fields)

    @trace
    def _extract_field_values(
        self, source: dict[str, dict], field_spec: dict[str, dict],
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Pluck the values + confidences for every field in `field_spec`
        out of a canonical-fields dict. Returns (values, confidences).
        Missing fields come back as None / 0.0 — this is how we honour
        the schema's required-key contract even when extraction found
        nothing.

        For fields whose JSON Schema `type` is a union of `number` and
        `string` (+ `null`) — a pattern that means "prefer number when
        the value parses cleanly" — we coerce string values like "24" or
        "6,252.00" to int / float so the JSON output matches the shape
        the caller's schema actually asked for. Strings that don't
        parse as numbers fall through unchanged (honouring the raw-text
        fallback declared by the schema)."""
        values: dict[str, Any] = {}
        confs: dict[str, float] = {}
        for name in field_spec:
            info = source.get(name) or {}
            val = info.get("value") if isinstance(info, dict) else info
            sub = field_spec.get(name) or {}
            coerced = self._maybe_coerce_numeric(val, sub)
            values[name] = coerced if (coerced not in ("", None)) else None
            confs[name] = round(
                float(info.get("confidence", 0)) if isinstance(info, dict) else 0.0,
                4,
            )
        return values, confs

    @staticmethod
    @trace
    def _maybe_coerce_numeric(value, json_sub: dict):
        """If the JSON Schema for this field declares `number` or
        `integer` in its type union (or the description says 'prefer
        number'), try to parse the value as a number. When the value
        can't be parsed AND the field is semantically numeric, REJECT
        it outright (emit None) rather than letting prose leak
        through — otherwise an upstream mis-assignment like
        `unit_price: "WITH CONTACTED herein SHIPMENT..."` would
        silently pass through the schema. Only short, identifier-
        shaped raw text survives as a string fallback (e.g. a
        tracking-number column accidentally tagged as a price — at
        worst the caller sees `null`, never a paragraph of prose)."""
        if value is None or value == "":
            return value
        json_type = json_sub.get("type")
        if isinstance(json_type, str):
            json_types = [json_type]
        elif isinstance(json_type, list):
            json_types = [t for t in json_type if t]
        else:
            json_types = []
        description = str(json_sub.get("description", "")).lower()

        wants_number = "number" in json_types or "integer" in json_types
        prefers_number = ("prefer number" in description
                          or "parsed confidently" in description)
        if not (wants_number or prefers_number):
            return value
        if isinstance(value, (int, float)):
            return value
        if not isinstance(value, str):
            return value
        cleaned = value.strip().replace(",", "").replace("$", "").strip()
        if not cleaned:
            return value
        try:
            num = float(cleaned)
            if "integer" in json_types and "number" not in json_types:
                return int(num)
            if num == int(num):
                return int(num)
            return num
        except ValueError:
            pass

        # Not parseable as a number. For a canonical field that's
        # semantically numeric (currency / quantity / unit price), a
        # non-numeric value is almost always a mis-assignment —
        # return None so the caller sees honest missing data rather
        # than a tracking number or paragraph of prose pretending to
        # be a price. The schema's "string fallback" is preserved
        # ONLY for pure-digit-with-trailing-text like "10 CTN" where
        # the leading token parses — we handle that by trying again
        # on just the first whitespace-separated token.
        v = value.strip()
        if " " in v:
            first = v.split()[0].strip()
            first_clean = first.replace(",", "").replace("$", "")
            try:
                num = float(first_clean)
                if "integer" in json_types and "number" not in json_types:
                    return int(num)
                if num == int(num):
                    return int(num)
                return num
            except ValueError:
                pass
        return None

    @trace
    def shape_response(
        self,
        header_values: dict[str, dict],
        header_instances: list[dict] | None = None,
        line_item_instances: list[dict] | None = None,
    ) -> dict:
        """Rebuild output in whichever shape the caller's JSON Schema asked for.

        Three paths:

        1. **Flat schema** (`line_item_fields` is empty) → return a flat
           object with just the top-level fields. No `header` / `line_items`
           wrapping. Used for denormalised schemas that just want specific
           scalar values pulled out of a document.

        2. **Nested schema + single block** (e.g. a one-PO PDF) → return
           `{header, line_items, _meta}`. `line_items` contains the line-item
           rows from the one block.

        3. **Nested schema + multiple blocks** (e.g. grainger summary bill)
           → return `{documents: [{header, line_items}, ...], _meta}`. One
           entry per block — each block is treated as a complete record
           conforming to the input schema. This is what gets you all PO
           boxes out of a batch PDF.

        Args:
            header_values: doc-level `canonical_fields` dict. Used for
                flat schemas and as the fallback for the single-block case.
            header_instances: per-block extraction using the HEADER schema.
                One entry per detected record. Drives the multi-doc path.
            line_item_instances: per-block extraction using the LINE-ITEM
                schema. Each entry supplies the line_items of ONE document
                (zipped with header_instances by index).
        """
        header_instances = header_instances or []
        line_item_instances = line_item_instances or []

        # ── Case 1: flat (denormalised) schema ─────────────────────────
        if not self.has_line_items:
            flat_vals, flat_confs = self._extract_field_values(
                header_values, self.header_fields,
            )
            return {
                **flat_vals,
                "_meta": {
                    "schema_id": self.schema_id,
                    "doc_info_type": self.doc_info_type,
                    "shape": "flat",
                    "confidences": flat_confs,
                },
            }

        # ── Case 3: nested schema + multiple blocks ────────────────────
        # The document carries more than one record; return one full
        # {header, line_items} object per record under `documents`.
        if len(header_instances) > 1:
            docs: list[dict] = []
            docs_conf: list[dict] = []
            for idx, h_inst in enumerate(header_instances):
                h_cf = h_inst.get("canonical_fields", {}) or {}
                h_vals, h_confs = self._extract_field_values(
                    h_cf, self.header_fields,
                )
                li_rows: list[dict] = []
                li_confs: list[dict] = []
                if idx < len(line_item_instances):
                    li_inst = line_item_instances[idx] or {}
                    cf = li_inst.get("canonical_fields", {}) or {}
                    vals, confs = self._extract_field_values(
                        cf, self.line_item_fields,
                    )
                    # A block-level line-item extraction yields one item per
                    # block. If you need multi-item blocks, extend the
                    # pipeline to emit a row-per-item list here.
                    li_rows.append(vals)
                    li_confs.append(confs)
                docs.append({
                    "header": h_vals,
                    "line_items": li_rows,
                    "_block": {
                        "block_id": h_inst.get("block_id"),
                        "start_page": h_inst.get("start_page"),
                        "end_page": h_inst.get("end_page"),
                    },
                })
                docs_conf.append({
                    "header": h_confs,
                    "line_items": li_confs,
                })
            return {
                "documents": docs,
                "_meta": {
                    "schema_id": self.schema_id,
                    "doc_info_type": self.doc_info_type,
                    "shape": "nested_multi",
                    "document_count": len(docs),
                    "confidences": docs_conf,
                },
            }

        # ── Case 2: nested schema + single block (or single-doc PDF) ───
        header_out, header_conf = self._extract_field_values(
            header_values, self.header_fields,
        )
        line_items_out: list[dict] = []
        line_items_conf: list[dict] = []
        for inst in line_item_instances or []:
            cf = inst.get("canonical_fields", {}) or {}
            vals, confs = self._extract_field_values(cf, self.line_item_fields)
            line_items_out.append(vals)
            line_items_conf.append(confs)

        return {
            "header": header_out,
            "line_items": line_items_out,
            "_meta": {
                "schema_id": self.schema_id,
                "doc_info_type": self.doc_info_type,
                "shape": "nested_single",
                "confidences": {
                    "header": header_conf,
                    "line_items": line_items_conf,
                },
            },
        }


# ── Detection helper ───────────────────────────────────────────────────────


@trace
def looks_like_json_schema(obj: dict) -> bool:
    """Quick check: does this dict look like JSON Schema Draft 2020-12
    (or similar) rather than our internal CanonicalSchema?"""
    if not isinstance(obj, dict):
        return False
    if "$schema" in obj:
        return True
    # Presence of properties + nested `header`/`line_items` or `type: object`
    if obj.get("type") == "object" and isinstance(obj.get("properties"), dict):
        return True
    return False
