"""
profile_builder.py — Map extracted fields to a canonical schema.

Pure algorithmic matching (no LLM). Uses key similarity + value-type scoring.
The human corrects any mistakes in Screen 1. On approval, bounding boxes and
anchors for the correct values are inferred and saved in the layout profile.

Two entry points:
  map_to_schema()       — Maps extracted fields → canonical fields (best guesses)
  build_profile()       — Creates a LayoutProfile from approved/corrected mappings
"""

import re
from datetime import datetime
from typing import Optional

from ..general_pipeline.models import (
    LayoutProfile, AnchorMapping, FallbackChain, Transform,
)
from ..schema.schema import CanonicalSchema


def _guess_transform(raw_value: str, canonical_type: str) -> tuple[Optional[str], dict]:
    """Guess the transform needed to convert a raw value to canonical type."""
    if canonical_type == "date":
        if re.match(r'^\d{1,2}/\d{1,2}/\d{4}$', str(raw_value)):
            return "date_parse", {"input_format": "%m/%d/%Y", "output_format": "%Y-%m-%d"}
    if canonical_type == "currency":
        if '$' in str(raw_value) or ',' in str(raw_value):
            return "regex_capture", {"pattern": r"[\d,]+\\.?\\d*", "group": 0}
    return None, {}


def _key_score(source_key: str, canonical_key: str) -> float:
    """Score key similarity. 0.0 - 1.0."""
    sk = source_key.lower().replace("_", "")
    ck = canonical_key.lower().replace("_", "")
    if sk == ck:
        return 1.0
    if sk in ck or ck in sk:
        return 0.8
    sk_parts = set(source_key.lower().replace("_", " ").split())
    ck_parts = set(canonical_key.lower().replace("_", " ").split())
    overlap = sk_parts & ck_parts
    if overlap:
        return 0.6 * len(overlap) / max(len(ck_parts), 1)
    return 0.0


def _value_type_score(raw_value: str, canonical_type: str) -> float:
    """Bonus score if the value looks like the expected type."""
    v = str(raw_value).strip()
    if canonical_type == "currency" and re.match(r'^[\$\s]*[\d,]+\.?\d*$', v):
        return 0.3
    if canonical_type == "date" and re.match(r'^\d{1,4}[/\-\.]\d{1,2}[/\-\.]\d{1,4}$', v):
        return 0.3
    if canonical_type == "integer" and v.isdigit():
        return 0.3
    return 0.0


def map_to_schema(
    schema: CanonicalSchema,
    extracted_fields: dict,
    fields_schema: dict,
) -> dict:
    """Map extracted fields to canonical schema fields using algorithmic matching.

    Returns: { canonical_key: { value, raw_source, confidence, bounding_box, transform_type, transform_config } }
    Unmatched canonical fields have value=None.
    """
    used = set()
    result = {}

    for cf in schema.fields:
        # Score all available extracted fields
        candidates = []
        for src_key in extracted_fields:
            if src_key in used:
                continue
            ks = _key_score(src_key, cf.field_key)
            raw = str(extracted_fields[src_key])
            vs = _value_type_score(raw, cf.type)
            total = min(1.0, ks + vs)
            if total > 0.1:
                candidates.append((src_key, total, raw))

        candidates.sort(key=lambda x: -x[1])

        if candidates and candidates[0][1] >= 0.3:
            src_key, score, raw = candidates[0]
            used.add(src_key)
            info = fields_schema.get(src_key, {})
            tfm_type, tfm_config = _guess_transform(raw, cf.type)

            # Apply transform to get clean value
            clean = raw
            if tfm_type == "regex_capture":
                m = re.search(tfm_config.get("pattern", ""), raw)
                if m:
                    clean = m.group(tfm_config.get("group", 0))
            elif tfm_type == "date_parse":
                try:
                    from datetime import datetime as _dt
                    parsed = _dt.strptime(raw, tfm_config.get("input_format", ""))
                    clean = parsed.strftime(tfm_config.get("output_format", "%Y-%m-%d"))
                except Exception:
                    pass

            result[cf.field_key] = {
                "value": clean.strip(),
                "raw_value": raw,
                "raw_source": src_key,
                "confidence": info.get("confidence", 0.5),
                "bounding_box": info.get("bounding_box"),
                "transform_type": tfm_type,
                "transform_config": tfm_config or {},
                "required": cf.required_for_delivery,
                "canonical_type": cf.type,
            }
        else:
            result[cf.field_key] = {
                "value": None,
                "raw_value": None,
                "raw_source": None,
                "confidence": 0.0,
                "bounding_box": None,
                "transform_type": None,
                "transform_config": {},
                "required": cf.required_for_delivery,
                "canonical_type": cf.type,
            }

    return result


def _find_value_bbox(value: str, tokens_data: dict) -> Optional[list]:
    """Find the bounding box of a value in the source document's token stream."""
    if not value or not tokens_data:
        return None
    target = value.strip()
    for pg in tokens_data.get("pages", []):
        words = pg.get("words", [])
        boxes = pg.get("boxes", [])
        # Exact single-token match
        for w, b in zip(words, boxes):
            if w == target or w.replace(",", "").replace("$", "").strip() == target:
                return b
        # Substring: find token containing the value
        for w, b in zip(words, boxes):
            clean_w = w.replace(",", "").replace("$", "").strip()
            if target in clean_w or clean_w in target:
                return b
    return None


def build_profile_from_review(
    session: dict,
    tokens_data: dict = None,
) -> LayoutProfile:
    """Build a LayoutProfile from an approved review session.

    For each accepted/edited field, infers the bounding box from the
    source document's tokens and creates an AnchorMapping.

    Args:
        session:     The approved review session dict.
        tokens_data: The source document's token dict (pages/words/boxes).
    """
    doc = session.get("document", {})
    party = session.get("party", {})
    party_id = party.get("party_id") or doc.get("filename", "unknown").split(".")[0]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = party_id.replace(" ", "_").lower()
    dit = doc.get("doc_info_type", "")
    ft = doc.get("file_type", "pdf")
    profile_id = f"{slug}_{dit.lower()}_{ts}"

    anchor_mappings = []
    min_confidences = {}
    transforms = []

    for field in session.get("fields", []):
        if field.get("status") not in ("accepted", "edited"):
            continue

        ck = field["field_key"]
        final_value = (field.get("edited_value") if field.get("status") == "edited"
                       else field.get("raw_value", ""))
        raw_source = field.get("raw_source", ck)
        conf = field.get("confidence", 0.5)

        # Infer bounding box from the source document for the FINAL value
        bbox = field.get("bounding_box")
        if tokens_data and final_value:
            inferred = _find_value_bbox(final_value, tokens_data)
            if inferred:
                bbox = inferred
            elif not bbox:
                # Try the raw value
                inferred = _find_value_bbox(field.get("raw_value", ""), tokens_data)
                if inferred:
                    bbox = inferred

        tfm_type = field.get("transform_type")
        tfm_config = field.get("transform_config", {})

        anchor_mappings.append(AnchorMapping(
            source_key=raw_source,
            canonical_key=ck,
            confidence=conf,
            bounding_box=bbox,
            transform_type=tfm_type,
            transform_config=tfm_config,
        ))
        min_confidences[ck] = round(conf * 0.8, 2)

        if tfm_type:
            transforms.append(Transform(
                type=tfm_type, source_key=raw_source, config=tfm_config,
            ))

    schema_id = session.get("schema_id") or ""
    return LayoutProfile(
        party_id=party_id,
        profile_id=profile_id,
        doc_info_type=dit,
        file_type=ft,
        schema_id=schema_id,
        anchor_mappings=anchor_mappings,
        min_confidences=min_confidences,
        transforms=transforms,
    )
