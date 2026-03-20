#!/usr/bin/env python3
"""
smart_orchestrator.py

Dynamic extraction + validation + LLM plan-tuning loop.

What this script does:
- Loads plan.json + tokens.json
- Runs your existing extractor using the plan
- Computes coverage per field
- If coverage is not good enough, asks an LLM to propose a small plan patch
  only for failing fields
- Applies the patch, reruns extractor
- Repeats up to N rounds
- Returns:
  - final extraction output
  - coverage report
  - missing fields after max rounds

Supported LLM providers:
- openai
- ollama

Groq usage:
- Use llm-provider=openai
- Set OPENAI_BASE_URL=https://api.groq.com/openai/v1
- Set OPENAI_API_KEY=<your_groq_key>
  OR GROQ_API_KEY=<your_groq_key>

Example .env for Groq:
OPENAI_API_KEY=gsk_xxx
OPENAI_BASE_URL=https://api.groq.com/openai/v1
LLM_PROVIDER=openai
LLM_MODEL=llama-3.3-70b-versatile
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests  # type: ignore
except Exception:
    print(
        "ERROR: 'requests' is required. Install with: pip install requests",
        file=sys.stderr,
    )
    raise

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    pass


# ----------------------------
# Debug helpers
# ----------------------------

DEBUG = os.getenv("DEBUG_ORCHESTRATOR", "1").lower() not in ("0", "false", "no")


def debug(msg: str) -> None:
    if DEBUG:
        print(f"[DEBUG] {msg}")


def short_list(items: List[str], n: int = 12) -> str:
    if not items:
        return "[]"
    if len(items) <= n:
        return str(items)
    return str(items[:n] + [f"... (+{len(items) - n} more)"])


def summarize_extracted_fields(extracted_obj: Any) -> Dict[str, Any]:
    """
    Best-effort summary so you can see what extractor returned.
    Supports:
    - top-level fields
    - nested output["fields"]
    """
    summary: Dict[str, Any] = {}

    if isinstance(extracted_obj, dict):
        nested_fields = extracted_obj.get("fields")
        if isinstance(nested_fields, dict):
            summary["nested_field_count"] = len(nested_fields)
            summary["nested_field_names"] = sorted(list(nested_fields.keys()))[:20]

        top_level_names = []
        for k in extracted_obj.keys():
            if k not in ("profile_id", "fields", "records"):
                top_level_names.append(k)
        summary["top_level_field_count"] = len(top_level_names)
        summary["top_level_field_names"] = sorted(top_level_names)[:20]

        records = extracted_obj.get("records")
        if isinstance(records, list):
            summary["record_count"] = len(records)

    return summary


# ----------------------------
# Helpers: IO
# ----------------------------


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ----------------------------
# Token normalization
# ----------------------------


@dataclasses.dataclass
class Token:
    id: int
    text: str
    page: int
    bbox: Tuple[float, float, float, float]


def normalize_tokens(tokens_obj: Any) -> List[Token]:
    out: List[Token] = []

    if isinstance(tokens_obj, list) and tokens_obj and isinstance(tokens_obj[0], dict):
        for i, t in enumerate(tokens_obj):
            tid = int(t.get("id", i))
            text = str(t.get("text", "")).strip()
            page = int(t.get("page", 1))
            bbox = t.get("bbox") or t.get("box") or [0, 0, 0, 0]
            if isinstance(bbox, list) and len(bbox) == 4:
                out.append(
                    Token(
                        tid,
                        text,
                        page,
                        (
                            float(bbox[0]),
                            float(bbox[1]),
                            float(bbox[2]),
                            float(bbox[3]),
                        ),
                    )
                )
        return out

    pages = None
    if isinstance(tokens_obj, dict):
        pages = tokens_obj.get("pages")
    if isinstance(pages, list):
        tid = 0
        for p_idx, page_obj in enumerate(pages, start=1):
            words = page_obj.get("words") if isinstance(page_obj, dict) else None
            boxes = page_obj.get("boxes") if isinstance(page_obj, dict) else None
            if not isinstance(words, list) or not isinstance(boxes, list):
                continue
            n = min(len(words), len(boxes))
            for j in range(n):
                w = str(words[j]).strip()
                b = boxes[j]
                if not (isinstance(b, list) and len(b) == 4):
                    continue
                out.append(
                    Token(
                        tid,
                        w,
                        p_idx,
                        (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    )
                )
                tid += 1
        return out

    raise ValueError(
        "Unsupported tokens.json format. Expected list[dict] tokens or {pages:[{words,boxes}]}"
    )


# ----------------------------
# Extracted output normalization
# ----------------------------


@dataclasses.dataclass
class ExtractedField:
    values: List[str]
    confidence: Optional[float] = None
    raw: Any = None


def normalize_extracted(extracted_obj: Any) -> Dict[str, ExtractedField]:
    if not isinstance(extracted_obj, dict):
        raise ValueError("extracted_output.json must be a JSON object")

    # Compatibility with extractor that returns {"fields": {...}}
    records_list: Any = extracted_obj.get("records", [])
    if "fields" in extracted_obj and isinstance(extracted_obj["fields"], dict):
        merged = dict(extracted_obj["fields"])
        for k, v in extracted_obj.items():
            if k not in ("profile_id", "fields", "records") and k not in merged:
                merged[k] = v
        extracted_obj = merged

    out: Dict[str, ExtractedField] = {}
    for k, v in extracted_obj.items():
        if isinstance(v, dict) and "value" in v:
            val = v.get("value")
            if isinstance(val, list):
                vals = [str(x).strip() for x in val if str(x).strip()]
            elif val is None:
                vals = []
            else:
                s = str(val).strip()
                vals = [s] if s else []
            conf = v.get("confidence")
            out[k] = ExtractedField(
                values=vals,
                confidence=float(conf) if conf is not None else None,
                raw=v,
            )
        elif isinstance(v, list):
            out[k] = ExtractedField(
                values=[str(x).strip() for x in v if str(x).strip()],
                raw=v,
            )
        elif v is None:
            out[k] = ExtractedField(values=[], raw=v)
        else:
            s = str(v).strip()
            out[k] = ExtractedField(values=[s] if s else [], raw=v)

    # Flatten record-level fields from records[*] (block fields + subrecord rows)
    if isinstance(records_list, list):
        record_vals: Dict[str, List[str]] = {}
        for record in records_list:
            if not isinstance(record, dict):
                continue
            for rk, rv in record.items():
                if isinstance(rv, list):
                    # Subrecord array (invoice_rows, line_items, etc.)
                    for row in rv:
                        if isinstance(row, dict):
                            for col_name, col_val in row.items():
                                if col_val is not None:
                                    val = str(col_val).strip()
                                    if val:
                                        record_vals.setdefault(col_name, []).append(val)
                elif rv is not None and isinstance(rv, (str, int, float)):
                    # Direct block field (po_number, po_total_net, etc.)
                    val = str(rv).strip()
                    if val:
                        record_vals.setdefault(rk, []).append(val)
        for field_name, vals in record_vals.items():
            if field_name not in out:
                out[field_name] = ExtractedField(values=vals, raw=vals)

    return out


# ----------------------------
# Plan reading
# ----------------------------


def extract_plan_fields(plan: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(plan, dict):
        raise ValueError("plan.json must be a JSON object")

    if isinstance(plan.get("fields"), dict):
        return {
            str(k): (v if isinstance(v, dict) else {"_raw": v})
            for k, v in plan["fields"].items()
        }

    fields: Dict[str, Dict[str, Any]] = {}
    layouts = plan.get("layouts")
    if isinstance(layouts, list):
        for layout in layouts:
            if not isinstance(layout, dict):
                continue
            # Header fields
            lf = layout.get("fields")
            if isinstance(lf, dict):
                for k, v in lf.items():
                    fields[str(k)] = v if isinstance(v, dict) else {"_raw": v}
            # Record-level fields from records.block_start and records.subrecords.*.columns
            records = layout.get("records")
            if isinstance(records, dict):
                block_start = records.get("block_start", {})
                if isinstance(block_start, dict) and "field" in block_start:
                    fname = str(block_start["field"])
                    fields[fname] = {**block_start, "_record_level": True}
                subrecords = records.get("subrecords", {})
                if isinstance(subrecords, dict):
                    for sr_name, sr_spec in subrecords.items():
                        if not isinstance(sr_spec, dict):
                            continue
                        for col in sr_spec.get("columns", []):
                            if isinstance(col, dict) and "name" in col:
                                fname = str(col["name"])
                                fields[fname] = {**col, "_record_level": True, "_subrecord": sr_name}
        if fields:
            return fields

    raise ValueError(
        "Could not find fields in plan.json. Expected plan.fields or plan.layouts[*].fields"
    )


# ----------------------------
# Region extraction
# ----------------------------


@dataclasses.dataclass
class RegionHint:
    pages: Optional[List[int]] = None
    x_range: Optional[Tuple[float, float]] = None
    y_range: Optional[Tuple[float, float]] = None


def parse_region_hint(spec: Dict[str, Any]) -> RegionHint:
    rh = spec.get("region_hint")
    if isinstance(rh, dict):
        pages = rh.get("pages")
        xr = rh.get("x_range")
        yr = rh.get("y_range")
        return RegionHint(
            pages=[int(p) for p in pages] if isinstance(pages, list) else None,
            x_range=(float(xr[0]), float(xr[1]))
            if isinstance(xr, list) and len(xr) == 2
            else None,
            y_range=(float(yr[0]), float(yr[1]))
            if isinstance(yr, list) and len(yr) == 2
            else None,
        )

    anchor = spec.get("anchor")
    if isinstance(anchor, dict):
        pages = None
        page_scope = spec.get("page_scope") or anchor.get("page_scope")
        if isinstance(page_scope, dict) and isinstance(page_scope.get("pages"), list):
            pages = [int(p) for p in page_scope["pages"]]
        xr = anchor.get("x_range")
        yr = anchor.get("y_range")
        return RegionHint(
            pages=pages,
            x_range=(float(xr[0]), float(xr[1]))
            if isinstance(xr, list) and len(xr) == 2
            else None,
            y_range=(float(yr[0]), float(yr[1]))
            if isinstance(yr, list) and len(yr) == 2
            else None,
        )

    page_scope = spec.get("page_scope")
    if isinstance(page_scope, dict) and isinstance(page_scope.get("pages"), list):
        return RegionHint(pages=[int(p) for p in page_scope["pages"]])

    return RegionHint()


def token_in_region(t: Token, region: RegionHint) -> bool:
    if region.pages is not None and t.page not in region.pages:
        return False
    x0, y0, x1, y1 = t.bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    if region.x_range is not None and not (
        region.x_range[0] <= cx <= region.x_range[1]
    ):
        return False
    if region.y_range is not None and not (
        region.y_range[0] <= cy <= region.y_range[1]
    ):
        return False
    return True


def expand_region(region: RegionHint, pad_frac: float = 0.15) -> RegionHint:
    r = copy.deepcopy(region)
    if r.x_range is not None:
        lo, hi = r.x_range
        w = max(1.0, hi - lo)
        r.x_range = (lo - w * pad_frac, hi + w * pad_frac)
    if r.y_range is not None:
        lo, hi = r.y_range
        h = max(1.0, hi - lo)
        r.y_range = (lo - h * pad_frac, hi + h * pad_frac)
    return r


# ----------------------------
# Candidate detection
# ----------------------------

DATE_PATTERNS = [
    re.compile(r"^\d{4}[/-]\d{2}[/-]\d{2}$"),
    re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{4}$"),
]

AMOUNT_PATTERN = re.compile(
    r"^[\$\€\£]?\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?\s*$|^[\$\€\£]?\s*\d+(?:\.\d{2})?\s*$"
)


def infer_kind(field_name: str, spec: Dict[str, Any]) -> str:
    n = field_name.lower()

    validators = spec.get("validators")
    if isinstance(validators, list):
        for v in validators:
            if isinstance(v, dict):
                k = str(v.get("kind", "")).lower()
                if k in ("date", "amount", "int", "regex") and k != "regex":
                    return k

    if "date" in n:
        return "date"
    if any(
        x in n for x in ["amount", "total", "tax", "due", "balance", "price", "net"]
    ):
        return "amount"
    if any(x in n for x in ["qty", "quantity", "count", "page_number", "page"]):
        return "int"
    if any(
        x in n
        for x in ["invoice", "po", "order", "account", "id", "number", "nbr", "no"]
    ):
        return "id"
    return "text"


def normalize_value(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def token_matches_kind(tok_text: str, kind: str) -> bool:
    t = tok_text.strip()
    if not t:
        return False
    if kind == "date":
        return any(p.match(t) for p in DATE_PATTERNS)
    if kind == "amount":
        return bool(AMOUNT_PATTERN.match(t))
    if kind in ("int", "id"):
        return bool(re.match(r"^[A-Za-z0-9\-#/]+$", t)) and len(t) >= 2
    return True


def collect_candidates(
    tokens: List[Token], kind: str, max_candidates: int = 500
) -> List[str]:
    cands: List[str] = []
    for t in tokens:
        if token_matches_kind(t.text, kind):
            cands.append(normalize_value(t.text))
        if len(cands) >= max_candidates:
            break

    seen = set()
    out: List[str] = []
    for c in cands:
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


# ----------------------------
# Coverage model
# ----------------------------


@dataclasses.dataclass
class FieldCoverage:
    field: str
    kind: str
    available: int
    extracted: int
    matched: int
    missing: int
    satisfied: bool
    available_candidates: List[str]
    missing_candidates: List[str]


def compute_field_coverage(
    field_name: str,
    spec: Dict[str, Any],
    all_tokens: List[Token],
    extracted_map: Dict[str, ExtractedField],
    min_coverage: float,
) -> FieldCoverage:
    kind = infer_kind(field_name, spec)

    # Record-level fields: coverage = did extractor return any values?
    if spec.get("_record_level"):
        extracted_vals = extracted_map.get(field_name, ExtractedField(values=[])).values
        extracted = len(extracted_vals)
        satisfied = extracted >= 1
        return FieldCoverage(
            field=field_name,
            kind=kind,
            available=extracted,
            extracted=extracted,
            matched=extracted,
            missing=0 if satisfied else 1,
            satisfied=satisfied,
            available_candidates=extracted_vals[:30],
            missing_candidates=[] if satisfied else [field_name],
        )

    region = parse_region_hint(spec)

    if region.pages is None:
        region.pages = [1]

    region_tokens = [t for t in all_tokens if token_in_region(t, region)]
    candidates = collect_candidates(region_tokens, kind=kind, max_candidates=800)

    extracted_vals = extracted_map.get(field_name, ExtractedField(values=[])).values
    extracted_vals_norm = [
        normalize_value(x) for x in extracted_vals if normalize_value(x)
    ]

    cand_set = {c.lower() for c in candidates}
    ext_set = {e.lower() for e in extracted_vals_norm}

    matched = len(cand_set.intersection(ext_set))
    available = len(cand_set)
    extracted = len(ext_set)

    if available == 0:
        satisfied = extracted >= 1 if bool(spec.get("required", False)) else True
        missing = 0 if satisfied else 1
        return FieldCoverage(
            field=field_name,
            kind=kind,
            available=0,
            extracted=extracted,
            matched=matched,
            missing=missing,
            satisfied=satisfied,
            available_candidates=candidates,
            missing_candidates=[],
        )

    coverage = matched / max(1, available)
    satisfied = coverage >= min_coverage

    missing_candidates = [c for c in candidates if c.lower() not in ext_set]
    missing = len(missing_candidates)

    return FieldCoverage(
        field=field_name,
        kind=kind,
        available=available,
        extracted=extracted,
        matched=matched,
        missing=missing,
        satisfied=satisfied,
        available_candidates=candidates[:30],
        missing_candidates=missing_candidates[:30],
    )


# ----------------------------
# Extractor runner
# ----------------------------


def run_extractor(
    extractor_cmd: str, plan_path: str, tokens_path: str, out_path: str
) -> None:
    cmd = extractor_cmd.format(plan=plan_path, tokens=tokens_path, out=out_path)
    debug(f"Running extractor command: {cmd}")
    res = subprocess.run(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    debug(f"Extractor exit code: {res.returncode}")
    if res.stdout.strip():
        debug(f"Extractor stdout:\n{res.stdout.strip()}")
    if res.stderr.strip():
        debug(f"Extractor stderr:\n{res.stderr.strip()}")

    if res.returncode != 0:
        raise RuntimeError(
            f"Extractor failed (exit {res.returncode}).\n"
            f"CMD: {cmd}\n"
            f"STDOUT:\n{res.stdout}\n"
            f"STDERR:\n{res.stderr}\n"
        )


# ----------------------------
# LLM patch generation
# ----------------------------

PATCH_SCHEMA_EXAMPLE = {
    "patch": [
        {
            "field": "invoice_number",
            "region_hint": {"pages": [1], "x_range": [800, 1700], "y_range": [0, 280]},
            "anchor_words": ["Invoice", "Number", "No", "#"],
            "y_tolerance": 8,
            "pick": {"direction": "right", "same_line": True, "max_dx": 300},
        }
    ]
}


def validate_llm_patch(obj: Any, allowed_fields: List[str]) -> Dict[str, Any]:
    if not isinstance(obj, dict) or "patch" not in obj:
        raise ValueError("LLM output must be an object with key 'patch'")
    patch = obj["patch"]
    if not isinstance(patch, list):
        raise ValueError("'patch' must be a list")

    cleaned: List[Dict[str, Any]] = []
    for item in patch:
        if not isinstance(item, dict):
            continue
        field = item.get("field")
        if not isinstance(field, str) or field not in allowed_fields:
            continue

        out_item: Dict[str, Any] = {"field": field}

        rh = item.get("region_hint")
        if isinstance(rh, dict):
            rr: Dict[str, Any] = {}
            pages = rh.get("pages")
            if isinstance(pages, list) and pages:
                rr["pages"] = [int(p) for p in pages][:5]
            xr = rh.get("x_range")
            yr = rh.get("y_range")
            if isinstance(xr, list) and len(xr) == 2:
                rr["x_range"] = [float(xr[0]), float(xr[1])]
            if isinstance(yr, list) and len(yr) == 2:
                rr["y_range"] = [float(yr[0]), float(yr[1])]
            if rr:
                out_item["region_hint"] = rr

        aw = item.get("anchor_words")
        if isinstance(aw, list):
            out_item["anchor_words"] = [str(x) for x in aw if str(x).strip()][:12]

        yt = item.get("y_tolerance")
        if isinstance(yt, (int, float)):
            out_item["y_tolerance"] = int(max(1, min(50, yt)))

        pk = item.get("pick")
        if isinstance(pk, dict):
            ok: Dict[str, Any] = {}
            direction = pk.get("direction")
            if direction in ("right", "below", "same_line", "nearest"):
                ok["direction"] = direction
            same_line = pk.get("same_line")
            if isinstance(same_line, bool):
                ok["same_line"] = same_line
            max_dx = pk.get("max_dx")
            if isinstance(max_dx, (int, float)):
                ok["max_dx"] = int(max(10, min(2000, max_dx)))
            max_dy = pk.get("max_dy")
            if isinstance(max_dy, (int, float)):
                ok["max_dy"] = int(max(10, min(2000, max_dy)))
            if ok:
                out_item["pick"] = ok

        cleaned.append(out_item)

    return {"patch": cleaned}


def llm_call_openai(prompt: str, model: str, api_key: str, base_url: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You output only valid JSON. No extra text."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }
    debug(f"Calling OpenAI-compatible LLM at {base_url} with model={model}")
    r = requests.post(url, headers=headers, json=payload, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"LLM error {r.status_code}: {r.text}")
    data = r.json()
    return data["choices"][0]["message"]["content"]


def llm_call_ollama(prompt: str, model: str, base_url: str) -> str:
    url = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You output only valid JSON. No extra text."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.1},
    }
    debug(f"Calling Ollama at {base_url} with model={model}")
    r = requests.post(url, json=payload, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"Ollama error {r.status_code}: {r.text}")
    data = r.json()
    return data["message"]["content"]


def build_llm_prompt_for_fields(
    failing: List[FieldCoverage],
    plan_fields: Dict[str, Dict[str, Any]],
    all_tokens: List[Token],
) -> str:
    per_field_token_limit = 220
    blocks: List[str] = []

    blocks.append(
        "You are tuning an OCR extraction plan. Return ONLY JSON with key 'patch'.\n"
        "Do NOT output extracted values.\n"
        "Only propose minimal updates to region_hint / anchor_words / y_tolerance / pick.\n"
        "Never set pages to all pages unless clearly necessary.\n"
        "Keep regions tight; do not create huge ranges.\n"
        "Output format example:\n" + json.dumps(PATCH_SCHEMA_EXAMPLE, indent=2) + "\n"
    )

    for fc in failing:
        spec = plan_fields.get(fc.field, {})
        region = parse_region_hint(spec)
        if region.pages is None:
            region.pages = [1]

        region_exp = expand_region(region, pad_frac=0.20)
        slice_tokens = [t for t in all_tokens if token_in_region(t, region_exp)]
        slice_tokens.sort(key=lambda t: (t.page, t.bbox[1], t.bbox[0]))
        slice_tokens = slice_tokens[:per_field_token_limit]

        token_lines = []
        for t in slice_tokens:
            x0, y0, x1, y1 = t.bbox
            token_lines.append(
                f"p{t.page} ({int(x0)},{int(y0)},{int(x1)},{int(y1)}): {t.text}"
            )

        blocks.append(
            f"\nFIELD: {fc.field}\n"
            f"KIND: {fc.kind}\n"
            f"COVERAGE: available={fc.available}, extracted={fc.extracted}, matched={fc.matched}, missing={fc.missing}\n"
            f"CURRENT_SPEC_SNIPPET:\n{json.dumps(spec, ensure_ascii=False)[:2000]}\n"
            f"TOKENS_NEAR_REGION:\n" + "\n".join(token_lines) + "\n"
            "TASK: Propose a better region_hint and/or anchor_words and/or pick to improve extraction coverage.\n"
        )

    return "\n".join(blocks)


def apply_patch_to_plan(
    plan: Dict[str, Any], patch_obj: Dict[str, Any]
) -> Dict[str, Any]:
    patched = copy.deepcopy(plan)
    top_fields = (
        patched.get("fields") if isinstance(patched.get("fields"), dict) else None
    )
    layouts = (
        patched.get("layouts") if isinstance(patched.get("layouts"), list) else None
    )

    def patch_field_spec(spec: Dict[str, Any], p: Dict[str, Any]) -> None:
        if "region_hint" in p:
            spec["region_hint"] = p["region_hint"]
        if "anchor_words" in p:
            spec["anchor_words"] = p["anchor_words"]
        if "y_tolerance" in p:
            spec["y_tolerance"] = p["y_tolerance"]
        if "pick" in p:
            if not isinstance(spec.get("pick"), dict):
                spec["pick"] = {}
            spec["pick"].update(p["pick"])

    for p in patch_obj.get("patch", []):
        field = p["field"]
        if top_fields is not None and isinstance(top_fields.get(field), dict):
            patch_field_spec(top_fields[field], p)
            continue

        if layouts is not None:
            for layout in layouts:
                if isinstance(layout, dict) and isinstance(layout.get("fields"), dict):
                    if isinstance(layout["fields"].get(field), dict):
                        patch_field_spec(layout["fields"][field], p)
                        break

    return patched


# ----------------------------
# Main
# ----------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="Path to plan.json")
    ap.add_argument("--tokens", required=True, help="Path to tokens.json")
    ap.add_argument(
        "--extractor-cmd",
        default="python extract.py --plan {plan} --tokens {tokens} --out {out}",
        help="Command to run extractor. Use placeholders {plan} {tokens} {out}",
    )
    ap.add_argument(
        "--out", default="final_extraction.json", help="Final extraction output path"
    )
    ap.add_argument(
        "--report-out",
        default="coverage_report.json",
        help="Coverage report output path",
    )
    ap.add_argument("--max-rounds", type=int, default=int(os.getenv("MAX_ROUNDS", "1")))
    ap.add_argument(
        "--min-coverage", type=float, default=float(os.getenv("MIN_COVERAGE", "0.95"))
    )
    ap.add_argument(
        "--llm-provider",
        default=os.getenv("LLM_PROVIDER", "openai"),
        choices=["openai", "ollama"],
    )
    ap.add_argument("--llm-model", default=os.getenv("LLM_MODEL", "gpt-4o-mini"))
    ap.add_argument(
        "--ollama-url", default=os.getenv("OLLAMA_URL", "http://localhost:11434")
    )
    ap.add_argument(
        "--openai-api-key",
        default=os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY"),
    )
    ap.add_argument(
        "--openai-base-url",
        default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    ap.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately after first extractor failure",
    )
    ap.add_argument(
        "--stages-dir",
        default=os.getenv("STAGES_DIR", "stages"),
        help="Directory to write per-round artifacts (plan, extraction, coverage, patch)",
    )
    args = ap.parse_args()

    os.makedirs(args.stages_dir, exist_ok=True)

    debug("========== ORCHESTRATOR START ==========")
    debug(f"Plan path: {args.plan}")
    debug(f"Tokens path: {args.tokens}")
    debug(f"Extractor cmd template: {args.extractor_cmd}")
    debug(f"LLM provider: {args.llm_provider}")
    debug(f"LLM model: {args.llm_model}")
    debug(f"Max rounds: {args.max_rounds}")
    debug(f"Min coverage: {args.min_coverage}")

    plan = load_json(args.plan)
    tokens_obj = load_json(args.tokens)
    all_tokens = normalize_tokens(tokens_obj)

    debug(f"Loaded tokens: {len(all_tokens)}")
    if all_tokens:
        pages = sorted(list({t.page for t in all_tokens}))
        debug(f"Token pages: {pages}")

    plan_fields = extract_plan_fields(plan)
    template_field_names = sorted(list(plan_fields.keys()))

    debug(f"Template field count: {len(template_field_names)}")
    debug(f"Template fields sample: {short_list(template_field_names, 20)}")

    loop_report: Dict[str, Any] = {
        "max_rounds": args.max_rounds,
        "min_coverage": args.min_coverage,
        "llm_provider": args.llm_provider,
        "llm_model": args.llm_model,
        "rounds": [],
        "final_missing_fields": [],
    }

    working_plan = copy.deepcopy(plan)
    last_missing_signature: Optional[str] = None

    # Fix #1: track fields that have passed in any round — never re-patch them
    locked_fields: set = set()
    # Fix #2: merge best field values across all rounds (each field keeps its
    # value from the first round it passed — LLM cannot break it later)
    best_score: int = -1
    best_extracted_obj: Optional[Any] = None
    locked_field_values: Dict[str, Any] = {}  # fname -> best extracted value (header fields only)
    known_header_fields: Optional[set] = None  # populated from first extraction's fields dict

    with tempfile.TemporaryDirectory(prefix="smart_extract_") as tmpdir:
        for round_idx in range(1, args.max_rounds + 1):
            debug("")
            debug(f"========== ROUND {round_idx} ==========")

            round_info: Dict[str, Any] = {"round": round_idx}

            plan_path = os.path.join(tmpdir, f"plan_round_{round_idx}.json")
            extraction_path = os.path.join(tmpdir, f"extraction_round_{round_idx}.json")
            save_json(plan_path, working_plan)

            debug(f"Saved round plan to: {plan_path}")

            try:
                run_extractor(
                    args.extractor_cmd, plan_path, args.tokens, extraction_path
                )
            except Exception as e:
                round_info["extractor_error"] = str(e)
                loop_report["rounds"].append(round_info)
                save_json(args.report_out, loop_report)
                debug(f"Extractor failed in round {round_idx}: {e}")
                if args.fail_fast:
                    raise
                return 2

            extracted_obj = load_json(extraction_path)
            extracted_summary = summarize_extracted_fields(extracted_obj)
            round_info["extractor_summary"] = extracted_summary

            debug(
                f"Extractor output summary: {json.dumps(extracted_summary, ensure_ascii=False)}"
            )

            extracted_map = normalize_extracted(extracted_obj)
            # Fix #2: learn which fields are header fields from first extraction
            if known_header_fields is None:
                known_header_fields = set(extracted_obj.get("fields", {}).keys())
                debug(f"Header fields detected: {sorted(known_header_fields)}")
            # Fix #2: store any non-empty header field value seen this round
            # (first non-empty value wins — never overwrite an already-stored value)
            for hf in (known_header_fields or set()):
                if hf not in locked_field_values:
                    val = extracted_obj.get("fields", {}).get(hf)
                    if val is None:
                        val = extracted_obj.get(hf)
                    if val is not None and val != "":
                        locked_field_values[hf] = val
                        debug(f"Stored header field value: {hf} = {val!r}")
            debug(
                f"Normalized extracted field count seen by orchestrator: {len(extracted_map)}"
            )
            debug(
                f"Extracted field names sample: {short_list(sorted(list(extracted_map.keys())), 20)}"
            )

            coverages: List[FieldCoverage] = []
            failing: List[FieldCoverage] = []
            improved_fields: List[str] = []

            for fname in template_field_names:
                # Fix #1: skip coverage check for already-locked fields
                if fname in locked_fields:
                    improved_fields.append(fname)
                    continue
                fc = compute_field_coverage(
                    field_name=fname,
                    spec=plan_fields[fname] if fname in plan_fields else {},
                    all_tokens=all_tokens,
                    extracted_map=extracted_map,
                    min_coverage=args.min_coverage,
                )
                coverages.append(fc)
                if not fc.satisfied:
                    failing.append(fc)
                else:
                    if fname not in locked_fields:
                        locked_fields.add(fname)  # Fix #1: lock passing fields
                        # Fix #2: store header field values only (not record-level fields)
                        if known_header_fields and fname in known_header_fields:
                            val = extracted_obj.get("fields", {}).get(fname)
                            if val is None:
                                val = extracted_obj.get(fname)
                            if val is not None and val != "":
                                locked_field_values[fname] = val
                                debug(f"Locked header field value: {fname} = {val!r}")
                    improved_fields.append(fname)

            # Fix #2: track best round by number of satisfied fields
            round_score = len(improved_fields)
            if round_score > best_score:
                best_score = round_score
                best_extracted_obj = extracted_obj
                debug(f"New best result in round {round_idx}: {best_score}/{len(template_field_names)} fields satisfied")
            debug(f"Locked fields so far: {sorted(locked_fields)}")

            round_info["coverage"] = [dataclasses.asdict(c) for c in coverages]
            round_info["failing_fields"] = [c.field for c in failing]
            loop_report["rounds"].append(round_info)

            # ── Save stage snapshot (plan + extraction + coverage) ──────────
            stage_dir = os.path.join(args.stages_dir, f"round_{round_idx}")
            os.makedirs(stage_dir, exist_ok=True)
            save_json(os.path.join(stage_dir, "plan.json"), working_plan)
            save_json(os.path.join(stage_dir, "extraction.json"), extracted_obj)
            save_json(os.path.join(stage_dir, "coverage.json"), {
                "round": round_idx,
                "total_fields": len(template_field_names),
                "locked_count": len(locked_fields),
                "satisfied_count": len(improved_fields),
                "failing_fields": round_info["failing_fields"],
                "coverage": round_info["coverage"],
            })
            # ── Save extracted field values per round ────────────────────────
            failing_field_names = {fc.field for fc in failing}
            field_values_summary: Dict[str, Any] = {}
            for fname in template_field_names:
                ef = extracted_map.get(fname, ExtractedField(values=[]))
                spec = plan_fields.get(fname, {})
                validate_spec = spec.get("validate", {})
                validate_regex = (
                    validate_spec.get("regex", "")
                    if isinstance(validate_spec, dict)
                    else ""
                )
                field_values_summary[fname] = {
                    "extracted_values": ef.values[:20],
                    "satisfied": fname not in failing_field_names,
                    "validate_regex": validate_regex,
                }
            save_json(
                os.path.join(stage_dir, "field_values_summary.json"),
                {"round": round_idx, "fields": field_values_summary},
            )
            debug(f"Stage {round_idx} artifacts saved to: {stage_dir}")

            debug(
                f"Fields satisfied this round: {len(improved_fields)}/{len(template_field_names)}"
            )
            debug(f"Failing field count: {len(failing)}")
            debug(f"Failing fields: {short_list([c.field for c in failing], 30)}")

            if failing:
                debug("Coverage details for failing fields:")
                for fc in failing[:15]:
                    debug(
                        f"  - {fc.field}: kind={fc.kind}, available={fc.available}, "
                        f"extracted={fc.extracted}, matched={fc.matched}, missing={fc.missing}, "
                        f"satisfied={fc.satisfied}"
                    )
                    if fc.available_candidates:
                        debug(
                            f"    candidates sample: {short_list(fc.available_candidates, 8)}"
                        )
                    if fc.missing_candidates:
                        debug(
                            f"    missing sample: {short_list(fc.missing_candidates, 8)}"
                        )

            if not failing:
                save_json(args.out, extracted_obj)
                loop_report["final_missing_fields"] = []
                save_json(args.report_out, loop_report)
                debug(f"All fields satisfied by round {round_idx}")
                print(f"OK: all template fields satisfied by round {round_idx}")
                return 0

            missing_signature = ",".join(sorted([f.field for f in failing]))
            if last_missing_signature == missing_signature:
                # Fix #2: save best round result, not last round result
                save_json(args.out, best_extracted_obj or extracted_obj)
                loop_report["final_missing_fields"] = sorted([f.field for f in failing])
                save_json(args.report_out, loop_report)
                debug(
                    "No progress detected: failing field set unchanged from previous round"
                )
                debug(f"Still missing: {loop_report['final_missing_fields']}")
                debug(f"Saving best result from round with score {best_score}/{len(template_field_names)}")
                # Fix #2: inject all locked field values into the saved output
                out_obj = copy.deepcopy(best_extracted_obj or extracted_obj)
                out_obj.setdefault("fields", {}).update(locked_field_values)
                for k, v in locked_field_values.items():
                    out_obj[k] = v
                save_json(args.out, out_obj)
                print(
                    f"STOP: no progress after round {round_idx}. Still missing: {loop_report['final_missing_fields']}"
                )
                return 2
            last_missing_signature = missing_signature

            # Save extraction result before passing to LLM
            save_json(os.path.join(stage_dir, "before_llm_extraction.json"), extracted_obj)
            debug(f"Saved pre-LLM extraction result to: {stage_dir}/before_llm_extraction.json")

            # Run field_occurrences.py and extraction_summary.py before LLM
            for script in ["field_occurrences.py", "extraction_summary.py"]:
                if os.path.exists(script):
                    res = subprocess.run(
                        [sys.executable, script],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    if res.returncode == 0:
                        debug(f"Ran {script} successfully")
                    else:
                        debug(f"Error running {script}:\n{res.stderr[:400]}")

            # Build structured record of exactly what is passed to LLM
            llm_input_record: Dict[str, Any] = {"fields": []}
            per_field_token_limit = 220
            for fc in failing:
                spec = plan_fields.get(fc.field, {})
                region = parse_region_hint(spec)
                if region.pages is None:
                    region.pages = [1]
                region_exp = expand_region(region, pad_frac=0.20)
                slice_tokens = [t for t in all_tokens if token_in_region(t, region_exp)]
                slice_tokens.sort(key=lambda t: (t.page, t.bbox[1], t.bbox[0]))
                slice_tokens = slice_tokens[:per_field_token_limit]
                llm_input_record["fields"].append({
                    "field": fc.field,
                    "kind": fc.kind,
                    "coverage": {
                        "available": fc.available,
                        "extracted": fc.extracted,
                        "matched": fc.matched,
                        "missing": fc.missing,
                    },
                    "plan_spec": spec,
                    "tokens": [
                        {"page": t.page, "bbox": list(t.bbox), "text": t.text}
                        for t in slice_tokens
                    ],
                })
            save_json(os.path.join(stage_dir, "llm_input.json"), llm_input_record)
            debug(f"Saved LLM input record to: {stage_dir}/llm_input.json")

            # Call LLM once for all failing fields together
            prompt = build_llm_prompt_for_fields(
                failing=failing,
                plan_fields=plan_fields,
                all_tokens=all_tokens,
            )
            debug(f"Built LLM prompt for {len(failing)} failing fields")
            debug(f"Prompt preview (first 1200 chars):\n{prompt[:1200]}")

            llm_text = ""
            patch_result: Dict[str, Any] = {"patch": []}
            if args.llm_provider == "openai":
                if not args.openai_api_key:
                    raise RuntimeError(
                        "OPENAI_API_KEY or GROQ_API_KEY is required for llm-provider=openai"
                    )
                llm_text = llm_call_openai(
                    prompt=prompt,
                    model=args.llm_model,
                    api_key=args.openai_api_key,
                    base_url=args.openai_base_url,
                )
            else:
                llm_text = llm_call_ollama(
                    prompt=prompt,
                    model=args.llm_model,
                    base_url=args.ollama_url,
                )

            debug(f"Raw LLM response (first 800 chars):\n{llm_text[:800]}")

            allowed_fields = [fc.field for fc in failing]
            try:
                patch_raw = json.loads(llm_text)
            except Exception:
                m = re.search(r"\{.*\}", llm_text, re.DOTALL)
                if m:
                    patch_raw = json.loads(m.group(0))
                    patch_result = validate_llm_patch(patch_raw, allowed_fields=allowed_fields)
                else:
                    debug("LLM returned no JSON, skipping patch")
                    patch_raw = None
            else:
                patch_result = validate_llm_patch(patch_raw, allowed_fields=allowed_fields)

            patch_clean = patch_result
            round_info["llm_patch"] = patch_clean

            llm_audit = {
                "failing_fields": allowed_fields,
                "prompt": prompt,
                "raw_response": llm_text,
                "validated_patch": patch_clean,
            }
            save_json(os.path.join(stage_dir, "llm_patch.json"), patch_clean)
            save_json(os.path.join(stage_dir, "llm_audit.json"), llm_audit)
            debug(f"Stage {round_idx} LLM patch + audit saved to: {stage_dir}")

            patch_fields = [p.get("field") for p in patch_clean.get("patch", [])]
            debug(f"Validated LLM patch count: {len(patch_fields)}")
            debug(
                f"Fields patched by LLM: {short_list([x for x in patch_fields if isinstance(x, str)], 20)}"
            )
            debug(
                f"Clean patch JSON:\n{json.dumps(patch_clean, indent=2, ensure_ascii=False)}"
            )

            if not patch_clean.get("patch"):
                debug("LLM returned no usable patch entries")

            # Capture before-specs for every patched field
            before_specs = {
                p["field"]: copy.deepcopy(plan_fields.get(p["field"], {}))
                for p in patch_clean.get("patch", [])
                if p.get("field")
            }

            working_plan = apply_patch_to_plan(working_plan, patch_clean)
            debug("Applied patch to working plan")

            plan_fields = extract_plan_fields(working_plan)
            template_field_names = sorted(list(plan_fields.keys()))

            # Save patch diff (old spec vs new spec for each patched field)
            patch_diff = [
                {
                    "field": p["field"],
                    "llm_changes": {k: p[k] for k in p if k != "field"},
                    "before_spec": before_specs.get(p["field"], {}),
                    "after_spec": plan_fields.get(p["field"], {}),
                }
                for p in patch_clean.get("patch", [])
                if p.get("field")
            ]
            save_json(os.path.join(stage_dir, "patch_diff.json"), patch_diff)
            debug(f"Stage {round_idx} patch diff saved to: {stage_dir}/patch_diff.json")

            time.sleep(0.2)

        debug("")
        debug("========== FINAL PASS AFTER MAX ROUNDS ==========")

        final_plan_path = os.path.join(tmpdir, "plan_final.json")
        final_extraction_path = os.path.join(tmpdir, "extraction_final.json")
        save_json(final_plan_path, working_plan)
        run_extractor(
            args.extractor_cmd, final_plan_path, args.tokens, final_extraction_path
        )
        final_extracted_obj = load_json(final_extraction_path)

        final_summary = summarize_extracted_fields(final_extracted_obj)
        debug(
            f"Final extractor output summary: {json.dumps(final_summary, ensure_ascii=False)}"
        )

        final_map = normalize_extracted(final_extracted_obj)
        final_plan_fields = extract_plan_fields(working_plan)
        final_failing = []

        for fname in final_plan_fields.keys():
            fc = compute_field_coverage(
                fname,
                final_plan_fields[fname],
                all_tokens,
                final_map,
                args.min_coverage,
            )
            if not fc.satisfied:
                final_failing.append(fname)

        # Fix #2: compare final run against best seen so far, save whichever is better
        final_score = sum(
            1 for fname in final_plan_fields if fname not in final_failing
        )
        if final_score > best_score:
            best_extracted_obj = final_extracted_obj
            debug(f"Final pass beat previous best: {final_score} vs {best_score}")
        else:
            debug(f"Using best result from earlier round (score {best_score} > {final_score})")
        # Fix #2: inject all locked field values into the saved output
        out_obj = copy.deepcopy(best_extracted_obj or final_extracted_obj)
        out_obj.setdefault("fields", {}).update(locked_field_values)
        for k, v in locked_field_values.items():
            out_obj[k] = v
        save_json(args.out, out_obj)
        loop_report["final_missing_fields"] = sorted(final_failing)
        save_json(args.report_out, loop_report)

        # ── Save final stage snapshot ────────────────────────────────────────
        final_stage_dir = os.path.join(args.stages_dir, "final")
        os.makedirs(final_stage_dir, exist_ok=True)
        save_json(os.path.join(final_stage_dir, "plan.json"), working_plan)
        save_json(os.path.join(final_stage_dir, "extraction.json"), final_extracted_obj)
        save_json(os.path.join(final_stage_dir, "coverage.json"), {
            "final_missing_fields": loop_report["final_missing_fields"],
        })
        debug(f"Final stage artifacts saved to: {final_stage_dir}")

        debug(f"Final missing fields: {loop_report['final_missing_fields']}")
        debug(f"Saved final extraction to: {args.out}")
        debug(f"Saved coverage report to: {args.report_out}")
        debug("========== ORCHESTRATOR END ==========")

        print(
            f"DONE: max rounds reached. Still missing: {loop_report['final_missing_fields']}"
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
