#!/usr/bin/env python3
"""
statistics_agent/final_output/chunkedplusa.py

Chunked extraction pipeline with boundary-aware chunking (Fix 2).

Key difference from chunkedplus.py:
  Instead of splitting pages at fixed intervals (which can cut a PO block in two),
  this version scans every page for the block-start anchor words and only cuts at
  real block boundaries.  A 1-page overlap is added at each chunk boundary so that
  blocks starting near the end of a chunk and spilling onto the next page are fully
  captured.  After extraction, duplicate records (same po_number) are merged,
  keeping the copy with the most data.

Strategy:
  1. Find every page that contains ALL block_anchor words (default: PURCHASE ORDER #:).
  2. Accumulate pages into the current chunk.
  3. When a boundary page is reached AND the current chunk already has >= target_size
     pages, cut here.
  4. Append the first page of the next chunk to each chunk (1-page overlap).
  5. After extraction, deduplicate records by po_number.

Everything else (5-strategy verification, LLM calls, prompts) is identical to
chunkedplus.py.

Usage:
    cd c:/Users/raama/Downloads/Final_pdf_planer/Final_pdf_planer
    python statistics_agent/final_output/chunkedplusa.py --tokens grainger_out/tokens.json
    python statistics_agent/final_output/chunkedplusa.py --skip-llm
    python statistics_agent/final_output/chunkedplusa.py --record-chunk-size 8
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    print("ERROR: pip install requests", file=sys.stderr)
    raise

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT       = Path(__file__).resolve().parent.parent.parent
EXTRACT_PY = ROOT / "extract.py"
PLANS_DIR  = ROOT / "template"
OUT_DIR    = Path(__file__).resolve().parent / "chunkedplusa_results"
REF_RESULT = ROOT / "result_grainger.json"
REF_PLAN   = ROOT / "template" / "grainger.json"

TOKENS_PATH = PLANS_DIR / "grainger_tokens" / "tokens.json"
ALT_TOKENS  = ROOT / "grainger_out" / "tokens.json"
NORMALIZE_PY = ROOT / "normalize_pdf.py"

COMBINED_PLAN_PATH = OUT_DIR / "combined_plan.json"
EXTRACTION_PATH    = OUT_DIR / "extraction.json"

# ---------------------------------------------------------------------------
# LLM config
# ---------------------------------------------------------------------------
GROQ_API_KEY  = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY", "")
GROQ_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL     = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS    = 8192
TEMPERATURE   = 0.2

HEADER_CHUNK_MAX_ROWS  = 200
RECORD_CHUNK_ROWS_PAGE = 35
RECORD_CHUNK_MAX_PAGES = 5

MAX_REPAIR_ROUNDS = 2


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def llm_call(prompt: str) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }
    body = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
    }
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers=headers,
        json=body,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def load_tokens(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def format_chunk_tokens(tokens_obj: dict, pages: list[int],
                        max_rows_per_page: int, max_pages: int) -> str:
    lines = []
    shown = 0
    for page in tokens_obj.get("pages", []):
        pg = page.get("page")
        if pg not in pages:
            continue
        img_w = page.get("image_w", "?")
        img_h = page.get("image_h", "?")
        lines.append(f"\n--- PAGE {pg}  (image {img_w}x{img_h} px, coords 0-1000) ---")
        count = 0
        for word, box in zip(page.get("words", []), page.get("boxes", [])):
            if len(box) == 4:
                lines.append(
                    f"  {str(word):40s}  x={box[0]:4d}-{box[2]:4d}  y={box[1]:4d}-{box[3]:4d}"
                )
                count += 1
                if count >= max_rows_per_page:
                    remaining = len(page.get("words", [])) - count
                    if remaining > 0:
                        lines.append(f"  ... (+{remaining} more tokens on this page)")
                    break
        shown += 1
        if shown >= max_pages:
            remaining_pages = [p for p in pages if p > pg]
            if remaining_pages:
                lines.append(
                    f"\n  ... (pages {remaining_pages} not shown -- same structure repeats)"
                )
            break
    return "\n".join(lines)


def get_page_tokens(tokens_obj: dict, pages: list[int]) -> list[tuple[str, list[int], int]]:
    result = []
    for page in tokens_obj.get("pages", []):
        pg = page.get("page")
        if pg not in pages:
            continue
        for word, box in zip(page.get("words", []), page.get("boxes", [])):
            if len(box) == 4:
                result.append((str(word), box, pg))
    return result


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object in LLM response")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("Incomplete JSON in LLM response")


# ---------------------------------------------------------------------------
# Boundary-aware chunking (Fix 2)
# ---------------------------------------------------------------------------

def chunk_at_block_boundaries(
    tokens_obj: dict,
    block_anchor: list[str] | None = None,
    target_size: int = 10,
    overlap: int = 1,
) -> list[list[int]]:
    """
    Partition document pages into chunks, cutting ONLY at block-start boundaries.

    1. Scans every page for block_anchor words (all must appear on the page).
    2. Accumulates pages; cuts when a boundary page is reached AND the current
       chunk already has >= target_size pages.
    3. Appends the first `overlap` pages of the next chunk to the current chunk so
       that PO blocks starting near a boundary and spilling onto the next page are
       fully captured by both adjacent chunks.
    4. Falls back to even-size chunks if no anchor pages are found.

    The header chunk (first page) is always returned as chunk 0.
    """
    all_pages = [p.get("page") for p in tokens_obj.get("pages", []) if p.get("page")]
    if not all_pages:
        return []

    if block_anchor is None:
        block_anchor = ["PURCHASE", "ORDER", "#:"]
    anchor_set = set(block_anchor)

    # Pages that contain ALL block_anchor words
    block_start_pages: set[int] = {
        page["page"]
        for page in tokens_obj.get("pages", [])
        if page.get("page") is not None
        and anchor_set.issubset(set(page.get("words", [])))
    }

    header_chunk = [all_pages[0]]
    record_pages = all_pages[1:]

    if not record_pages:
        return [header_chunk]

    if not block_start_pages:
        # Fallback: fixed-size chunks (same as original auto_chunk_pages)
        return [header_chunk] + [
            record_pages[i : i + target_size]
            for i in range(0, len(record_pages), target_size)
        ]

    # Build base chunks, cutting only at block boundaries
    base_chunks: list[list[int]] = []
    current: list[int] = []

    for pg in record_pages:
        if pg in block_start_pages and len(current) >= target_size:
            base_chunks.append(current)
            current = [pg]
        else:
            current.append(pg)

    if current:
        base_chunks.append(current)

    # Add overlap: append the first `overlap` pages of the next chunk to each chunk
    result: list[list[int]] = [header_chunk]
    for i, chunk in enumerate(base_chunks):
        if overlap > 0 and i + 1 < len(base_chunks):
            extra = base_chunks[i + 1][:overlap]
            result.append(chunk + extra)
        else:
            result.append(chunk)

    return result


# ---------------------------------------------------------------------------
# Record deduplication (needed because overlap can produce duplicate PO blocks)
# ---------------------------------------------------------------------------

def _record_score(rec: dict) -> int:
    """Higher score = more complete record."""
    score = 0
    for k, v in rec.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            score += len(v) * 10
        elif isinstance(v, list) and v:
            score += len(v)
        elif v is not None and v != "":
            score += 1
    return score


def dedup_records(records: list[dict], id_field: str = "po_number") -> list[dict]:
    """
    Deduplicate records by id_field, keeping the copy with the highest score
    (most non-null fields and largest subtable row counts).
    Preserves original order of first occurrence.
    """
    seen: dict[str, int] = {}   # id_value -> index in `out`
    out: list[dict] = []

    for rec in records:
        key = rec.get(id_field)
        if key is None:
            out.append(rec)
            continue

        key_str = str(key)
        if key_str not in seen:
            seen[key_str] = len(out)
            out.append(rec)
        else:
            idx = seen[key_str]
            if _record_score(rec) > _record_score(out[idx]):
                out[idx] = rec

    return out


# ---------------------------------------------------------------------------
# Reference plan helpers
# ---------------------------------------------------------------------------

def load_ref_data(ref_plan_path: Path) -> tuple[dict, str]:
    cats: dict = {"header": [], "record": [], "subrecords": {}}
    ref_records_json = ""
    if not ref_plan_path.exists():
        return cats, ref_records_json

    with open(ref_plan_path, encoding="utf-8") as f:
        ref_obj = json.load(f)

    seen: set[str] = set()
    for layout in ref_obj.get("layouts", []):
        for fname in layout.get("fields", {}):
            if not fname.startswith("_") and fname not in seen:
                cats["header"].append(fname)
                seen.add(fname)
        records = layout.get("records", {})
        if records and not ref_records_json:
            def strip_comments(obj):
                if isinstance(obj, dict):
                    return {k: strip_comments(v) for k, v in obj.items()
                            if not k.startswith("_")}
                if isinstance(obj, list):
                    return [strip_comments(v) for v in obj]
                return obj
            ref_records_json = json.dumps(strip_comments(records), indent=2)
        for fname in records.get("fields", {}):
            if not fname.startswith("_") and fname not in seen:
                cats["record"].append(fname)
                seen.add(fname)
        for subname, sub in records.get("subrecords", {}).items():
            cols = []
            for col in sub.get("columns", []):
                cname = col.get("name", "")
                if cname and not cname.startswith("_") and cname not in seen:
                    cols.append(cname)
                    seen.add(cname)
            if cols:
                cats["subrecords"][subname] = cols

    return cats, ref_records_json


# ---------------------------------------------------------------------------
# Verification strategies (identical to chunkedplus.py)
# ---------------------------------------------------------------------------

def _iter_layout_field_specs(layout: dict):
    for fname, spec in layout.get("fields", {}).items():
        if not fname.startswith("_"):
            yield fname, spec, "header"
    rec = layout.get("records", {})
    for fname, spec in rec.get("fields", {}).items():
        if not fname.startswith("_"):
            yield fname, spec, "record"
    for subname, sub in rec.get("subrecords", {}).items():
        for col in sub.get("columns", []):
            cname = col.get("name", "")
            if cname and not cname.startswith("_"):
                yield cname, col, f"subrecord:{subname}"


def _fuzzy_closest(word: str, token_words: list[str]) -> str | None:
    wl = word.lower()
    for t in token_words:
        if wl in t.lower() or t.lower() in wl:
            return t
    for t in token_words:
        if t.lower().startswith(wl[:4]) and len(wl) >= 4:
            return t
    return None


def check_anchor_words(layout: dict, page_tokens: list[tuple[str, list[int], int]]) -> list[str]:
    token_words = [w for w, _, _ in page_tokens]
    token_set = set(token_words)
    issues = []
    for fname, spec, loc in _iter_layout_field_specs(layout):
        anchor = spec.get("anchor", {})
        if not isinstance(anchor, dict):
            continue
        words = anchor.get("words", [])
        for w in words:
            if w not in token_set:
                closest = _fuzzy_closest(w, token_words)
                hint = f" (closest token: '{closest}')" if closest else " (no close match found)"
                issues.append(
                    f"  Strategy 1 [{loc}] field '{fname}': "
                    f"anchor word '{w}' NOT in token list{hint}"
                )
    return issues


def check_and_fix_anchor_xrange(layout: dict,
                                 page_tokens: list[tuple[str, list[int], int]]) -> list[str]:
    fixes = []
    for fname, spec, loc in _iter_layout_field_specs(layout):
        anchor = spec.get("anchor", {})
        if not isinstance(anchor, dict):
            continue
        words = anchor.get("words", [])
        xr = anchor.get("x_range")
        if not xr or len(xr) < 2:
            continue

        x1, x2 = xr[0], xr[1]
        expanded = False
        for word, box, _ in page_tokens:
            if word in words:
                tok_x1, tok_x2 = box[0], box[2]
                new_x1, new_x2 = x1, x2
                if tok_x1 < x1:
                    new_x1 = tok_x1 - 5
                    expanded = True
                if tok_x2 > x2:
                    new_x2 = tok_x2 + 5
                    expanded = True
                x1, x2 = new_x1, new_x2

        if expanded:
            old = list(anchor["x_range"])
            anchor["x_range"] = [x1, x2]
            fixes.append(
                f"  Strategy 2 [{loc}] field '{fname}': "
                f"anchor x_range expanded {old} -> [{x1}, {x2}]"
            )
    return fixes


def check_and_fix_pick_direction(layout: dict,
                                  page_tokens: list[tuple[str, list[int], int]]) -> list[str]:
    fixes = []
    Y_TOL = 10
    BELOW_MAX = 100
    VALUE_PAT = re.compile(
        r"^\d{2}/\d{2}/\d{4}$"
        r"|^\d[\d,]*\.?\d*$"
        r"|^\(\d[\d,]*\.?\d*\)$"
        r"|^\$[\d,]+\.?\d*$"
        r"|^[A-Z0-9]{4,}$"
    )

    for fname, spec, loc in _iter_layout_field_specs(layout):
        if loc != "header":
            continue
        pick = spec.get("pick", {})
        if not isinstance(pick, dict):
            continue
        if pick.get("type") != "first_match_right_of_anchor":
            continue

        anchor = spec.get("anchor", {})
        if not isinstance(anchor, dict):
            continue
        anchor_words = set(anchor.get("words", []))
        y_tol = pick.get("y_tolerance", 6)

        anchor_matches = [
            (word, box) for word, box, _ in page_tokens if word in anchor_words
        ]
        if not anchor_matches:
            continue

        # Strategy 6 — Anchor disambiguation: pick the anchor token whose
        # x-centre is closest to the field's pick.x_range centre rather than
        # the rightmost, so fields sharing the same anchor word (e.g. "Date"
        # for both date_from and date_to) each resolve to their correct token.
        pick_xr = pick.get("x_range", [0, 1000])
        if isinstance(pick_xr, list) and len(pick_xr) == 2:
            pick_cx = (pick_xr[0] + pick_xr[1]) / 2.0
        else:
            pick_cx = 500.0
        anchor_matches.sort(
            key=lambda wb: abs((wb[1][0] + wb[1][2]) / 2.0 - pick_cx)
        )
        _, anchor_box = anchor_matches[0]
        ax1, ay1, ax2, ay2 = anchor_box
        anchor_y_center = (ay1 + ay2) // 2

        right_value_tokens = [
            (word, box) for word, box, _ in page_tokens
            if box[0] > ax2
            and abs((box[1] + box[3]) // 2 - anchor_y_center) <= max(y_tol, Y_TOL)
            and word not in anchor_words
            and VALUE_PAT.match(word)
        ]
        below_value_tokens = [
            (word, box) for word, box, _ in page_tokens
            if box[1] >= ay2
            and box[1] <= ay2 + BELOW_MAX
            and word not in anchor_words
            and VALUE_PAT.match(word)
        ]

        if not right_value_tokens and below_value_tokens:
            anchor_x_center = (ax1 + ax2) // 2
            below_value_tokens.sort(
                key=lambda wb: abs((wb[1][0] + wb[1][2]) // 2 - anchor_x_center)
            )
            best_word, best_box = below_value_tokens[0]
            new_x_range = [max(0, best_box[0] - 10), min(1000, best_box[2] + 10)]

            old_type = pick["type"]
            old_xr = pick.get("x_range", "?")
            pick["type"] = "first_match_below_anchor"
            pick["x_range"] = new_x_range
            pick.pop("y_tolerance", None)

            fixes.append(
                f"  Strategy 3 [auto-fix] [{loc}] field '{fname}': "
                f"pick.type '{old_type}' -> 'first_match_below_anchor' "
                f"(no value right; '{best_word}' found below). "
                f"pick.x_range {old_xr} -> {new_x_range}"
            )

    return fixes


def check_regex_dryrun(layout: dict,
                        page_tokens: list[tuple[str, list[int], int]]) -> list[str]:
    issues = []
    for fname, spec, loc in _iter_layout_field_specs(layout):
        if loc != "header":
            continue
        validate = spec.get("validate", {})
        regex_str = validate.get("regex", "")
        if not regex_str:
            continue
        try:
            pattern = re.compile(regex_str)
        except re.error:
            issues.append(
                f"  Strategy 4 [{loc}] field '{fname}': "
                f"validate.regex '{regex_str}' is invalid."
            )
            continue

        anchor = spec.get("anchor", {})
        if not isinstance(anchor, dict):
            continue
        anchor_words = set(anchor.get("words", []))
        pick = spec.get("pick", {})
        pick_xr = pick.get("x_range", [0, 1000]) if isinstance(pick, dict) else [0, 1000]
        y_tol = (pick.get("y_tolerance", 6) if isinstance(pick, dict) else 6)

        anchor_positions = [
            box for word, box, _ in page_tokens if word in anchor_words
        ]
        if not anchor_positions:
            continue

        ax1, ay1, ax2, ay2 = anchor_positions[0]
        anchor_y_center = (ay1 + ay2) // 2
        BELOW_RANGE = 60

        candidates = []
        for word, box, _ in page_tokens:
            if word in anchor_words:
                continue
            tok_y_center = (box[1] + box[3]) // 2
            in_x_range = pick_xr[0] <= box[0] and box[2] <= pick_xr[1] + 50
            on_same_row = abs(tok_y_center - anchor_y_center) <= y_tol + 4
            below_anchor = box[1] >= ay2 and box[1] <= ay2 + BELOW_RANGE
            if in_x_range and (on_same_row or below_anchor):
                candidates.append(word)

        if not candidates:
            continue

        passing = []
        failing = []
        for cand in candidates:
            variants = [
                cand,
                cand.strip("()$,. "),
                re.sub(r"[^0-9A-Za-z/.-]", "", cand),
            ]
            if any(pattern.fullmatch(v) for v in variants if v):
                passing.append(cand)
            else:
                failing.append(cand)

        if failing and not passing:
            sample = failing[:4]
            stripped = [re.sub(r"[^0-9A-Za-z/.-]", "", c) for c in sample]
            issues.append(
                f"  Strategy 4 [{loc}] field '{fname}': "
                f"regex '{regex_str}' matches NO nearby tokens. "
                f"Candidates: {sample}. Stripped: {stripped}."
            )
    return issues


# ---------------------------------------------------------------------------
# Strategy 5: mini-extraction helpers
# ---------------------------------------------------------------------------

def run_extract_on_layout(layout: dict, tokens_path: Path,
                           tmp_dir: Path) -> dict | None:
    plan = {"profile_id": "chunkedplusa_verify", "layouts": [layout]}
    plan_path = tmp_dir / "verify_plan.json"
    out_path   = tmp_dir / "verify_out.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(EXTRACT_PY),
         "--plan", str(plan_path),
         "--tokens", str(tokens_path),
         "--out", str(out_path)],
        capture_output=True, text=True,
    )
    if out_path.exists():
        try:
            with open(out_path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def _is_empty(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    if isinstance(v, (list, dict)) and len(v) == 0:
        return True
    return False


def find_null_required_fields(extracted: dict, required_fields: list[str]) -> list[str]:
    fields = extracted.get("fields", {}) or {}
    return [f for f in required_fields if _is_empty(fields.get(f))]


def gather_token_evidence(null_fields: list[str], layout: dict,
                           page_tokens: list[tuple[str, list[int], int]]) -> str:
    evidence_lines = [
        "The following required fields returned NULL. "
        "Token evidence near each anchor:"
    ]
    CONTEXT_RADIUS_X = 200
    CONTEXT_RADIUS_Y = 80

    field_map: dict[str, dict] = {}
    for fname, spec, _ in _iter_layout_field_specs(layout):
        field_map[fname] = spec

    for fname in null_fields:
        spec = field_map.get(fname)
        if not spec:
            evidence_lines.append(f"\n  Field '{fname}': not found in layout spec.")
            continue

        anchor = spec.get("anchor", {}) if isinstance(spec.get("anchor"), dict) else {}
        anchor_words = set(anchor.get("words", []))
        pick = spec.get("pick", {}) if isinstance(spec.get("pick"), dict) else {}
        pick_type = pick.get("type", "unknown")
        pick_xr = pick.get("x_range", [0, 1000])
        validate_regex = (spec.get("validate", {}) or {}).get("regex", "")

        anchor_positions = [
            (word, box) for word, box, _ in page_tokens if word in anchor_words
        ]

        evidence_lines.append(f"\n  Field '{fname}':")
        evidence_lines.append(f"    anchor.words = {list(anchor_words)}")
        evidence_lines.append(f"    pick.type    = {pick_type}")
        evidence_lines.append(f"    pick.x_range = {pick_xr}")
        if validate_regex:
            evidence_lines.append(f"    validate.regex = '{validate_regex}'")

        if not anchor_positions:
            evidence_lines.append(
                f"    ANCHOR NOT FOUND. Searching fragments of {list(anchor_words)}:"
            )
            frags = list(anchor_words)
            for word, box, pg in page_tokens:
                for frag in frags:
                    if any(c in word.lower() for c in frag.lower()[:4:1] if c.isalpha()):
                        evidence_lines.append(
                            f"      page {pg}: '{word}'  x={box[0]}-{box[2]}  y={box[1]}-{box[3]}"
                        )
                        break
                if len(evidence_lines) > 40:
                    break
        else:
            anchor_word, anchor_box = anchor_positions[0]
            ax1, ay1, ax2, ay2 = anchor_box
            anchor_yc = (ay1 + ay2) // 2
            evidence_lines.append(
                f"    Anchor: '{anchor_word}'  x={ax1}-{ax2}  y={ay1}-{ay2}"
            )
            evidence_lines.append(
                f"    Nearby tokens (x+/-{CONTEXT_RADIUS_X}, y+/-{CONTEXT_RADIUS_Y}):"
            )
            shown = 0
            for word, box, pg in page_tokens:
                if word in anchor_words:
                    continue
                tok_xc = (box[0] + box[2]) // 2
                tok_yc = (box[1] + box[3]) // 2
                if (abs(tok_xc - (ax1 + ax2) // 2) <= CONTEXT_RADIUS_X
                        and abs(tok_yc - anchor_yc) <= CONTEXT_RADIUS_Y):
                    direction = ""
                    if abs(tok_yc - anchor_yc) <= 12:
                        direction = "RIGHT" if box[0] > ax2 else "LEFT"
                    elif box[1] > ay2:
                        direction = "BELOW"
                    elif box[3] < ay1:
                        direction = "ABOVE"
                    evidence_lines.append(
                        f"      '{word}':  x={box[0]}-{box[2]}  y={box[1]}-{box[3]}  [{direction}]"
                    )
                    shown += 1
                if shown >= 20:
                    evidence_lines.append("      ... (more tokens omitted)")
                    break
    return "\n".join(evidence_lines)


def build_repair_prompt(original_prompt: str, layout: dict,
                         evidence: str, issues: list[str]) -> str:
    issue_block = "\n".join(issues) if issues else "  (none)"
    layout_json = json.dumps(layout, indent=2)[:3000]
    return textwrap.dedent(f"""
You previously generated a layout JSON that has problems. Please fix it.

=== STATIC VERIFICATION ISSUES ===
{issue_block}

=== MINI-EXTRACTION EVIDENCE (fields that returned null) ===
{evidence}

=== YOUR PREVIOUS LAYOUT ===
{layout_json}

=== ORIGINAL TASK ===
{original_prompt}

Output a corrected layout JSON that fixes all issues above.
Use the token evidence to choose correct anchor words, x_ranges, pick types, regexes.
Output ONLY the corrected layout JSON object. No markdown. No explanation.
""").strip()


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

SCHEMA_REMINDER = """
=== LAYOUT JSON SCHEMA ===
Output ONE layout object (a single element of the "layouts" array):

{
  "name": "<descriptive_name>",
  "page_scope": { "pages": [<page numbers>] },
  "fields": {
    "<field_name>": {
      "anchor": { "words": ["WORD"], "x_range": [x1, x2], "any_y": true },
      "pick": { "type": "<pick_type>", "x_range": [x1, x2], "y_tolerance": 6, "max_words_right": 2 },
      "validate": { "regex": "^pattern$" }
    }
  },
  "records": {
    "type": "block_repeat",
    "block_start": { "anchor": {...}, "field": "<id_field>", "pick": {...} },
    "block_end": { "anchor": {...} },
    "subrecords": {
      "<name>": {
        "type": "spatial_table_repeat",
        "header_anchor": { "words": [...], "x_range": [0, 1000] },
        "data_rows_below_header": { "max_rows": 20, "min_non_null_cols": 2,
          "stop_when_row_contains": { "words": [...], "x_range": [...] } },
        "columns": [
          { "name": "<col>", "x_range": [x1, x2], "validate": { "regex": "..." } },
          { "name": "<col>", "x_range": [x1, x2], "type": "join_all_in_range" }
        ]
      }
    },
    "fields": {
      "<field>": { "collect_all": true, "anchor": {...}, "pick": {...}, "validate": {...} }
    }
  }
}

PICK TYPES: first_match_right_of_anchor | first_match_below_anchor |
            first_match_left_of_anchor | collect_same_row_until_word |
            collect_same_row_right_matching | collect_until_anchor_word

RULES:
- All coordinates normalised 0-1000. Add ~10px padding around token positions.
- Every anchor word must appear verbatim in the token list shown.
- Output ONLY the layout JSON object. No markdown. No explanation.
"""


def build_header_prompt(chunk_tokens: str, pages: list[int],
                         header_fields: list[str]) -> str:
    fields_list = "\n".join(f"  - {f}" for f in header_fields)
    return textwrap.dedent(f"""
You are an expert document extraction engineer writing ONE layout JSON object.

{SCHEMA_REMINDER}

=== DOCUMENT TOKENS (pages {pages}) ===
{chunk_tokens}

=== YOUR TASK ===
Write ONE layout object that extracts HEADER fields from pages {pages}.

Set page_scope to: {{"pages": {pages}}}
Include a "fields" section with these fields (do NOT include "records"):
{fields_list}

- For each field, find the label token and set anchor.words + anchor.x_range.
- Set pick.x_range to capture only the value, not neighbouring tokens.
- Add validate.regex wherever the value format is predictable.
- Output ONLY the layout JSON object.
""").strip()


def build_records_prompt(chunk_tokens: str, pages: list[int],
                          record_fields: list[str],
                          subrecords: dict[str, list[str]],
                          ref_records_json: str,
                          chunk_index: int) -> str:
    rec_list = "\n".join(f"  - {f}  (use collect_all: true)" for f in record_fields)
    sub_lines = []
    for subname, cols in subrecords.items():
        sub_lines.append(f"\n  Subrecord '{subname}' columns:")
        for c in cols:
            sub_lines.append(f"    - {c}")
    sub_text = "\n".join(sub_lines) if sub_lines else "  (none)"

    return textwrap.dedent(f"""
You are an expert document extraction engineer writing ONE layout JSON object.

{SCHEMA_REMINDER}

=== REFERENCE RECORDS STRUCTURE ===
{ref_records_json}

=== DOCUMENT TOKENS (pages {pages}) ===
{chunk_tokens}

=== YOUR TASK ===
Write ONE layout object that extracts REPEATING BLOCK records from pages {pages}.

Set page_scope to: {{"pages": {pages}}}
The layout MUST have a "records" section using block_repeat.

Record-level fields (in records.fields, each with collect_all: true):
{rec_list}

Subrecord columns (in records.subrecords):
{sub_text}

Critical rules:
- block_start.anchor must use the EXACT token words that mark the start of each repeating block.
- block_end.anchor must use the EXACT token words that mark the end of the block.
- header_anchor.words for each subrecord must exactly match the column header row in tokens.
- Every column x_range must match the actual x positions in the tokens.
- Do NOT include a "fields" key -- only "name", "page_scope", and "records".
- Output ONLY the layout JSON object.
""").strip()


def build_generic_header_prompt(chunk_tokens: str, pages: list[int]) -> str:
    return textwrap.dedent(f"""
You are an expert document extraction engineer writing ONE layout JSON object.

{SCHEMA_REMINDER}

=== DOCUMENT TOKENS (pages {pages}) ===
{chunk_tokens}

=== YOUR TASK ===
Examine the tokens above. Write ONE layout object that extracts all HEADER / SUMMARY
fields from pages {pages}.

Set page_scope to: {{"pages": {pages}}}
Include a "fields" section only (do NOT include "records").

Output ONLY the layout JSON object.
""").strip()


def build_generic_records_prompt(chunk_tokens: str, pages: list[int],
                                  chunk_index: int) -> str:
    return textwrap.dedent(f"""
You are an expert document extraction engineer writing ONE layout JSON object.

{SCHEMA_REMINDER}

=== DOCUMENT TOKENS (pages {pages}) ===
{chunk_tokens}

=== YOUR TASK ===
Examine the tokens above. Look for REPEATING BLOCK patterns.

If you find repeating blocks, write ONE layout object with a "records" section
using block_repeat.

Set page_scope to: {{"pages": {pages}}}
Do NOT include a top-level "fields" key.

If there are NO repeating blocks, output:
{{"name": "no_records_chunk_{chunk_index}", "page_scope": {{"pages": {pages}}}, "records": {{}}}}

Output ONLY the layout JSON object.
""").strip()


# ---------------------------------------------------------------------------
# PDF -> tokens conversion
# ---------------------------------------------------------------------------

def pdf_to_tokens(pdf_path: Path, out_dir: Path) -> Path | None:
    doc_stem = pdf_path.stem.replace(" ", "_").replace(".", "_")
    tokens_dir = out_dir / f"{doc_stem}_tokens"
    tokens_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = tokens_dir / "tokens.json"

    if tokens_path.exists():
        print(f"[tokens] Using cached tokens: {tokens_path}")
        return tokens_path

    print(f"[tokens] Converting PDF: {pdf_path} ...")
    result = subprocess.run(
        [sys.executable, str(NORMALIZE_PY), str(pdf_path), "--out_dir", str(tokens_dir)],
        capture_output=False, text=True,
    )
    if result.returncode != 0:
        print(f"ERROR: normalize_pdf.py failed (exit {result.returncode})", file=sys.stderr)
        return None
    if not tokens_path.exists():
        print(f"ERROR: tokens.json not found at {tokens_path}", file=sys.stderr)
        return None
    print(f"[tokens] Saved: {tokens_path}")
    return tokens_path


# ---------------------------------------------------------------------------
# Generate layout with verification loop
# ---------------------------------------------------------------------------

def generate_layout_with_verification(
    prompt: str,
    chunk_label: str,
    chunk_pages: list[int],
    tokens_obj: dict,
    tokens_path: Path,
    required_fields: list[str],
    save_dir: Path,
) -> dict | None:
    page_tokens = get_page_tokens(tokens_obj, chunk_pages)
    current_prompt = prompt
    layout = None

    for round_num in range(MAX_REPAIR_ROUNDS + 1):
        label = f"{chunk_label}_r{round_num}"
        print(f"    [LLM] Calling for {chunk_label} (round {round_num}) ...")

        try:
            raw = llm_call(current_prompt)
        except Exception as e:
            print(f"    [LLM] Call failed: {e}", file=sys.stderr)
            return None

        raw_path = save_dir / f"{label}_raw.txt"
        raw_path.write_text(raw, encoding="utf-8")

        try:
            layout = extract_json(raw)
        except Exception as e:
            print(f"    [LLM] JSON parse failed: {e}", file=sys.stderr)
            if round_num == MAX_REPAIR_ROUNDS:
                return None
            current_prompt = prompt
            continue

        if "page_scope" not in layout:
            layout["page_scope"] = {"pages": chunk_pages}
        if "name" not in layout:
            layout["name"] = chunk_label

        issues: list[str] = []

        s1 = check_anchor_words(layout, page_tokens)
        issues.extend(s1)

        s2 = check_and_fix_anchor_xrange(layout, page_tokens)
        if s2:
            print(f"    [S2] Auto-fixed x_ranges:")
            for msg in s2:
                print(f"    {msg}")

        s3 = check_and_fix_pick_direction(layout, page_tokens)
        if s3:
            print(f"    [S3] Auto-fixed pick directions:")
            for msg in s3:
                print(f"    {msg}")

        s4 = check_regex_dryrun(layout, page_tokens)
        issues.extend(s4)

        if issues:
            print(f"    [S1/S4] {len(issues)} static issue(s):")
            for msg in issues:
                print(f"    {msg}")

        null_fields: list[str] = []
        if required_fields:
            tmp_dir = save_dir / f"{label}_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            extracted = run_extract_on_layout(layout, tokens_path, tmp_dir)
            if extracted is not None:
                null_fields = find_null_required_fields(extracted, required_fields)
                non_null = len(required_fields) - len(null_fields)
                print(f"    [S5] Mini-extraction: "
                      f"{non_null}/{len(required_fields)} required fields "
                      f"(null: {null_fields})")
            else:
                print(f"    [S5] Mini-extraction: extract.py returned nothing")

        if not issues and not null_fields:
            print(f"    [OK] {chunk_label} passed all checks (round {round_num})")
            break

        if round_num == MAX_REPAIR_ROUNDS:
            print(f"    [WARN] {chunk_label}: still has issues after {round_num} repair(s) — using last layout")
            break

        evidence = ""
        if null_fields:
            evidence = gather_token_evidence(null_fields, layout, page_tokens)
        repair_issues = issues + (
            [f"  Strategy 5: fields returned null: {null_fields}"]
            if null_fields else []
        )
        current_prompt = build_repair_prompt(prompt, layout, evidence, repair_issues)
        repair_path = save_dir / f"{label}_repair_prompt.txt"
        repair_path.write_text(current_prompt, encoding="utf-8")

    return layout


# ---------------------------------------------------------------------------
# Compare to reference
# ---------------------------------------------------------------------------

def compare_to_reference(ref: dict, result: dict) -> str:
    sep = "=" * 72
    lines = [sep, "  COMPARISON vs result_grainger.json", sep]

    ref_fields = ref.get("fields", {}) or {}
    res_fields = result.get("fields", {}) or {}
    lines.append("\n1. HEADER FIELD VALUES")
    lines.append("-" * 72)
    lines.append(f"  {'Field':<30} {'Reference':>18}  {'Extracted':>18}  Match")
    lines.append("  " + "-" * 70)

    exact = 0
    for fname in sorted(ref_fields.keys()):
        ref_val = ref_fields.get(fname)
        res_val = res_fields.get(fname)
        ref_s = str(ref_val).strip() if ref_val is not None else "(empty)"
        if _is_empty(res_val):
            res_s = "MISSING"
            match = ""
        else:
            res_s = str(res_val).strip()
            match = "MATCH" if ref_s.lower() == res_s.lower() else "DIFF"
            if match == "MATCH":
                exact += 1
        lines.append(f"  {fname:<30} {ref_s:>18}  {res_s:>18}  {match}")

    lines.append("  " + "-" * 70)
    extracted_count = sum(1 for f in ref_fields if not _is_empty(res_fields.get(f)))
    lines.append(f"  Extracted: {extracted_count}/{len(ref_fields)}   Exact matches: {exact}/{len(ref_fields)}")

    ref_records = ref.get("records", []) or []
    res_records = result.get("records", []) or []

    def count_subtable(records, key):
        return sum(len(r.get(key, []) or []) for r in records)

    lines.append("\n\n2. RECORD / SUBTABLE COUNTS")
    lines.append("-" * 72)
    lines.append(f"  {'Item':<30} {'Reference':>10}  {'Extracted':>10}  Match")
    lines.append("  " + "-" * 55)

    def count_row(label, ref_n, res_n):
        m = "(match)" if ref_n == res_n else ""
        lines.append(f"  {label:<30} {ref_n:>10}  {res_n:>10}  {m}")

    count_row("Records (PO blocks)", len(ref_records), len(res_records))

    all_subtable_keys: set[str] = set()
    for r in ref_records + res_records:
        for k, v in r.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                all_subtable_keys.add(k)
    for key in sorted(all_subtable_keys):
        count_row(f"  {key} rows", count_subtable(ref_records, key),
                  count_subtable(res_records, key))

    lines.append("\n" + sep)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Field iteration helper
# ---------------------------------------------------------------------------

def _iter_fields(layout: dict):
    for k in layout.get("fields", {}):
        if not k.startswith("_"):
            yield k
    rec = layout.get("records", {})
    for k in rec.get("fields", {}):
        if not k.startswith("_"):
            yield k
    for sub in rec.get("subrecords", {}).values():
        for col in sub.get("columns", []):
            if not col.get("name", "").startswith("_"):
                yield col["name"]


# ---------------------------------------------------------------------------
# Null-field sub-layout generation
# ---------------------------------------------------------------------------

def build_null_field_prompt(
    field_name: str,
    evidence: str,
    chunk_pages: list[int],
) -> str:
    """Build an LLM prompt to generate a single-field layout for a still-null field."""
    return textwrap.dedent(f"""
You are extracting a single header field from a PDF document.

The field "{field_name}" was NOT extracted by the general header layout.
Below is token evidence showing what is present on page(s) {chunk_pages} near
likely anchor words for this field.

{evidence}

Using ONLY the token evidence above, generate a layout JSON that extracts
"{field_name}".  The layout must cover page(s) {chunk_pages}.

Rules:
- Use an anchor word that ACTUALLY APPEARS in the token evidence.
- If the value appears BELOW the anchor, use pick type "first_match_below_anchor".
- If the value appears to the RIGHT of the anchor, use pick type "rightmost" or "first_match_right".
- Set x_range and y_tolerance to match the exact token positions shown.
- If the anchor word contains dots or special characters (e.g. "AMOUNT........."),
  include those characters in the anchor words list.
- Set validate.regex to match the expected format (date MM/DD/YYYY, dollar amount, etc).

{SCHEMA_REMINDER}

Output ONLY the single layout JSON object. No markdown. No explanation.
""").strip()


def generate_null_field_sublayouts(
    null_fields: list[str],
    header_pages: list[int],
    tokens_obj: dict,
    tokens_path: Path,
    save_dir: Path,
    existing_layout: dict,
) -> list[dict]:
    """For each still-null required field, ask the LLM for a dedicated sub-layout."""
    page_tokens = get_page_tokens(tokens_obj, header_pages)
    sub_layouts: list[dict] = []

    for field_name in null_fields:
        print(f"\n  [NullFix] Generating sub-layout for null field: '{field_name}'")
        evidence = gather_token_evidence([field_name], existing_layout, page_tokens)

        prompt = build_null_field_prompt(field_name, evidence, header_pages)
        chunk_label = f"nullfix_{field_name}"
        prompt_path = save_dir / f"{chunk_label}_prompt.txt"
        prompt_path.write_text(prompt, encoding="utf-8")

        layout = generate_layout_with_verification(
            prompt=prompt,
            chunk_label=chunk_label,
            chunk_pages=header_pages,
            tokens_obj=tokens_obj,
            tokens_path=tokens_path,
            required_fields=[field_name],
            save_dir=save_dir,
        )

        if layout is not None:
            layout["name"] = f"nullfix_{field_name}"
            sub_layouts.append(layout)
            print(f"  [NullFix] Sub-layout generated for '{field_name}'")
        else:
            print(f"  [NullFix] WARNING: failed to generate sub-layout for '{field_name}'")

    return sub_layouts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Chunked pipeline + boundary-aware chunking + deduplication"
    )
    ap.add_argument("--record-chunk-size", type=int, default=10)
    ap.add_argument("--overlap", type=int, default=1,
                    help="Extra pages appended to each chunk to capture cross-boundary blocks")
    ap.add_argument("--block-anchor", nargs="+", default=None,
                    help="Anchor words that mark a block start (default: PURCHASE ORDER #:)")
    ap.add_argument("--skip-llm", action="store_true",
                    help="Reuse existing combined_plan.json")
    ap.add_argument("--tokens", default="",
                    help="Path to pre-built tokens.json")
    ap.add_argument("--pdf", default="",
                    help="Path to a PDF (will be tokenized automatically)")
    ap.add_argument("--ref-plan", default="",
                    help="Path to a reference plan JSON (optional)")
    ap.add_argument("--out-dir", default="",
                    help="Output directory")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    combined_plan_path = out_dir / "combined_plan.json"
    extraction_path    = out_dir / "extraction.json"

    print("=" * 72)
    print("  chunkedplusa.py  --  boundary-aware chunking + deduplication")
    print("=" * 72)

    # Locate / build tokens
    if args.tokens:
        tokens_path = Path(args.tokens)
    elif args.pdf:
        tokens_path = pdf_to_tokens(Path(args.pdf), out_dir)
        if tokens_path is None:
            return 1
    elif TOKENS_PATH.exists():
        tokens_path = TOKENS_PATH
    elif ALT_TOKENS.exists():
        tokens_path = ALT_TOKENS
    else:
        print("ERROR: Provide --pdf or --tokens.", file=sys.stderr)
        return 1

    print(f"Tokens: {tokens_path}")
    tokens_obj = load_tokens(tokens_path)
    pages_info = tokens_obj.get("pages", [])
    total_pages = len(pages_info)
    total_words = sum(len(p.get("words", [])) for p in pages_info)
    print(f"Document: {total_pages} pages, {total_words} words")

    # Load reference plan
    ref_plan_path = Path(args.ref_plan) if args.ref_plan else REF_PLAN
    if ref_plan_path.exists():
        field_cats, ref_records_json = load_ref_data(ref_plan_path)
        generic_mode = False
        print(f"Ref plan      : {ref_plan_path.name}")
        print(f"Header fields : {field_cats['header']}")
        print(f"Record fields : {field_cats['record']}")
    else:
        field_cats = {"header": [], "record": [], "subrecords": {}}
        ref_records_json = ""
        generic_mode = True
        print("Ref plan: none -- autonomous field discovery mode")

    # Calculate boundary-aware chunks
    block_anchor = args.block_anchor  # None = use default ["PURCHASE", "ORDER", "#:"]
    chunks = chunk_at_block_boundaries(
        tokens_obj,
        block_anchor=block_anchor,
        target_size=args.record_chunk_size,
        overlap=args.overlap,
    )
    print(f"\nBoundary-aware chunks ({len(chunks)} total, overlap={args.overlap}):")
    for i, chunk in enumerate(chunks):
        label = "header" if i == 0 else f"records-{i}"
        print(f"  Chunk {i} ({label}): pages {chunk}")

    doc_stem = tokens_path.parent.name.replace("_tokens", "") if tokens_path.name == "tokens.json" \
               else tokens_path.stem
    profile_id = f"{doc_stem}_chunkedplusa_v1"

    # Generate or load layouts
    if args.skip_llm:
        if not combined_plan_path.exists():
            print(f"ERROR: --skip-llm but {combined_plan_path} not found.", file=sys.stderr)
            return 1
        print(f"\nReusing: {combined_plan_path}")
        combined_plan = json.loads(combined_plan_path.read_text(encoding="utf-8"))
    else:
        print(f"\nGenerating {len(chunks)} layout(s) with verification ...")
        layouts = []
        for i, chunk_pages in enumerate(chunks):
            chunk_label = f"chunk_{i}_{'header' if i == 0 else 'records'}"
            print(f"\n  Chunk {i} ({chunk_label}) -- pages {chunk_pages}")

            if i == 0:
                chunk_tokens = format_chunk_tokens(
                    tokens_obj, chunk_pages,
                    max_rows_per_page=HEADER_CHUNK_MAX_ROWS, max_pages=1)
                if generic_mode:
                    prompt = build_generic_header_prompt(chunk_tokens, chunk_pages)
                    required = []
                else:
                    prompt = build_header_prompt(chunk_tokens, chunk_pages,
                                                  field_cats["header"])
                    required = field_cats["header"]
            else:
                chunk_tokens = format_chunk_tokens(
                    tokens_obj, chunk_pages,
                    max_rows_per_page=RECORD_CHUNK_ROWS_PAGE,
                    max_pages=RECORD_CHUNK_MAX_PAGES)
                if generic_mode:
                    prompt = build_generic_records_prompt(chunk_tokens, chunk_pages, i)
                else:
                    prompt = build_records_prompt(chunk_tokens, chunk_pages,
                                                   field_cats["record"],
                                                   field_cats["subrecords"],
                                                   ref_records_json, i)
                required = []

            prompt_path = out_dir / f"{chunk_label}_prompt.txt"
            prompt_path.write_text(prompt, encoding="utf-8")

            layout = generate_layout_with_verification(
                prompt=prompt,
                chunk_label=chunk_label,
                chunk_pages=chunk_pages,
                tokens_obj=tokens_obj,
                tokens_path=tokens_path,
                required_fields=required,
                save_dir=out_dir,
            )

            if layout is None:
                print(f"  WARNING: skipping chunk {i} (all rounds failed)")
                continue

            layouts.append(layout)
            field_count = sum(1 for _ in _iter_fields(layout))
            print(f"  Chunk {i} done -- layout '{layout.get('name')}' ({field_count} fields)")

        if not layouts:
            print("ERROR: No layouts generated.", file=sys.stderr)
            return 1

        # Null-field sub-layout generation:
        # After all regular chunks, run a mini-extraction with the header layout
        # to find which required header fields are still null, then auto-generate
        # a dedicated single-field sub-layout for each one.
        if not generic_mode and field_cats["header"] and layouts:
            header_layout = layouts[0]
            header_pages = chunks[0]
            tmp_header_dir = out_dir / "nullfix_tmp_check"
            tmp_header_dir.mkdir(parents=True, exist_ok=True)
            # Build a temporary plan with just the header layout to check null fields
            tmp_plan = {"profile_id": "nullfix_check", "layouts": [header_layout]}
            tmp_plan_path = tmp_header_dir / "plan.json"
            tmp_plan_path.write_text(json.dumps(tmp_plan, indent=2), encoding="utf-8")
            tmp_extraction_path = tmp_header_dir / "extraction.json"
            result_check = subprocess.run(
                [sys.executable, str(EXTRACT_PY),
                 "--plan", str(tmp_plan_path),
                 "--tokens", str(tokens_path),
                 "--out", str(tmp_extraction_path)],
                capture_output=True, text=True,
            )
            still_null: list[str] = []
            if tmp_extraction_path.exists():
                try:
                    tmp_extracted = json.loads(tmp_extraction_path.read_text(encoding="utf-8"))
                    still_null = find_null_required_fields(tmp_extracted, field_cats["header"])
                except Exception:
                    pass
            if still_null:
                print(f"\n  [NullFix] Header layout still missing: {still_null}")
                print(f"  [NullFix] Generating {len(still_null)} dedicated sub-layout(s) ...")
                sub_layouts = generate_null_field_sublayouts(
                    null_fields=still_null,
                    header_pages=header_pages,
                    tokens_obj=tokens_obj,
                    tokens_path=tokens_path,
                    save_dir=out_dir,
                    existing_layout=header_layout,
                )
                layouts.extend(sub_layouts)
                if sub_layouts:
                    print(f"  [NullFix] Added {len(sub_layouts)} sub-layout(s) to plan")
            else:
                print(f"\n  [NullFix] All required header fields extracted — no sub-layouts needed")

        combined_plan = {"profile_id": profile_id, "layouts": layouts}
        combined_plan_path.write_text(
            json.dumps(combined_plan, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nCombined plan saved: {combined_plan_path}")

    # Run extraction
    print(f"\nRunning extract.py ...")
    result = subprocess.run(
        [sys.executable, str(EXTRACT_PY),
         "--plan", str(combined_plan_path),
         "--tokens", str(tokens_path),
         "--out", str(extraction_path)],
        capture_output=False, text=True,
    )
    if result.returncode != 0:
        print(f"WARNING: extract.py exited with code {result.returncode}")

    if not extraction_path.exists():
        print("ERROR: extraction.json not produced.", file=sys.stderr)
        return 1

    with open(extraction_path, encoding="utf-8") as f:
        extracted = json.load(f)

    # Deduplicate records (overlap can produce the same PO block twice)
    records_before = len(extracted.get("records", []) or [])
    if records_before > 0:
        deduped = dedup_records(extracted.get("records", []))
        records_after = len(deduped)
        if records_after < records_before:
            print(f"Dedup: {records_before} -> {records_after} records "
                  f"({records_before - records_after} duplicate(s) removed)")
            extracted["records"] = deduped
            with open(extraction_path, "w", encoding="utf-8") as f:
                json.dump(extracted, f, ensure_ascii=False, indent=2)

    fields = extracted.get("fields", {}) or {}
    records = extracted.get("records", []) or []
    non_null = sum(1 for v in fields.values() if not _is_empty(v))
    print(f"Extraction: {non_null}/{len(fields)} header fields, {len(records)} records")

    # Compare to reference
    if not generic_mode and REF_RESULT.exists():
        print(f"\nComparing to {REF_RESULT.name} ...")
        with open(REF_RESULT, encoding="utf-8") as f:
            ref = json.load(f)
        comparison = compare_to_reference(ref, extracted)
        print(comparison)
        comp_path = out_dir / "comparison.txt"
        comp_path.write_text(comparison, encoding="utf-8")
        print(f"Comparison saved: {comp_path}")
    else:
        print("No reference result available -- skipping comparison.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
