#!/usr/bin/env python3
"""
statistics_agent/final_output/chunkedplus.py

Chunked extraction pipeline + 5-strategy verification loop that catches
header-extraction failures INSIDE the statistics agent:

  Strategy 1: Anchor word verbatim check
              Detect anchor words that don't appear exactly in the token list.
              Report the fuzzy-closest real token and include in re-prompt.

  Strategy 2: Anchor x_range coverage check
              Detect when the anchor.x_range clips the anchor token's bbox.
              Auto-widen the x_range to cover the full token.

  Strategy 3: Directional pick validation
              Scan nearby tokens to detect whether the value is to the RIGHT
              or BELOW the anchor. Suggest first_match_below_anchor when
              nothing is found to the right but tokens exist below.

  Strategy 4: Validate regex dry-run
              Test the validate.regex against candidate value tokens
              (including wrappers like parens, commas, dots).
              If nothing passes, suggest a looser regex or strip wrappers.

  Strategy 5: Mini-extraction test loop
              After generating each layout, run extract.py on the chunk.
              Identify null required fields and re-prompt the LLM with
              specific token evidence. Repeat up to MAX_REPAIR_ROUNDS times.

Usage:
    cd c:/Users/anees/Desktop/Final_pdf_planer
    python statistics_agent/final_output/chunkedplus.py
    python statistics_agent/final_output/chunkedplus.py --skip-llm
    python statistics_agent/final_output/chunkedplus.py --record-chunk-size 8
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
OUT_DIR    = Path(__file__).resolve().parent / "chunkedplus_results"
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

MAX_REPAIR_ROUNDS = 2   # Strategy 5: max re-prompt iterations per chunk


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
    """Return list of (word, [x1,y1,x2,y2], page_num) for the given pages."""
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
# Chunk size
# ---------------------------------------------------------------------------

def auto_chunk_pages(tokens_obj: dict, record_chunk_size: int) -> list[list[int]]:
    pages = [p.get("page") for p in tokens_obj.get("pages", []) if p.get("page")]
    if not pages:
        return []
    chunks = [[pages[0]]]
    rest = pages[1:]
    for i in range(0, len(rest), record_chunk_size):
        chunks.append(rest[i : i + record_chunk_size])
    return chunks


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
# ============================================================
#  VERIFICATION STRATEGIES
# ============================================================
# ---------------------------------------------------------------------------

def _iter_layout_field_specs(layout: dict):
    """Yield (field_name, spec_dict, location_hint) for all fields in a layout."""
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
    """Return the token most similar to `word` (case-insensitive prefix/substr match)."""
    wl = word.lower()
    # exact substring
    for t in token_words:
        if wl in t.lower() or t.lower() in wl:
            return t
    # prefix
    for t in token_words:
        if t.lower().startswith(wl[:4]) and len(wl) >= 4:
            return t
    return None


# -- Strategy 1: Anchor word verbatim check ----------------------------------

def check_anchor_words(layout: dict, page_tokens: list[tuple[str, list[int], int]]) -> list[str]:
    """
    Return list of issue strings for anchor words not found verbatim in page tokens.
    """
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


# -- Strategy 2: Anchor x_range coverage check & auto-fix --------------------

def check_and_fix_anchor_xrange(layout: dict,
                                 page_tokens: list[tuple[str, list[int], int]]) -> list[str]:
    """
    For each field anchor.x_range, verify that every matching token's bbox fits
    within the range. Auto-expand the range if not. Returns list of fix messages.
    """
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
                f"anchor x_range expanded {old} -> [{x1}, {x2}] to cover token bbox"
            )
    return fixes


# -- Strategy 3: Directional pick validation + auto-fix ----------------------

def check_and_fix_pick_direction(layout: dict,
                                  page_tokens: list[tuple[str, list[int], int]]) -> list[str]:
    """
    For each header field using first_match_right_of_anchor, check whether
    value tokens exist to the right. If not but date/number tokens exist below,
    AUTO-FIX the layout: switch pick.type to first_match_below_anchor and
    set pick.x_range to cover the below token's x position.
    Returns list of fix messages.
    """
    fixes = []
    Y_TOL = 10       # vertical tolerance for "same row"
    BELOW_MAX = 100  # max pixels below anchor to search

    # Patterns that look like field values (dates, numbers, amounts)
    VALUE_PAT = re.compile(
        r"^\d{2}/\d{2}/\d{4}$"          # date
        r"|^\d[\d,]*\.?\d*$"             # number/amount
        r"|^\(\d[\d,]*\.?\d*\)$"         # parens-wrapped number
        r"|^\$[\d,]+\.?\d*$"             # dollar amount
        r"|^[A-Z0-9]{4,}$"              # alphanumeric code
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

        # Find anchor token — use the rightmost anchor word's position
        anchor_matches = [
            (word, box) for word, box, _ in page_tokens if word in anchor_words
        ]
        if not anchor_matches:
            continue

        # Use the rightmost anchor word (end of the label phrase)
        anchor_matches.sort(key=lambda wb: wb[1][0])  # sort by x1
        _, anchor_box = anchor_matches[-1]
        ax1, ay1, ax2, ay2 = anchor_box
        anchor_y_center = (ay1 + ay2) // 2

        # Tokens to the RIGHT on the same row
        right_value_tokens = [
            (word, box) for word, box, _ in page_tokens
            if box[0] > ax2
            and abs((box[1] + box[3]) // 2 - anchor_y_center) <= max(y_tol, Y_TOL)
            and word not in anchor_words
            and VALUE_PAT.match(word)
        ]

        # Tokens BELOW the anchor (value-like)
        below_value_tokens = [
            (word, box) for word, box, _ in page_tokens
            if box[1] >= ay2
            and box[1] <= ay2 + BELOW_MAX
            and word not in anchor_words
            and VALUE_PAT.match(word)
        ]

        if not right_value_tokens and below_value_tokens:
            # Auto-fix: switch to first_match_below_anchor
            # Set pick.x_range to cover the below token(s) near the anchor's x
            anchor_x_center = (ax1 + ax2) // 2
            # Pick the below token closest in x to anchor
            below_value_tokens.sort(
                key=lambda wb: abs((wb[1][0] + wb[1][2]) // 2 - anchor_x_center)
            )
            best_word, best_box = below_value_tokens[0]
            new_x_range = [max(0, best_box[0] - 10), min(1000, best_box[2] + 10)]

            old_type = pick["type"]
            old_xr = pick.get("x_range", "?")
            pick["type"] = "first_match_below_anchor"
            pick["x_range"] = new_x_range
            pick.pop("y_tolerance", None)  # not needed for below picks

            fixes.append(
                f"  Strategy 3 [auto-fix] [{loc}] field '{fname}': "
                f"pick.type '{old_type}' -> 'first_match_below_anchor' "
                f"(no value tokens right of anchor; '{best_word}' found below at "
                f"x={best_box[0]}-{best_box[2]}). "
                f"pick.x_range {old_xr} -> {new_x_range}"
            )

    return fixes


# -- Strategy 4: Validate regex dry-run --------------------------------------

def check_regex_dryrun(layout: dict,
                        page_tokens: list[tuple[str, list[int], int]]) -> list[str]:
    """
    For each field with validate.regex, find candidate value tokens in the pick area
    near the anchor. Test the regex against raw token, stripped token, and
    token with common wrappers removed. Report if nothing matches.
    """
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

        # Locate anchor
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

        # Gather candidate tokens: right of anchor on same row OR directly below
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

        # Test regex against each candidate and variants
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
            # None of the candidates match at all
            sample = failing[:4]
            stripped = [re.sub(r"[^0-9A-Za-z/.-]", "", c) for c in sample]
            issues.append(
                f"  Strategy 4 [{loc}] field '{fname}': "
                f"regex '{regex_str}' matches NO nearby tokens. "
                f"Candidates found: {sample}. "
                f"Stripped versions: {stripped}. "
                f"Suggest: loosen regex or strip wrappers in the pick logic."
            )
        elif failing and passing:
            # Some pass, some fail — might be fine (value among passing)
            pass
    return issues


# ---------------------------------------------------------------------------
# ============================================================
#  STRATEGY 5: Mini-extraction test loop helpers
# ============================================================
# ---------------------------------------------------------------------------

def run_extract_on_layout(layout: dict, tokens_path: Path,
                           tmp_dir: Path) -> dict | None:
    """
    Wrap a single layout in a plan, run extract.py, return parsed result.
    """
    plan = {"profile_id": "chunkedplus_verify", "layouts": [layout]}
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
    """Return which required_fields are null/missing in extracted result."""
    fields = extracted.get("fields", {}) or {}
    return [f for f in required_fields if _is_empty(fields.get(f))]


def gather_token_evidence(null_fields: list[str], layout: dict,
                           page_tokens: list[tuple[str, list[int], int]]) -> str:
    """
    For each null field, find the anchor position and show nearby tokens
    as evidence for the re-prompt. Returns a formatted evidence string.
    """
    evidence_lines = [
        "The following required fields returned NULL. "
        "Here is the token evidence showing what is actually in the document near each anchor:"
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

        # Find anchor token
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
            # Anchor not found — show all tokens containing a fragment
            evidence_lines.append(
                f"    ANCHOR NOT FOUND in tokens. "
                f"Searching for fragments of {list(anchor_words)}:"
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
                f"    Anchor token found: '{anchor_word}'  "
                f"x={ax1}-{ax2}  y={ay1}-{ay2}"
            )
            evidence_lines.append(
                f"    Nearby tokens (within x+/-{CONTEXT_RADIUS_X}, y+/-{CONTEXT_RADIUS_Y}):"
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
    """Build a re-prompt that includes the original task, evidence, and issue list."""
    issue_block = "\n".join(issues) if issues else "  (none from static checks)"
    layout_json = json.dumps(layout, indent=2)[:3000]  # truncate if huge
    return textwrap.dedent(f"""
You previously generated a layout JSON that has problems. Please fix it.

=== STATIC VERIFICATION ISSUES (auto-detected) ===
{issue_block}

=== MINI-EXTRACTION EVIDENCE (values that returned null) ===
{evidence}

=== YOUR PREVIOUS LAYOUT (needs fixing) ===
{layout_json}

=== ORIGINAL TASK ===
{original_prompt}

Now output a corrected layout JSON that fixes all the issues above.
Use the token evidence to choose correct anchor words, x_ranges, pick types, and regexes.
Output ONLY the corrected layout JSON object. No markdown. No explanation.
""").strip()


# ---------------------------------------------------------------------------
# Prompt builders (same as chunked_pipeline.py)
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

- For each field, find the label token in the token list and set anchor.words + anchor.x_range.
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

=== REFERENCE RECORDS STRUCTURE (adapt x_ranges to match this document's tokens) ===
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


# ---------------------------------------------------------------------------
# Generic prompts (no reference plan — LLM discovers fields autonomously)
# ---------------------------------------------------------------------------

def build_generic_header_prompt(chunk_tokens: str, pages: list[int]) -> str:
    return textwrap.dedent(f"""
You are an expert document extraction engineer writing ONE layout JSON object.

{SCHEMA_REMINDER}

=== DOCUMENT TOKENS (pages {pages}) ===
{chunk_tokens}

=== YOUR TASK ===
Examine the tokens above carefully. Write ONE layout object that extracts all
HEADER / SUMMARY fields from pages {pages}.

A header field is a labelled value that appears once per document — things like:
dates, totals, invoice numbers, account numbers, bill-to addresses, due amounts, etc.

Set page_scope to: {{"pages": {pages}}}
Include a "fields" section only (do NOT include "records").

For every label-value pair you find:
- Use a snake_case field name (e.g. invoice_date, total_amount, account_number).
- Set anchor.words to the exact label token(s) from the token list.
- Set pick.x_range / pick.type to capture only the value.
- Add validate.regex wherever the format is predictable (dates, amounts, codes).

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
Examine the tokens above carefully. Look for REPEATING BLOCK patterns —
sections that start with a consistent header phrase and repeat multiple times
(e.g. "ORDER #:", "INVOICE:", "PO NUMBER:", "SHIPMENT:", etc.).

If you find repeating blocks, write ONE layout object with a "records" section
using block_repeat. Identify:
  - block_start: the anchor phrase that opens each block
  - block_end: the anchor phrase that closes each block
  - records.fields: any per-block scalar values (use collect_all: true)
  - records.subrecords: any tabular sub-sections within each block (use spatial_table_repeat)

Set page_scope to: {{"pages": {pages}}}
Do NOT include a top-level "fields" key — only "name", "page_scope", and "records".

If there are NO repeating blocks on these pages, output a minimal layout:
{{"name": "no_records_chunk_{chunk_index}", "page_scope": {{"pages": {pages}}}, "records": {{}}}}

Output ONLY the layout JSON object.
""").strip()


# ---------------------------------------------------------------------------
# PDF -> tokens conversion
# ---------------------------------------------------------------------------

def pdf_to_tokens(pdf_path: Path, out_dir: Path) -> Path | None:
    """Run normalize_pdf.py on pdf_path, return path to tokens.json."""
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
    required_fields: list[str],   # header fields expected (empty for records chunks)
    save_dir: Path,
) -> dict | None:
    """
    Generate a layout via LLM, apply strategies 1-4 (static), then strategy 5
    (mini-extraction loop). Re-prompt up to MAX_REPAIR_ROUNDS times.
    """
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
            current_prompt = prompt  # retry original prompt
            continue

        # Ensure page_scope
        if "page_scope" not in layout:
            layout["page_scope"] = {"pages": chunk_pages}
        if "name" not in layout:
            layout["name"] = chunk_label

        # ---- Strategies 1, 2, 3, 4 (static) --------------------------------
        issues: list[str] = []

        s1 = check_anchor_words(layout, page_tokens)
        issues.extend(s1)

        s2 = check_and_fix_anchor_xrange(layout, page_tokens)  # mutates layout
        if s2:
            print(f"    [S2] Auto-fixed x_ranges:")
            for msg in s2:
                print(f"    {msg}")

        s3 = check_and_fix_pick_direction(layout, page_tokens)  # mutates layout
        if s3:
            print(f"    [S3] Auto-fixed pick directions:")
            for msg in s3:
                print(f"    {msg}")

        s4 = check_regex_dryrun(layout, page_tokens)
        issues.extend(s4)

        if issues:
            print(f"    [S1/S4] {len(issues)} static issue(s) found:")
            for msg in issues:
                print(f"    {msg}")

        # ---- Strategy 5 (mini-extraction) -----------------------------------
        null_fields: list[str] = []
        if required_fields:
            tmp_dir = save_dir / f"{label}_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            extracted = run_extract_on_layout(layout, tokens_path, tmp_dir)
            if extracted is not None:
                null_fields = find_null_required_fields(extracted, required_fields)
                non_null = len(required_fields) - len(null_fields)
                print(f"    [S5] Mini-extraction: "
                      f"{non_null}/{len(required_fields)} required fields extracted "
                      f"(null: {null_fields})")
            else:
                print(f"    [S5] Mini-extraction: extract.py returned nothing")

        # If no issues and no nulls, we're done
        if not issues and not null_fields:
            print(f"    [OK] {chunk_label} passed all checks (round {round_num})")
            break

        if round_num == MAX_REPAIR_ROUNDS:
            print(f"    [WARN] {chunk_label}: still has issues after {round_num} repair(s) — using last layout")
            break

        # Build repair prompt
        evidence = ""
        if null_fields:
            evidence = gather_token_evidence(null_fields, layout, page_tokens)
        repair_issues = issues + (
            [f"  Strategy 5: fields returned null after extraction: {null_fields}"]
            if null_fields else []
        )
        current_prompt = build_repair_prompt(prompt, layout, evidence, repair_issues)
        repair_path = save_dir / f"{label}_repair_prompt.txt"
        repair_path.write_text(current_prompt, encoding="utf-8")
        print(f"    [REPAIR] Repair prompt saved -> {repair_path.name}")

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

    ref_rec_fields: set[str] = set()
    for r in ref_records:
        for k, v in r.items():
            if not isinstance(v, (list, dict)):
                ref_rec_fields.add(k)

    if ref_rec_fields:
        lines.append("\n\n3. RECORD FIELD PRESENCE")
        lines.append("-" * 72)
        res_rec_fields: set[str] = set()
        for r in res_records:
            for k, v in r.items():
                if not isinstance(v, (list, dict)):
                    res_rec_fields.add(k)
        for fname in sorted(ref_rec_fields):
            present = "YES" if fname in res_rec_fields else "NO"
            lines.append(f"  {fname:<35}  in ref: YES   extracted: {present}")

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
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Chunked pipeline + verification")
    ap.add_argument("--record-chunk-size", type=int, default=10)
    ap.add_argument("--skip-llm", action="store_true",
                    help="Reuse existing combined_plan.json")
    ap.add_argument("--tokens", default="",
                    help="Path to pre-built tokens.json")
    ap.add_argument("--pdf", default="",
                    help="Path to a PDF (will be tokenized automatically)")
    ap.add_argument("--ref-plan", default="",
                    help="Path to a reference plan JSON (optional). "
                         "If omitted, LLM discovers fields autonomously.")
    ap.add_argument("--out-dir", default="",
                    help="Output directory (default: chunkedplus_results next to this script)")
    args = ap.parse_args()

    # Allow overriding output directory (needed when processing different PDFs)
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    combined_plan_path = out_dir / "combined_plan.json"
    extraction_path    = out_dir / "extraction.json"

    print("=" * 72)
    print("  chunkedplus.py  --  chunked pipeline + 5-strategy verification")
    print("=" * 72)

    # -- Locate / build tokens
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

    # -- Load reference plan (optional)
    ref_plan_path = Path(args.ref_plan) if args.ref_plan else REF_PLAN
    if ref_plan_path.exists():
        field_cats, ref_records_json = load_ref_data(ref_plan_path)
        generic_mode = False
        print(f"Ref plan      : {ref_plan_path.name}")
        print(f"Header fields : {field_cats['header']}")
        print(f"Record fields : {field_cats['record']}")
        print(f"Ref records   : {len(ref_records_json)} chars")
    else:
        field_cats = {"header": [], "record": [], "subrecords": {}}
        ref_records_json = ""
        generic_mode = True
        print("Ref plan      : none -- autonomous field discovery mode")

    # -- Calculate chunks
    chunks = auto_chunk_pages(tokens_obj, args.record_chunk_size)
    print(f"\nChunks ({len(chunks)} total):")
    for i, chunk in enumerate(chunks):
        label = "header" if i == 0 else f"records-{i}"
        print(f"  Chunk {i} ({label}): pages {chunk}")

    # Derive a profile id from the document
    doc_stem = tokens_path.parent.name.replace("_tokens", "") if tokens_path.name == "tokens.json" \
               else tokens_path.stem
    profile_id = f"{doc_stem}_chunkedplus_v1"

    # -- Generate or load layouts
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

        combined_plan = {"profile_id": profile_id, "layouts": layouts}
        combined_plan_path.write_text(
            json.dumps(combined_plan, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nCombined plan saved: {combined_plan_path}")
        print(f"  {len(layouts)} layouts, pages: "
              f"{[c.get('page_scope', {}).get('pages', []) for c in layouts]}")

    # -- Run extraction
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

    fields = extracted.get("fields", {}) or {}
    records = extracted.get("records", []) or []
    non_null = sum(1 for v in fields.values() if not _is_empty(v))
    print(f"Extraction: {non_null}/{len(fields)} header fields, {len(records)} records")

    # -- Compare (only when a reference result exists alongside the ref plan)
    ref_result_path = ref_plan_path.parent.parent / "result_grainger.json" \
                      if not generic_mode else Path("")
    if not generic_mode and REF_RESULT.exists():
        ref_result_path = REF_RESULT

    if ref_result_path.exists():
        print(f"\nComparing to {ref_result_path.name} ...")
        with open(ref_result_path, encoding="utf-8") as f:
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
