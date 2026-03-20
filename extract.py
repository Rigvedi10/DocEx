"""
Generic Plan-Driven Document Extractor
======================================
Reads a plan.json and tokens.json, extracts fields using only the primitives
defined in the plan. Zero document-specific logic here.

All document knowledge (anchors, column ranges, regexes, table structure)
lives entirely in the plan JSON.

Compatible with orchestrator patches:
- region_hint
- anchor_words
- y_tolerance
- pick.direction / same_line / max_dx / max_dy

Usage:
    python extract.py --plan plan.json --tokens tokens.json [--out result.json]
"""

import json
import re
import argparse
from copy import deepcopy
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


class Word:
    """A single word with its bounding box."""

    def __init__(
        self, text: str, x1: float, y1: float, x2: float, y2: float, page: int
    ):
        self.text = text
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.page = page
        self.cx = (x1 + x2) / 2
        self.cy = (y1 + y2) / 2

    def overlaps_x(self, x1: float, x2: float) -> bool:
        return self.x1 < x2 and self.x2 > x1

    def same_row(self, other: "Word", tol: float = 5.0) -> bool:
        return abs(self.cy - other.cy) <= tol or (
            self.y1 < other.y2 and self.y2 > other.y1
        )

    def __repr__(self):
        return f"Word({self.text!r} x={self.x1:.0f}-{self.x2:.0f} y={self.y1:.0f}-{self.y2:.0f} p{self.page})"


class Row:
    """A group of words on the same visual row, sorted left-to-right."""

    def __init__(self, words: list[Word]):
        self.words = sorted(words, key=lambda w: w.x1)
        self.y1 = min(w.y1 for w in words)
        self.y2 = max(w.y2 for w in words)
        self.cy = (self.y1 + self.y2) / 2
        self.page = words[0].page

    def words_in_x(self, x1: float, x2: float) -> list[Word]:
        return [w for w in self.words if w.overlaps_x(x1, x2)]

    def contains_words(self, target_words: list[str]) -> bool:
        texts = [w.text for w in self.words]
        return all(t in texts for t in target_words)

    def __repr__(self):
        return f"Row(y={self.y1:.0f} words={[w.text for w in self.words]})"


# ---------------------------------------------------------------------------
# Token loading and preprocessing
# ---------------------------------------------------------------------------


def load_tokens(tokens_path: str) -> list[Word]:
    """
    Load tokens into a flat list of Word objects.

    Supports:
    A) {"pages":[{"words":[...], "boxes":[...]}]}
    B) [{"id":..,"text":"..","page":1,"bbox":[x1,y1,x2,y2]}, ...]
    """
    with open(tokens_path, encoding="utf-8") as f:
        data = json.load(f)

    all_words: list[Word] = []

    # Case A: {"pages":[...]}
    if isinstance(data, dict) and isinstance(data.get("pages"), list):
        pages = data.get("pages", [])
        for page_idx, page in enumerate(pages, start=1):
            words = page.get("words", [])
            boxes = page.get("boxes", [])
            image_w = page.get("width", None) or page.get("image_w", None)

            for word, box in zip(words, boxes):
                if not isinstance(box, list) or len(box) != 4:
                    continue
                x1, y1, x2, y2 = box
                w = Word(str(word), x1, y1, x2, y2, page_idx)
                w._image_w = image_w
                all_words.append(w)
        return all_words

    # Case B: flat token list
    if isinstance(data, list):
        for idx, tok in enumerate(data):
            if not isinstance(tok, dict):
                continue
            text = str(tok.get("text", "")).strip()
            page = int(tok.get("page", 1))
            box = tok.get("bbox") or tok.get("box")
            if not isinstance(box, list) or len(box) != 4:
                continue
            x1, y1, x2, y2 = box
            w = Word(text, x1, y1, x2, y2, page)
            w._image_w = tok.get("width", None) or tok.get("image_w", None)
            all_words.append(w)
        return all_words

    raise ValueError(
        "Unsupported tokens format. Expected either {'pages':[...]} or flat token list."
    )


def group_into_rows(words: list[Word], tol: float = 5.0) -> list[Row]:
    if not words:
        return []

    sorted_words = sorted(words, key=lambda w: w.cy)
    groups: list[list[Word]] = []

    for word in sorted_words:
        placed = False
        for group in groups:
            group_y1 = min(w.y1 for w in group)
            group_y2 = max(w.y2 for w in group)
            if word.y1 < group_y2 + tol and word.y2 > group_y1 - tol:
                group.append(word)
                placed = True
                break
        if not placed:
            groups.append([word])

    rows = [Row(g) for g in groups]
    rows.sort(key=lambda r: r.cy)
    return rows


def normalize_coords(words: list[Word], reference_w: Optional[float]) -> list[Word]:
    if reference_w is None:
        return words

    actual_w = None
    for w in words:
        if hasattr(w, "_image_w") and w._image_w:
            actual_w = w._image_w
            break

    if actual_w is None or abs(actual_w - reference_w) < 5:
        return words

    scale = reference_w / actual_w
    scaled = []
    for w in words:
        nw = Word(
            w.text, w.x1 * scale, w.y1 * scale, w.x2 * scale, w.y2 * scale, w.page
        )
        if hasattr(w, "_image_w"):
            nw._image_w = reference_w
        scaled.append(nw)
    return scaled


def filter_pages(words: list[Word], page_scope) -> list[Word]:
    """
    page_scope can be:
      [1]
      [1, 3]
      "2.."
      "1..3"
      None
    """
    if page_scope is None:
        return words

    if isinstance(page_scope, list):
        pages = set(page_scope)
        return [w for w in words if w.page in pages]

    if isinstance(page_scope, str):
        if page_scope.endswith(".."):
            start = int(page_scope[:-2])
            return [w for w in words if w.page >= start]
        if ".." in page_scope:
            start, end = page_scope.split("..")
            return [w for w in words if int(start) <= w.page <= int(end)]

    return words


def filter_words_by_region_hint(
    words: list[Word], region_hint: Optional[dict]
) -> list[Word]:
    """
    Best-effort region filter for orchestrator compatibility.
    Applies pages/x_range/y_range if present.
    """
    if not isinstance(region_hint, dict):
        return words

    pages = region_hint.get("pages")
    x_range = region_hint.get("x_range")
    y_range = region_hint.get("y_range")

    filtered = words

    if isinstance(pages, list) and pages:
        page_set = set(int(p) for p in pages)
        filtered = [w for w in filtered if w.page in page_set]

    if isinstance(x_range, list) and len(x_range) == 2:
        x1, x2 = x_range
        filtered = [w for w in filtered if w.overlaps_x(x1, x2)]

    if isinstance(y_range, list) and len(y_range) == 2:
        y1, y2 = y_range
        filtered = [w for w in filtered if y1 <= w.cy <= y2]

    return filtered


# ---------------------------------------------------------------------------
# Compatibility helpers
# ---------------------------------------------------------------------------


def make_effective_field_spec(field_spec: dict) -> dict:
    """
    Convert orchestrator patch-style keys into this extractor's native shape
    without breaking the original plan.
    """
    fs = deepcopy(field_spec)

    region_hint = fs.get("region_hint")
    anchor_words = fs.get("anchor_words")
    top_y_tol = fs.get("y_tolerance")

    # If orchestrator patched only anchor_words and no anchor exists, create one.
    if not fs.get("anchor") and isinstance(anchor_words, list) and anchor_words:
        fs["anchor"] = {
            "words": anchor_words,
            "any_y": False,
        }

    # Merge anchor_words into existing anchor if helpful.
    if isinstance(fs.get("anchor"), dict):
        if (
            isinstance(anchor_words, list)
            and anchor_words
            and not fs["anchor"].get("words")
        ):
            fs["anchor"]["words"] = anchor_words

        # region_hint.x_range can act as anchor search band if anchor has no x_range
        if isinstance(region_hint, dict):
            if (
                isinstance(region_hint.get("x_range"), list)
                and len(region_hint["x_range"]) == 2
                and fs["anchor"].get("x_range") is None
            ):
                fs["anchor"]["x_range"] = region_hint["x_range"]

        if top_y_tol is not None and fs["anchor"].get("y_tolerance") is None:
            fs["anchor"]["y_tolerance"] = top_y_tol

    # Ensure pick exists
    if fs.get("pick") is None:
        fs["pick"] = {}
    if not isinstance(fs["pick"], dict):
        fs["pick"] = {}

    pick = fs["pick"]

    # Map orchestrator patch format -> native type
    if pick.get("type") is None:
        direction = pick.get("direction")
        if direction == "right":
            pick["type"] = "first_match_right_of_anchor"
        elif direction == "below":
            pick["type"] = "first_match_below_anchor"
        elif direction == "same_line":
            pick["type"] = "first_match_right_of_anchor"
        elif direction == "nearest":
            # best-effort fallback
            pick["type"] = "first_match_right_of_anchor"

    # Propagate top-level y_tolerance into pick
    if top_y_tol is not None and pick.get("y_tolerance") is None:
        pick["y_tolerance"] = top_y_tol

    # If region_hint has x_range and pick has no x_range, reuse it
    if isinstance(region_hint, dict):
        if (
            isinstance(region_hint.get("x_range"), list)
            and len(region_hint["x_range"]) == 2
            and pick.get("x_range") is None
        ):
            pick["x_range"] = region_hint["x_range"]

    return fs


# ---------------------------------------------------------------------------
# Anchor resolution
# ---------------------------------------------------------------------------


def resolve_anchor(
    anchor_spec: dict,
    words: list[Word],
    rows: list[Row],
    search_after: Optional[Word] = None,
) -> Optional[Word]:
    """
    Find the anchor in the word list and return the LAST word in the sequence.
    """
    target = anchor_spec.get("words", [])
    x_range = anchor_spec.get("x_range", None)
    any_y = anchor_spec.get("any_y", False)
    tol = anchor_spec.get("y_tolerance", 5.0)

    if not target:
        return None

    candidates = words
    if x_range:
        candidates = [w for w in words if w.overlaps_x(x_range[0], x_range[1])]
    if search_after:
        candidates = [
            w
            for w in candidates
            if w.page > search_after.page
            or (w.page == search_after.page and w.cy > search_after.cy)
        ]

    first_token = target[0]
    for i, w in enumerate(words):
        if w.text != first_token:
            continue
        if x_range and not w.overlaps_x(x_range[0], x_range[1]):
            continue
        if search_after:
            if w.page < search_after.page:
                continue
            if w.page == search_after.page and w.cy <= search_after.cy:
                continue

        matched = [w]
        pos_in_words = words.index(w) if w in words else -1

        success = True
        last_matched = w
        for token in target[1:]:
            found = None
            search_from = (
                words[pos_in_words + 1 : pos_in_words + 30] if pos_in_words >= 0 else []
            )
            for nw in search_from:
                if nw.text != token:
                    continue
                if x_range and not nw.overlaps_x(x_range[0], x_range[1]):
                    continue
                if not any_y and not last_matched.same_row(nw, tol):
                    continue
                found = nw
                pos_in_words = words.index(nw)
                break
            if found is None:
                success = False
                break
            matched.append(found)
            last_matched = found

        if success:
            return matched[-1]

    return None


def find_all_anchors(anchor_spec: dict, words: list[Word]) -> list[Word]:
    results = []
    search_after = None
    while True:
        match = resolve_anchor(anchor_spec, words, [], search_after=search_after)
        if match is None:
            break
        results.append(match)
        search_after = match
    return results


# ---------------------------------------------------------------------------
# Pick primitives
# ---------------------------------------------------------------------------


def pick_first_match_right_of_anchor(
    anchor_word: Word, words: list[Word], spec: dict
) -> Optional[str]:
    y_tol = spec.get("y_tolerance", 5.0)
    x_range = spec.get("x_range", None)
    max_words = spec.get("max_words_right", 50)
    max_dx = spec.get("max_dx", None)
    max_dy = spec.get("max_dy", None)
    same_line_required = spec.get("same_line", True)
    pattern = spec.get("validate", {}).get("regex", None)

    candidates = []
    for w in words:
        if w.page != anchor_word.page:
            continue
        if w.x1 < anchor_word.x2 - 2:
            continue
        if same_line_required and not anchor_word.same_row(w, y_tol):
            continue
        if max_dx is not None and (w.x1 - anchor_word.x2) > max_dx:
            continue
        if max_dy is not None and abs(w.cy - anchor_word.cy) > max_dy:
            continue
        candidates.append(w)

    if x_range:
        candidates = [w for w in candidates if w.overlaps_x(x_range[0], x_range[1])]

    candidates.sort(key=lambda w: w.x1)

    for w in candidates[:max_words]:
        if pattern is None or re.match(pattern, w.text):
            return w.text

    return None


def pick_first_match_below_anchor(
    anchor_word: Word, words: list[Word], rows: list[Row], spec: dict
) -> Optional[str]:
    x_range = spec.get("x_range", [0, 99999])
    max_rows = spec.get("max_rows_below", 5)
    max_dy = spec.get("max_dy", None)
    pattern = spec.get("validate", {}).get("regex", None)

    anchor_rows_below = [
        r
        for r in rows
        if (
            r.page > anchor_word.page
            or (r.page == anchor_word.page and r.y1 > anchor_word.y2 - 2)
        )
    ]
    anchor_rows_below.sort(key=lambda r: (r.page, r.cy))

    for row in anchor_rows_below[:max_rows]:
        if max_dy is not None and row.y1 - anchor_word.y2 > max_dy:
            break
        for w in row.words_in_x(x_range[0], x_range[1]):
            if pattern is None or re.match(pattern, w.text):
                return w.text

    return None


def pick_collect_same_row_right_matching(
    anchor_word: Word, words: list[Word], spec: dict
) -> list[str]:
    y_tol = spec.get("y_tolerance", 5.0)
    word_regex = spec.get("word_regex", ".*")
    strip_prefix = spec.get("strip_prefix", None)
    max_words = spec.get("max_words", 20)
    max_dx = spec.get("max_dx", None)

    candidates = []
    for w in words:
        if w.page != anchor_word.page:
            continue
        if w.x1 < anchor_word.x2 - 2:
            continue
        if not anchor_word.same_row(w, y_tol):
            continue
        if max_dx is not None and (w.x1 - anchor_word.x2) > max_dx:
            continue
        candidates.append(w)

    candidates.sort(key=lambda w: w.x1)

    results = []
    for w in candidates[:max_words]:
        if re.match(word_regex, w.text):
            val = w.text
            if strip_prefix and val.startswith(strip_prefix):
                val = val[len(strip_prefix) :]
            results.append(val)
        else:
            break

    return results


def pick_collect_same_row_until_word(
    anchor_word: Word, words: list[Word], spec: dict
) -> str:
    y_tol = spec.get("y_tolerance", 5.0)
    stop_words = set(spec.get("stop_words", []))
    max_words = spec.get("max_words", 20)
    join = spec.get("join", " ")
    max_dx = spec.get("max_dx", None)

    candidates = []
    for w in words:
        if w.page != anchor_word.page:
            continue
        if w.x1 < anchor_word.x2 - 2:
            continue
        if not anchor_word.same_row(w, y_tol):
            continue
        if max_dx is not None and (w.x1 - anchor_word.x2) > max_dx:
            continue
        candidates.append(w)

    candidates.sort(key=lambda w: w.x1)

    result = []
    for w in candidates[:max_words]:
        if w.text in stop_words:
            break
        result.append(w.text)

    return join.join(result).strip()


def pick_collect_until_anchor_word(
    anchor_word: Word, words: list[Word], spec: dict
) -> str:
    stop_words = set(spec.get("stop_words", []))
    max_rows = spec.get("max_rows", 5)
    join = spec.get("join", " ")

    after = [
        w
        for w in words
        if w.page == anchor_word.page
        and w.x1 > anchor_word.x2 - 2
        and w.cy >= anchor_word.cy
    ]
    after.sort(key=lambda w: (w.cy, w.x1))

    result = []
    row_count = 0
    last_cy = anchor_word.cy

    for w in after[:50]:
        if abs(w.cy - last_cy) > 10:
            row_count += 1
            last_cy = w.cy
        if row_count > max_rows:
            break
        if w.text in stop_words:
            break
        result.append(w.text)

    return join.join(result).strip()


def pick_first_match_left_of_anchor(
    anchor_word: Word, words: list[Word], spec: dict
) -> Optional[str]:
    y_tol = spec.get("y_tolerance", 5.0)
    x_range = spec.get("x_range", None)
    max_words = spec.get("max_words_left", 50)
    max_dx = spec.get("max_dx", None)
    max_dy = spec.get("max_dy", None)
    pattern = spec.get("validate", {}).get("regex", None)

    candidates = []
    for w in words:
        if w.page != anchor_word.page:
            continue
        if w.x2 > anchor_word.x1 + 2:
            continue
        if not anchor_word.same_row(w, y_tol):
            continue
        if max_dx is not None and (anchor_word.x1 - w.x2) > max_dx:
            continue
        if max_dy is not None and abs(w.cy - anchor_word.cy) > max_dy:
            continue
        candidates.append(w)

    if x_range:
        candidates = [w for w in candidates if w.overlaps_x(x_range[0], x_range[1])]

    candidates.sort(key=lambda w: w.x2, reverse=True)

    for w in candidates[:max_words]:
        if pattern is None or re.match(pattern, w.text):
            return w.text

    return None


def dispatch_pick(
    anchor_word: Word, words: list[Word], rows: list[Row], pick_spec: dict
) -> Any:
    ptype = pick_spec.get("type")

    if ptype == "first_match_right_of_anchor":
        return pick_first_match_right_of_anchor(anchor_word, words, pick_spec)

    elif ptype == "first_match_below_anchor":
        return pick_first_match_below_anchor(anchor_word, words, rows, pick_spec)

    elif ptype == "collect_same_row_right_matching":
        return pick_collect_same_row_right_matching(anchor_word, words, pick_spec)

    elif ptype == "collect_same_row_until_word":
        return pick_collect_same_row_until_word(anchor_word, words, pick_spec)

    elif ptype == "collect_until_anchor_word":
        return pick_collect_until_anchor_word(anchor_word, words, pick_spec)

    elif ptype == "first_match_left_of_anchor":
        return pick_first_match_left_of_anchor(anchor_word, words, pick_spec)

    else:
        raise ValueError(f"Unknown pick type: {ptype!r}")


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------


def extract_field(
    field_spec: dict,
    words: list[Word],
    rows: list[Row],
    search_after: Optional[Word] = None,
) -> Any:
    """
    Extract a field using anchor + pick spec.

    Compatible with orchestrator patches by first converting patched keys into
    native anchor/pick keys.
    """
    fs = make_effective_field_spec(field_spec)

    # Apply region_hint as a search scope for this field, best-effort
    scoped_words = filter_words_by_region_hint(words, fs.get("region_hint"))
    scoped_rows = group_into_rows(scoped_words) if scoped_words is not words else rows

    anchor_spec = fs.get("anchor")
    pick_spec = deepcopy(fs.get("pick") or {})

    if "validate" not in pick_spec and fs.get("validate"):
        pick_spec["validate"] = fs["validate"]

    collect_all = fs.get("collect_all", False)

    if not anchor_spec or not pick_spec:
        return None

    if collect_all:
        results = []
        cursor = search_after
        while True:
            anchor_word = resolve_anchor(
                anchor_spec, scoped_words, scoped_rows, search_after=cursor
            )
            if anchor_word is None:
                break
            val = dispatch_pick(anchor_word, scoped_words, scoped_rows, pick_spec)
            if val is not None:
                results.append(val)
            cursor = anchor_word
        return results if results else None
    else:
        anchor_word = resolve_anchor(
            anchor_spec, scoped_words, scoped_rows, search_after=search_after
        )
        if anchor_word is None:
            return None
        return dispatch_pick(anchor_word, scoped_words, scoped_rows, pick_spec)


# ---------------------------------------------------------------------------
# Spatial table extraction
# ---------------------------------------------------------------------------


def extract_spatial_table(
    table_spec: dict, words: list[Word], rows: list[Row], scope_words: list[Word]
) -> list[dict]:
    header_anchor_spec = table_spec.get("header_anchor", {})
    columns = table_spec.get("columns", [])
    data_cfg = table_spec.get("data_rows_below_header", {})
    max_rows = data_cfg.get("max_rows", 20)
    stop_spec = data_cfg.get("stop_when_row_contains", None)
    skip_spec = data_cfg.get("skip_row_when_x0_matches", None)

    scope_rows = group_into_rows(scope_words, tol=1.0)

    header_anchors = find_all_anchors(header_anchor_spec, scope_words)
    if not header_anchors:
        return []

    all_records = []

    for header_anchor in header_anchors:
        below = [
            r
            for r in scope_rows
            if r.page > header_anchor.page
            or (r.page == header_anchor.page and r.y1 > header_anchor.y2)
        ]
        below.sort(key=lambda r: (r.page, r.cy))

        rows_read = 0
        for row in below:
            if rows_read >= max_rows:
                break

            if stop_spec:
                sw = stop_spec.get("words", [])
                xr = stop_spec.get("x_range", [0, 99999])
                row_in_x = row.words_in_x(xr[0], xr[1])
                if all(t in [w.text for w in row_in_x] for t in sw):
                    break

            if skip_spec:
                xr = skip_spec.get("x_range", [0, 100])
                pattern = skip_spec.get("word_regex", "^$")
                first_in_x = row.words_in_x(xr[0], xr[1])
                if first_in_x and re.match(pattern, first_in_x[0].text):
                    continue

            record = {}
            for col in columns:
                col_name = col["name"]
                col_x = col.get("x_range", [0, 99999])
                col_type = col.get("type", "single")
                col_pattern = col.get("validate", {}).get("regex", None)

                col_words = row.words_in_x(col_x[0], col_x[1])

                if col_type == "join_all_in_range":
                    val = " ".join(w.text for w in col_words).strip() or None
                else:
                    val = None
                    for w in col_words:
                        if col_pattern is None or re.match(col_pattern, w.text):
                            val = w.text
                            break

                record[col_name] = val

            min_non_null = data_cfg.get("min_non_null_cols", 1)
            non_null_count = sum(1 for v in record.values() if v is not None)

            if non_null_count >= min_non_null:
                all_records.append(record)
                rows_read += 1

    return all_records


# ---------------------------------------------------------------------------
# Block repeat extraction
# ---------------------------------------------------------------------------


def extract_block_repeat(
    records_spec: dict, words: list[Word], rows: list[Row]
) -> list[dict]:
    start_spec = records_spec.get("block_start", {})
    end_spec = records_spec.get("block_end", {})
    subrecords_spec = records_spec.get("subrecords", {})
    fields_spec = records_spec.get("fields", {})
    po_total_fields = records_spec.get("po_total_fields", {})

    start_anchor_spec = {
        "words": start_spec.get("anchor", {}).get("words", []),
        "x_range": start_spec.get("anchor", {}).get("x_range", None),
        "any_y": start_spec.get("anchor", {}).get("any_y", False),
        "y_tolerance": start_spec.get("anchor", {}).get("y_tolerance", 5.0),
    }
    end_anchor_spec = {
        "words": end_spec.get("anchor", {}).get("words", []),
        "x_range": end_spec.get("anchor", {}).get("x_range", None),
        "any_y": end_spec.get("anchor", {}).get("any_y", False),
        "y_tolerance": end_spec.get("anchor", {}).get("y_tolerance", 5.0),
    }

    all_starts = find_all_anchors(start_anchor_spec, words)
    all_ends = find_all_anchors(end_anchor_spec, words)

    if not all_starts:
        return []

    def word_sort_key(w: Word):
        return (w.page, w.cy, w.x1)

    blocks: list[dict] = []

    for i, start_word in enumerate(all_starts):
        next_start = all_starts[i + 1] if i + 1 < len(all_starts) else None

        end_word = None
        for ew in all_ends:
            if word_sort_key(ew) <= word_sort_key(start_word):
                continue
            if next_start and word_sort_key(ew) >= word_sort_key(next_start):
                break
            end_word = ew
            break

        end_boundary = end_word or next_start
        if end_boundary is None:
            continue

        block_words = [
            w
            for w in words
            if word_sort_key(w) >= word_sort_key(start_word)
            and word_sort_key(w) < word_sort_key(end_boundary)
        ]

        if end_word is not None:
            # Include all tokens on the same row as end_word (not just end_word itself).
            # Without this, tokens to the right of the last anchor word (e.g. the
            # amount values on the "TOTAL FOR PURCHASE ORDER #:" row) are excluded
            # because they sort after end_word by x1 and get cut by the boundary.
            existing_keys = {word_sort_key(w) for w in block_words}
            row_y = end_word.cy
            for w in words:
                if w.page == end_word.page and abs(w.cy - row_y) <= 5:
                    if word_sort_key(w) not in existing_keys:
                        block_words.append(w)
                        existing_keys.add(word_sort_key(w))

        if not block_words:
            continue

        block_rows = group_into_rows(block_words)

        block_id = None
        if start_spec.get("field") and start_spec.get("pick"):
            block_id = dispatch_pick(
                start_word,
                block_words,
                block_rows,
                {
                    **start_spec.get("pick", {}),
                    **{"validate": start_spec.get("validate", {})},
                },
            )

        record: dict = {}
        if start_spec.get("field") and block_id is not None:
            record[start_spec["field"]] = block_id

        for sr_name, sr_spec in subrecords_spec.items():
            if sr_spec.get("type") == "spatial_table_repeat":
                record[sr_name] = extract_spatial_table(
                    sr_spec, block_words, block_rows, block_words
                )

        for field_name, fspec in fields_spec.items():
            if isinstance(fspec, dict) and "_comment" in fspec and len(fspec) == 1:
                continue
            val = extract_field(fspec, block_words, block_rows)
            if val is not None:
                record[field_name] = val

        for field_name, fspec in po_total_fields.items():
            if isinstance(fspec, dict) and "_comment" in fspec and len(fspec) == 1:
                continue
            val = extract_field(fspec, block_words, block_rows)
            if val is not None:
                record[field_name] = val

        blocks.append(record)

    return blocks


# ---------------------------------------------------------------------------
# Layout execution
# ---------------------------------------------------------------------------


def execute_layout(layout: dict, all_words: list[Word]) -> dict:
    page_scope = layout.get("page_scope", {}).get("pages", None)
    layout_words = filter_pages(all_words, page_scope)
    layout_rows = group_into_rows(layout_words)

    result = {}

    for field_name, fspec in layout.get("fields", {}).items():
        if field_name.startswith("_"):
            continue
        val = extract_field(fspec, layout_words, layout_rows)
        if val is not None:
            result[field_name] = val

    records_spec = layout.get("records")
    if records_spec:
        rec_type = records_spec.get("type")
        if rec_type == "block_repeat":
            result["records"] = extract_block_repeat(
                records_spec, layout_words, layout_rows
            )

    return result


def execute_top_level_fields(plan: dict, all_words: list[Word]) -> dict:
    """
    Support plan["fields"] in addition to plan["layouts"][*]["fields"].
    """
    result = {}
    fields = plan.get("fields", {})
    if not isinstance(fields, dict):
        return result

    rows = group_into_rows(all_words)
    for field_name, fspec in fields.items():
        if field_name.startswith("_"):
            continue
        if not isinstance(fspec, dict):
            continue
        val = extract_field(fspec, all_words, rows)
        if val is not None:
            result[field_name] = val
    return result


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------


def extract(plan_path: str, tokens_path: str) -> dict:
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)

    all_words = load_tokens(tokens_path)

    ref_w = plan.get("reference_image_w", None)
    if ref_w:
        all_words = normalize_coords(all_words, ref_w)

    output = {
        "profile_id": plan.get("profile_id", "unknown"),
        "fields": {},
        "records": [],
    }

    # Support top-level fields
    top_level_result = execute_top_level_fields(plan, all_words)
    output["fields"].update(top_level_result)

    # Existing layout-based flow
    for layout in plan.get("layouts", []):
        layout_result = execute_layout(layout, all_words)

        output["fields"].update(
            {k: v for k, v in layout_result.items() if k != "records"}
        )

        if "records" in layout_result:
            output["records"].extend(layout_result["records"])

    # IMPORTANT:
    # Duplicate fields at top level for orchestrator compatibility
    # while keeping original nested shape intact.
    for k, v in output["fields"].items():
        output[k] = v

    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generic plan-driven document extractor"
    )
    parser.add_argument("--plan", required=True, help="Path to plan.json")
    parser.add_argument("--tokens", required=True, help="Path to tokens.json")
    parser.add_argument(
        "--out", default=None, help="Output JSON path (default: stdout)"
    )
    args = parser.parse_args()

    result = extract(args.plan, args.tokens)

    # Print per-field summary to stderr
    import sys
    print("\n===== EXTRACTION FIELD SUMMARY =====", file=sys.stderr)
    fields = result.get("fields", {})
    if fields:
        print("Header fields:", file=sys.stderr)
        for k, v in fields.items():
            print(f"  {k}: {v}", file=sys.stderr)
    else:
        print("  (no header fields extracted)", file=sys.stderr)

    records = result.get("records", [])
    print(f"\nRecords extracted: {len(records)}", file=sys.stderr)
    if records:
        sample = records[0]
        print(f"Sample record (first PO: {sample.get('po_number', '?')}):", file=sys.stderr)
        for k, v in sample.items():
            if isinstance(v, list):
                print(f"  {k}: [{len(v)} item(s)] {v[0] if v else ''}...", file=sys.stderr)
            else:
                print(f"  {k}: {v}", file=sys.stderr)
    print("=====================================\n", file=sys.stderr)

    output_json = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output_json)
        print(f"Written to {args.out}")
    else:
        print(output_json)
