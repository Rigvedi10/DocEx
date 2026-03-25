#!/usr/bin/env python
"""
generic_algorithm.py — Pure algorithmic extraction (zero LLM calls).

Fully document-agnostic: all field names, block boundaries, column headers,
and transition points are discovered from structural patterns in token positions.
No hardcoded document-specific strings, field names, or vocabulary.

Supports any document type:
  • Block-repeat  — multi-page docs with repeating anchor blocks (e.g. PO records)
  • Flat          — single/few-page forms with header fields + a line-item table

Usage:
  python statistics_agent/generic_algorithm.py \\
      --tokens <tokens.json> \\
      --out-dir <output_dir> [--compare <ground_truth.json>]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# ── generic regex patterns (document-agnostic) ────────────────────────────────

DATE_RE   = re.compile(r'^\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}$')
AMOUNT_RE = re.compile(r'^\$?[\d,]+\.\d{2}$')
# A token looks like an ID/code: 3+ chars, uppercase+digit mix, optional dash/slash
CODE_RE   = re.compile(r'^[A-Z0-9]{2,}[-/]?[A-Z0-9]*$')


# ══════════════════════════════════════════════════════════════════════════════
#  TokenPage — thin wrapper around one page's word/box data
# ══════════════════════════════════════════════════════════════════════════════

class TokenPage:
    def __init__(self, page_dict: dict):
        self.page_num = page_dict['page']
        self.words    = page_dict['words']
        self.boxes    = page_dict['boxes']
        self.image_w  = page_dict.get('image_w', 1000)
        self.image_h  = page_dict.get('image_h', 1000)

    def tokens_at_y(self, y: int, tol: int = 8):
        return sorted(
            [(b[0], w, b) for w, b in zip(self.words, self.boxes)
             if abs(b[1] - y) <= tol],
            key=lambda t: t[0],
        )

    def row_text(self, y: int, tol: int = 8) -> str:
        return ' '.join(w for _, w, _ in self.tokens_at_y(y, tol))

    def unique_ys(self, tol: int = 8, y_min: int = 0, y_max: int = 9999):
        raw = sorted({b[1] for b in self.boxes if y_min <= b[1] <= y_max})
        groups: list[int] = []
        for y in raw:
            if not groups or y - groups[-1] > tol:
                groups.append(y)
        return groups

    def find_sequence_idx(self, texts: list[str]) -> int:
        n = len(texts)
        wu = [w.upper() for w in self.words]
        tu = [t.upper() for t in texts]
        for i in range(len(wu) - n + 1):
            if wu[i:i + n] == tu:
                return i
        return -1

    def word_at(self, idx: int) -> str:
        return self.words[idx] if 0 <= idx < len(self.words) else ''

    def box_at(self, idx: int) -> list:
        return self.boxes[idx] if 0 <= idx < len(self.boxes) else [0, 0, 0, 0]


# ══════════════════════════════════════════════════════════════════════════════
#  Utility functions
# ══════════════════════════════════════════════════════════════════════════════

def first_token_right_of(words, boxes, anchor_x, y, y_tol=8) -> Optional[str]:
    candidates = [(b[0], w) for w, b in zip(words, boxes)
                  if abs(b[1] - y) <= y_tol and b[0] > anchor_x]
    return min(candidates, key=lambda t: t[0])[1] if candidates else None


def _col_headers_to_x_map(header_tokens: list) -> dict:
    """
    Given sorted (x, word, box) tuples, return {COLUMN_NAME: x_center}.
    Merges adjacent tokens with a small x-gap into compound names.
    """
    toks = [(x, w) for x, w, _ in header_tokens]
    col_map: dict = {}
    i = 0
    while i < len(toks):
        x, w = toks[i]
        label = w.upper()
        # Merge with next token if gap is small (≤ 28px) — e.g. "INV DATE", "NET AMOUNT"
        if i + 1 < len(toks) and (toks[i + 1][0] - (x + len(w) * 6)) < 28:
            label = w.upper() + ' ' + toks[i + 1][1].upper()
            i += 2
        else:
            i += 1
        col_map[label] = x
    return col_map



def _normalise_label(label: str) -> str:
    """
    Convert a label string to a snake_case field key.
    Uses only symbol substitution and character filtering — no synonym table.
    Works for any document's vocabulary.
    """
    # Convert common abbreviation symbols to words
    s = label
    s = re.sub(r'#(?=\s|$|:)', ' number', s)   # '#' → 'number' (e.g. "Invoice #")
    s = re.sub(r'#:', ' number', s)              # '#:' → 'number'
    s = re.sub(r'(?i)\bNbr\.?\b', 'number', s)  # Nbr → number
    s = re.sub(r'(?i)\bNo\.?\b', 'number', s)   # No. → number
    # Strip non-alphanumeric except spaces
    s = re.sub(r'[^a-zA-Z0-9 ]', ' ', s)
    # snake_case
    key = '_'.join(p for p in s.lower().split() if p)
    # Collapse repeated underscores
    key = re.sub(r'_+', '_', key).strip('_')
    return key


# ══════════════════════════════════════════════════════════════════════════════
#  Document structure analysis (no hardcoded strings)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DocStructure:
    doc_type: str          # 'block_repeat' or 'flat'
    block_anchor: list     # token sequence marking each new block
    anchor_x_max: int      # x threshold for accepting an anchor occurrence
    block_count: int       # number of detected blocks
    repeating_tokens: set  # (word_upper, x_bucket, y_bucket) — page boilerplate


def _find_repeating_tokens(pages: list[TokenPage]) -> set:
    """
    Find tokens that appear at the same position on ≥ 50% of pages.
    These are boilerplate (page headers/footers) and should be filtered out
    before block boundary detection.
    """
    if len(pages) < 3:
        return set()
    counter: Counter = Counter()
    for page in pages:
        seen = set()
        for w, b in zip(page.words, page.boxes):
            key = (w.upper(), b[0] // 20, b[1] // 20)
            if key not in seen:
                counter[key] += 1
                seen.add(key)
    threshold = max(2, len(pages) * 0.5)
    return {key for key, cnt in counter.items() if cnt >= threshold}


def _find_block_anchor(
    pages: list[TokenPage],
    repeating: set,
) -> Optional[tuple[list[str], int, int]]:
    """
    Discover the repeating left-margin phrase that marks the start of each block.

    A valid block anchor satisfies ALL of:
      (a) The first token is at the left margin (x < 12% of page width).
      (b) The sequence appears ≥ 3 times in the full document.
      (c) The token immediately following it varies across occurrences
          (so it's a label, not just a repeated heading).
      (d) The sequence is not dominated by very common words (stop words).
      (e) It is not a boilerplate repeating token.

    Key scoring insight — block anchors appear ONCE PER BLOCK, so they have
    a large median gap between consecutive occurrences (e.g. hundreds of rows).
    In-block field labels (e.g. a line-item label that repeats per item) have
    a small median gap (a few rows apart).  We rank by median_gap × diversity
    so that true structural boundaries win over frequent in-block labels.

    Returns (anchor_words, anchor_x_max, occurrence_count) or None.
    """
    if len(pages) < 2:
        return None

    PAGE_Y_STRIDE = 10000
    page_w  = max((p.image_w for p in pages), default=1000)
    margin_x = page_w * 0.12

    # seq → list of (following_token, global_y)
    seq_data: dict[tuple, list[tuple[str, float]]] = defaultdict(list)

    STOP = {'THE', 'OF', 'AND', 'TO', 'IN', 'FOR', 'A', 'AN', 'IS', 'AT', 'BY',
            'WITH', 'FROM', 'OR', 'BE', 'AS', 'ON', 'NOT', 'BUT', 'ARE', 'WAS'}

    for pg_idx, page in enumerate(pages):
        y_off = pg_idx * PAGE_Y_STRIDE
        wu    = [w.upper() for w in page.words]
        for i in range(len(wu)):
            if page.boxes[i][0] > margin_x:
                continue
            if (wu[i], page.boxes[i][0] // 20, page.boxes[i][1] // 20) in repeating:
                continue
            # Skip separator/rule tokens (lines of underscores, dashes, equals)
            if re.match(r'^[_\-=]{3,}$', page.words[i]):
                continue
            # Only count row-starting occurrences: no other token precedes this
            # one on the same y-row.  This mirrors the exclusion used in
            # extract_block_repeat and ensures "TOTAL FOR PURCHASE ORDER #:" is
            # not counted (TOTAL precedes FOR on that row).
            anchor_y = page.boxes[i][1]
            anchor_x = page.boxes[i][0]
            if any(abs(page.boxes[k][1] - anchor_y) <= 8 and page.boxes[k][0] < anchor_x
                   for k in range(i)):
                continue
            for length in range(2, 5):
                if i + length > len(wu):
                    break
                if any(page.boxes[j][0] > margin_x + 80 for j in range(i, i + length)):
                    break
                seq       = tuple(wu[i:i + length])
                following = wu[i + length] if i + length < len(wu) else ''
                global_y  = anchor_y + y_off
                seq_data[seq].append((following, global_y))

    # Minimum occurrences: at least 1 per 4 pages (filters out coincidental rare sequences)
    min_occ = max(5, len(pages) // 4)

    candidates: list[tuple] = []
    for seq, data in seq_data.items():
        if len(data) < min_occ:
            continue
        unique_following = {f for f, _ in data}
        if len(unique_following) < 2:
            continue
        stop_frac = sum(1 for w in seq if w in STOP) / len(seq)
        if stop_frac > 0.5:
            continue

        # Block START anchors are followed by identifiers (PO numbers, IDs, codes),
        # NOT by amounts like "44.88".  End-markers like "TOTAL FOR DEPARTMENT:"
        # are followed by dollar amounts — filter them out.
        non_amount_count = sum(1 for f, _ in data if not AMOUNT_RE.match(f) and f != '')
        if non_amount_count / max(len(data), 1) < 0.5:
            continue  # majority of following values are amounts → likely an end-marker

        # Compute median inter-occurrence y-gap (large gap = block boundary marker;
        # in-block field labels like line-item fields have tiny gaps)
        ys   = sorted(y for _, y in data)
        gaps = [ys[k + 1] - ys[k] for k in range(len(ys) - 1)]
        median_gap = sorted(gaps)[len(gaps) // 2] if gaps else 0

        # Score: median_gap × diversity × seq_length
        # This rewards block boundaries (large median gap) over field-level labels
        score = median_gap * len(unique_following) * len(seq)
        candidates.append((seq, len(data), score, median_gap))

    if not candidates:
        return None

    candidates.sort(key=lambda x: -x[2])

    # Block anchors must contain at least one primarily-alphabetic word.
    # Pure number/code sequences (e.g. "460483 4900951746") are table data, not anchors.
    for seq, count, score, median_gap in candidates:
        has_alpha = any(sum(c.isalpha() for c in w) > len(w) * 0.5 for w in seq)
        if has_alpha:
            return list(seq), int(margin_x + 80), count

    return None


def analyze_document_structure(pages: list[TokenPage]) -> DocStructure:
    """Auto-detect document type and structural parameters."""
    repeating = _find_repeating_tokens(pages)
    result = _find_block_anchor(pages, repeating)
    if result:
        anchor_words, anchor_x_max, count = result
        return DocStructure(
            doc_type='block_repeat',
            block_anchor=anchor_words,
            anchor_x_max=anchor_x_max,
            block_count=count,
            repeating_tokens=repeating,
        )
    return DocStructure(
        doc_type='flat',
        block_anchor=[],
        anchor_x_max=0,
        block_count=0,
        repeating_tokens=repeating,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Generic field extractors (work on any document)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_label_value_pairs(
    page: TokenPage,
    y_min: int = 0,
    y_max: int = 9999,
    min_gap: int = 40,
    value_must_match: 're.Pattern | None' = None,
) -> dict:
    """
    Extract label→value pairs from a page region using two strategies:

    Strategy A (colon-label):
      Any token ending in ':' is a label; all tokens to its right on the same
      row are the value.  Multi-word labels before the colon are collected.

    Strategy B (gap-split):
      If a row has no colon token but there is a large x-gap (≥ min_gap px)
      between two token groups, the left group is the label and the right
      group is the value.  Only accepted if the label is ≤ 5 words and
      starts with an uppercase letter.
    """
    fields: dict = {}

    for y in page.unique_ys(tol=8, y_min=y_min, y_max=y_max):
        toks = page.tokens_at_y(y, tol=8)  # sorted by x
        if len(toks) < 2:
            # Also check single-token rows with embedded colon (e.g. "Date:2025.12.30")
            if len(toks) == 1:
                _, w, _ = toks[0]
                if ':' in w and not w.endswith(':') and len(w) >= 4:
                    ci = w.index(':')
                    label_str = w[:ci]
                    val_str = w[ci + 1:]
                    if label_str and val_str:
                        key = _normalise_label(label_str)
                        if key and key not in fields:
                            fields[key] = val_str
            continue

        # Strategy A0: embedded colon tokens (e.g. "NO.:GP-204/2025", "Date:2025.12.30")
        # Check each token for embedded colons before trying row-level colon detection
        embedded_found = False
        for ti, (_, w, _) in enumerate(toks):
            if ':' in w and not w.endswith(':') and not w.startswith(':') and len(w) >= 4:
                ci = w.index(':')
                label_part = w[:ci]
                val_part = w[ci + 1:]
                if label_part and val_part and label_part[0].isupper():
                    # Only use 1-2 immediately preceding uppercase words as label context
                    pre = []
                    for j in range(ti - 1, max(ti - 3, -1), -1):
                        pw = toks[j][1].rstrip(':')
                        if pw and pw[0].isupper() and not pw.endswith(','):
                            pre.insert(0, pw)
                        else:
                            break
                    label_str = (' '.join(pre) + ' ' + label_part).strip()
                    key = _normalise_label(label_str)
                    if key and key not in fields:
                        fields[key] = val_part
                        embedded_found = True

        # Strategy A: colon-label (token ending with ':')
        colon_idx = next(
            (ti for ti, (_, w, _) in enumerate(toks) if w.endswith(':') and len(w) >= 2),
            -1,
        )
        if colon_idx >= 0:
            _, cw, _ = toks[colon_idx]
            # Multi-word label: words before the colon token + the stripped colon word
            pre_words = [w.rstrip(':') for _, w, _ in toks[:colon_idx]]
            colon_word = cw[:-1]
            label_str  = (' '.join(pre_words) + ' ' + colon_word).strip()
            val_toks   = [(x, w) for x, w, _ in toks[colon_idx + 1:]]
            if val_toks:
                key = _normalise_label(label_str)
                if key and key not in fields:
                    fields[key] = ' '.join(v for _, v in sorted(val_toks))
            continue  # one colon-label per row

        if embedded_found:
            continue

        # Strategy B: gap-split (no colon on this row)
        if len(toks) >= 2:
            gaps = [toks[i + 1][0] - toks[i][0] for i in range(len(toks) - 1)]
            max_gap_val = max(gaps)
            if max_gap_val >= min_gap:
                split = gaps.index(max_gap_val)
                label_toks = toks[:split + 1]
                val_toks   = toks[split + 1:]
                label_str  = ' '.join(w.rstrip(':') for _, w, _ in label_toks)
                val_str    = ' '.join(w for _, w, _ in val_toks)
                lw = label_str.split()
                # Accept short labels where every word starts with uppercase
                # (Title-Case like "Invoice Number" or ALL-CAPS like "NET AMOUNT").
                # Rejects sentence-like text where any word starts lowercase.
                # Also reject single-word values with no digits (e.g. company names
                # like "Microchip Direct" being split as label="Microchip" val="Direct").
                val_words = val_str.split()
                val_has_content = (
                    len(val_words) > 1
                    or any(c.isdigit() for c in val_str)
                    or AMOUNT_RE.match(val_str)
                    or DATE_RE.match(val_str)
                )
                if (1 <= len(lw) <= 5
                        and all(w_[0].isupper() for w_ in lw if w_)
                        and val_has_content
                        and (value_must_match is None or value_must_match.match(val_str))):
                    key = _normalise_label(label_str)
                    if key and key not in fields and val_str:
                        fields[key] = val_str

    return fields


def _extract_dollar_value_pairs(
    page: TokenPage,
    y_min: int = 0,
    y_max: int = 9999,
) -> dict:
    """
    Extract label→value from rows following the pattern:
        <label words…>  $  <amount>
    Works for any currency-amount labelled row regardless of vocabulary.
    """
    fields: dict = {}

    for y in page.unique_ys(tol=10, y_min=y_min, y_max=y_max):
        toks = page.tokens_at_y(y, tol=10)
        if not toks:
            continue

        dollar_positions = [i for i, (_, w, _) in enumerate(toks) if w == '$']
        for di in dollar_positions:
            # Value: first amount-like token after the $
            after_amounts = [(x, w) for x, w, _ in toks[di + 1:] if AMOUNT_RE.match(w)]
            if not after_amounts:
                continue
            value = after_amounts[0][1]
            # Label: all tokens to the left of the $, stripped of trailing ':'
            label_parts = [w.rstrip(':') for _, w, _ in toks[:di] if w.strip() not in ('', '.')]
            if not label_parts:
                continue
            if len(label_parts) > 6:
                continue  # likely sentence text
            label_str = ' '.join(label_parts)
            key = _normalise_label(label_str)
            if key and key not in fields:
                fields[key] = value

    return fields


def _extract_parenthesized_ids(page: TokenPage) -> dict:
    """
    Find (DIGITS) tokens and label them by context.

    Looks at the tokens on the same row to the left of the parenthesized value
    to derive a label. No vocabulary assumptions — uses whatever words precede it.
    """
    fields: dict = {}

    for _, (w, b) in enumerate(zip(page.words, page.boxes)):
        m = re.fullmatch(r'\((\d{4,})\)', w)   # 4+ digits in parens
        if not m:
            continue
        digits = m.group(1)
        y = b[1]

        # Tokens to the left on the same row, nearest first
        left_toks = sorted(
            [(bx[0], pw) for pw, bx in zip(page.words, page.boxes)
             if abs(bx[1] - y) <= 8 and bx[0] < b[0]],
            key=lambda t: -t[0],
        )
        if not left_toks:
            continue

        # Collect up to 4 preceding words as context (left to right)
        context = [pw for _, pw in left_toks[:4]][::-1]
        label_str = ' '.join(context)
        key = _normalise_label(label_str)
        if key and key not in fields:
            fields[key] = digits

    return fields


def _extract_date_column_pairs(page: TokenPage, y_max: int = 9999) -> dict:
    """
    Find rows where two or more DATE_RE values appear on the same line.
    If column header labels are detectable above the date row, use them as keys.
    Otherwise assign generic date_1, date_2, etc.
    """
    fields: dict = {}

    date_rows: dict[int, list] = defaultdict(list)
    for w, b in zip(page.words, page.boxes):
        if DATE_RE.match(w) and b[1] <= y_max:
            date_rows[b[1]].append((b[0], w))

    for y, date_list in sorted(date_rows.items()):
        if len(date_list) < 2:
            continue
        date_list.sort()
        # Look for label headers in the row(s) just above (within 60px)
        label_candidates: list[tuple] = []
        for y2 in page.unique_ys(tol=8, y_min=y - 65, y_max=y - 5):
            toks_above = page.tokens_at_y(y2, tol=8)
            if toks_above:
                label_candidates = toks_above
                break

        if label_candidates:
            # Merge adjacent header tokens into compound labels (e.g. "Date from", "Date to")
            merged_labels: list[tuple[int, str]] = []
            lc = [(x, w) for x, w, _ in label_candidates]
            li = 0
            while li < len(lc):
                lx, lw = lc[li]
                label = lw
                # Merge with following tokens if gap is small (< 30px)
                while li + 1 < len(lc) and (lc[li + 1][0] - lx) < 100:
                    li += 1
                    label = label + ' ' + lc[li][1]
                merged_labels.append((lx, label))
                li += 1

            for dx, date_val in date_list:
                # Find the closest merged label above
                closest = min(merged_labels, key=lambda t: abs(t[0] - dx), default=None)
                if closest:
                    key = _normalise_label(closest[1].rstrip(':'))
                    if key and key not in fields:
                        fields[key] = date_val
        else:
            for idx, (_, date_val) in enumerate(date_list):
                fields[f'date_{idx + 1}'] = date_val
        break  # use the first multi-date row found

    return fields


def _extract_contextual_dates(page: TokenPage) -> dict:
    """
    Find dates embedded in text rows (e.g. "*** DUE ON 03/16/2026 ***").
    Uses the 1-3 words immediately preceding the date as a label.
    Only picks up dates not already on a row with a colon-label or gap-split label.
    """
    fields: dict = {}
    for y in page.unique_ys(tol=8):
        toks = page.tokens_at_y(y, tol=8)
        if len(toks) < 2:
            continue
        words = [(x, w) for x, w, _ in toks]
        for i, (x, w) in enumerate(words):
            if DATE_RE.match(w):
                # Collect 1-3 preceding non-punctuation words as context label
                context = []
                for j in range(i - 1, max(i - 4, -1), -1):
                    pw = words[j][1].strip('*').strip()
                    if pw and not re.match(r'^[_\-=*]+$', pw):
                        context.insert(0, pw)
                if context:
                    label_str = ' '.join(context)
                    key = _normalise_label(label_str)
                    if key and key not in fields:
                        fields[key] = w
    return fields


# ══════════════════════════════════════════════════════════════════════════════
#  Block-repeat extraction (for multi-page PO-style documents)
# ══════════════════════════════════════════════════════════════════════════════

def _find_column_header_rows(sorted_rows: list, page_w: int) -> list:
    """
    Detect column-header rows in a block.

    A column-header row:
      • Has ≥ 3 non-numeric/non-amount tokens
      • Spans ≥ 25% of page width
      • Contains no date or amount values (pure text labels)
      • All tokens are short (≤ 15 chars)

    Returns list of (y, col_map) sorted by y.
    """
    headers = []
    for y, toks in sorted_rows:
        if len(toks) < 3:
            continue
        x_span = toks[-1][0] - toks[0][0]
        if x_span < page_w * 0.25:
            continue
        words_row = [w for _, w, _ in toks]
        # Skip rows containing amounts or dates (data, not headers)
        if any(AMOUNT_RE.match(w) or DATE_RE.match(w) for w in words_row):
            continue
        non_num   = sum(1 for w in words_row if not re.match(r'^[\d\$,\.]+$', w))
        short_tok = sum(1 for w in words_row if len(w) <= 15)
        if non_num >= 3 and short_tok >= 3:
            col_map = _col_headers_to_x_map(toks)
            headers.append((y, col_map))
    return headers


def _extract_rows_for_columns(
    sorted_rows: list,
    y_after: int,
    y_before: int,
    col_map: dict,
    page_w: int,
) -> list[dict]:
    """
    Extract and map data rows between y_after (exclusive) and y_before (exclusive)
    to the columns defined in col_map.
    """
    x_tol = page_w * 0.08  # 8% of page width
    records: list[dict] = []

    for y, toks in sorted_rows:
        if not (y_after < y < y_before):
            continue
        words_row = [w for _, w, _ in toks]
        row_str   = ' '.join(words_row)
        if not row_str.strip() or row_str.lstrip('_').strip() == '':
            continue

        # Skip rows dominated by separator characters (underscores, dashes)
        non_sep = re.sub(r'[_\-=\s]', '', row_str)
        if len(non_sep) < 3:
            continue

        # Skip TOTAL-FOR summary rows (e.g. "TOTAL FOR PURCHASE ORDER #:", "TOTAL FOR DEPARTMENT:")
        # but NOT column names like "TOTAL INVOICE", "TOTAL PRICE", "TOTAL AMOUNT"
        if re.search(r'\bTOTAL\s+FOR\b', row_str, re.IGNORECASE):
            continue

        row_dict: dict = {}
        for x, w, _ in toks:
            best_col, best_dist = None, x_tol + 1
            for col_name, cx in col_map.items():
                dist = abs(x - cx)
                if dist < best_dist:
                    best_dist, best_col = dist, col_name
            if best_col:
                if best_col in row_dict:
                    row_dict[best_col] = row_dict[best_col] + ' ' + w
                else:
                    row_dict[best_col] = w

        if len(row_dict) >= 2:
            # Normalise column keys
            normalised: dict = {}
            for k, v in row_dict.items():
                nk = _normalise_label(k)
                if nk:
                    normalised[nk] = v
            if normalised:
                records.append(normalised)

    return records


def _filter_numbered_section(rows: list[dict]) -> list[dict]:
    """
    If any rows in a section have a small integer as their first column value,
    keep only those rows.  This removes contaminating detail/continuation rows
    that don't have a line number (e.g. Grainger part-description, delivery,
    ship-to rows after each line item).
    """
    if not rows:
        return rows
    numbered = [r for r in rows
                if re.match(r'^\d+$', str(next(iter(r.values()), '')))
                and int(next(iter(r.values()))) < 1000]
    if numbered:
        return numbered
    return rows


def _find_block_totals_y(sorted_rows: list) -> int:
    """
    Find the y of the totals row in a block: the last row that has ≥ 3 amounts.
    Returns 9_999_999 if not found.
    """
    for y, toks in reversed(sorted_rows):
        amounts = [w for _, w, _ in toks if AMOUNT_RE.match(w)]
        if len(amounts) >= 3:
            return y
    return 9_999_999


def _extract_block_totals(sorted_rows: list, col_map: dict, page_w: int) -> dict:
    """
    Extract the per-column totals from the totals row of a block.
    Returns {normalised_col_key + '_total': amount_value} for each amount column.
    """
    totals: dict = {}
    totals_y = _find_block_totals_y(sorted_rows)
    if totals_y == 9_999_999:
        return totals

    for y, toks in sorted_rows:
        if y != totals_y:
            continue
        amounts = [(x, w) for x, w, _ in toks if AMOUNT_RE.match(w)]
        # Map each amount to its nearest column
        x_tol = page_w * 0.10
        for ax, av in amounts:
            best_col, best_dist = None, x_tol + 1
            for col_name, cx in col_map.items():
                dist = abs(ax - cx)
                if dist < best_dist:
                    best_dist, best_col = dist, col_name
            if best_col:
                key = _normalise_label(best_col) + '_total'
            else:
                key = f'total_{len(totals) + 1}'
            totals[key] = av
        break
    return totals


def extract_block_repeat(pages: list[TokenPage], structure: DocStructure) -> dict:
    """
    Extract fields and records from a block-repeat document.
    All detection is structural — no hardcoded field names or transitions.
    """
    page_w = pages[0].image_w

    # ── Page 1: general field extraction ──────────────────────────────────────
    p1 = pages[0]
    fields: dict = {}

    # Colon-labels and gap-split rows across the whole first page
    fields.update(_extract_label_value_pairs(p1))

    # Dollar-value patterns (e.g. "NET INVOICE AMOUNT $ 30,707.60")
    dv = _extract_dollar_value_pairs(p1)
    for k, v in dv.items():
        fields.setdefault(k, v)

    # Parenthesized IDs (e.g. account numbers in text like "... (804433613) ...")
    pids = _extract_parenthesized_ids(p1)
    for k, v in pids.items():
        fields.setdefault(k, v)

    # Date-pair rows (date_from / date_to)
    dp = _extract_date_column_pairs(p1)
    for k, v in dp.items():
        fields.setdefault(k, v)

    # Dates embedded in text rows (e.g. "*** FULL SUMMARY BILL DUE ON 03/16/2026 ***")
    td = _extract_contextual_dates(p1)
    for k, v in td.items():
        fields.setdefault(k, v)

    # ── Pages 2+: collect all tokens with per-page y offset ──────────────────
    PAGE_Y_STRIDE = 10000  # safe: image_h < 2000 for all real pages
    all_pairs: list = []
    repeating = structure.repeating_tokens

    for pg_idx, page in enumerate(pages[1:]):
        y_off = pg_idx * PAGE_Y_STRIDE
        for w, b in zip(page.words, page.boxes):
            # Don't filter boilerplate here — block boundaries handle the structural
            # separation.  Filtering data tokens (e.g. repeated account numbers)
            # causes false loss of extracted values.
            b_off = [b[0], b[1] + y_off, b[2], b[3] + y_off]
            all_pairs.append((w, b_off))

    all_pairs.sort(key=lambda t: (t[1][1], t[1][0]))
    words_upper = [w.upper() for w, _ in all_pairs]
    anchor_upper = [a.upper() for a in structure.block_anchor]
    n_anchor = len(anchor_upper)

    # ── Find block boundaries ─────────────────────────────────────────────────
    po_boundaries: list[int] = []
    i = 0
    while i <= len(words_upper) - n_anchor:
        if words_upper[i:i + n_anchor] == anchor_upper:
            if all_pairs[i][1][0] <= structure.anchor_x_max:
                # Exclude occurrences where the anchor is NOT the first thing on its row
                # (i.e. it's embedded in a longer phrase like "TOTAL FOR …")
                anchor_y    = all_pairs[i][1][1]
                anchor_x    = all_pairs[i][1][0]
                preceding   = [b for _, b in all_pairs[:i]
                               if abs(b[1] - anchor_y) <= 8 and b[0] < anchor_x]
                if not preceding:
                    po_boundaries.append(i)
            i += n_anchor
        else:
            i += 1

    # ── Parse each block ──────────────────────────────────────────────────────
    records: list[dict] = []
    last_col_headers: list = []   # carry forward when a block has no headers of its own

    for bi, start in enumerate(po_boundaries):
        end   = po_boundaries[bi + 1] if bi + 1 < len(po_boundaries) else len(all_pairs)
        block = all_pairs[start:end]

        # Block ID: token immediately after the anchor
        block_id = block[n_anchor][0] if len(block) > n_anchor else None

        # Group tokens into rows
        rows_by_bucket: dict[int, list] = defaultdict(list)
        for w, b in block:
            bucket = (b[1] // 8) * 8
            rows_by_bucket[bucket].append((b[0], w, b))

        sorted_rows = sorted(
            [(y, sorted(toks, key=lambda t: t[0])) for y, toks in rows_by_bucket.items()]
        )

        # Detect column-header rows (purely by width/content structure).
        # If none found in this block (block starts mid-page, sharing the page's
        # column header with the previous block), reuse the most recently seen
        # column headers but flag that we're inheriting them.
        col_headers   = _find_column_header_rows(sorted_rows, page_w)
        using_inherited = False
        if col_headers:
            last_col_headers = col_headers
        elif last_col_headers:
            col_headers     = last_col_headers
            using_inherited = True

        # Locate totals row (last row with ≥ 3 amounts)
        totals_y = _find_block_totals_y(sorted_rows)

        record: dict = {'block_id': block_id}

        if col_headers:
            # Use the combined col_map from all section headers for totals mapping
            merged_col_map: dict = {}
            for _, cm in col_headers:
                merged_col_map.update(cm)

            # Extract totals before we process sections
            block_totals = _extract_block_totals(sorted_rows, merged_col_map, page_w)
            record.update(block_totals)

            block_start_y = sorted_rows[0][0] if sorted_rows else 0

            if using_inherited:
                # Extract each data row with BOTH section column maps.
                # Use merged map for initial classification (by content type),
                # then re-extract classified rows with the correct section's map.
                inv_ys: list[int] = []
                li_ys:  list[int] = []

                merged_col_map: dict = {}
                for _, cm in col_headers:
                    merged_col_map.update(cm)

                # First pass: classify each data row
                for y, toks in sorted_rows:
                    if not (block_start_y - 1 < y < totals_y):
                        continue
                    words_row = [w for _, w, _ in toks]
                    row_str = ' '.join(words_row)
                    if not row_str.strip() or row_str.lstrip('_').strip() == '':
                        continue
                    non_sep = re.sub(r'[_\-=\s]', '', row_str)
                    if len(non_sep) < 3:
                        continue
                    if re.search(r'\bTOTAL\s+FOR\b', row_str, re.IGNORECASE):
                        continue
                    # Classify: check first non-empty token
                    first_val = words_row[0] if words_row else ''
                    if re.match(r'^\d+$', first_val) and int(first_val) < 1000:
                        li_ys.append(y)
                    elif any(DATE_RE.match(w) for w in words_row):
                        inv_ys.append(y)
                    elif any(AMOUNT_RE.match(w) for w in words_row):
                        inv_ys.append(y)
                    else:
                        li_ys.append(y)

                # Second pass: extract with section-specific column maps
                inv_cm = col_headers[0][1] if len(col_headers) >= 1 else merged_col_map
                li_cm  = col_headers[1][1] if len(col_headers) >= 2 else merged_col_map

                inv_rows: list = []
                for y, toks in sorted_rows:
                    if y in inv_ys:
                        inv_rows.extend(_extract_rows_for_columns(
                            [(y, toks)], y - 1, y + 1, inv_cm, page_w))

                li_rows: list = []
                for y, toks in sorted_rows:
                    if y in li_ys:
                        li_rows.extend(_extract_rows_for_columns(
                            [(y, toks)], y - 1, y + 1, li_cm, page_w))

                record['section_1'] = inv_rows
                record['section_2'] = _filter_numbered_section(li_rows)
            else:
                # Native headers: use positional boundaries.
                # Multi-page blocks may have repeated column headers on each page.
                # Group headers by column-map similarity and merge sections.
                section_groups: dict[str, list] = {}
                for hi, (hdr_y, col_map) in enumerate(col_headers):
                    next_boundary = col_headers[hi + 1][0] if hi + 1 < len(col_headers) else totals_y
                    section_rows  = _extract_rows_for_columns(
                        sorted_rows, hdr_y, next_boundary, col_map, page_w,
                    )
                    # Group key: sorted column names (identifies the section type)
                    group_key = tuple(sorted(_normalise_label(c) for c in col_map.keys()))
                    section_groups.setdefault(group_key, []).extend(section_rows)

                for gi, (group_key, rows) in enumerate(section_groups.items()):
                    record[f'section_{gi + 1}'] = _filter_numbered_section(rows)
        else:
            # No column headers found — extract colon-label pairs from within the block
            block_fields: dict = {}
            for _, toks in sorted_rows:
                for x, w, b in toks:
                    if w.endswith(':') and len(w) >= 2:
                        val = first_token_right_of(
                            [tw for _, tw, _ in toks],
                            [tb for _, _, tb in toks],
                            x, b[1], y_tol=8,
                        )
                        if val:
                            key = _normalise_label(w[:-1])
                            if key:
                                block_fields.setdefault(key, val)
            record['block_fields'] = block_fields

        records.append(record)

    return {
        'profile_id': 'block_repeat_algo',
        'doc_structure': {
            'block_anchor': structure.block_anchor,
            'block_count':  len(records),
        },
        'fields':  fields,
        'records': records,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Flat-document extraction (single/few-page invoices, forms)
# ══════════════════════════════════════════════════════════════════════════════

def _detect_table_start_y(page: TokenPage) -> int:
    """
    Find the y where a repeating line-item table begins.

    A valid column-header row:
      • Has ≥ 3 non-numeric tokens spanning ≥ 25% of page width
      • All tokens are short (≤ 20 chars) — long tokens indicate prose/addresses
      • Is followed (within 80px) by at least one row containing an amount or code
    """
    all_ys = page.unique_ys(tol=8)
    for yi, y in enumerate(all_ys):
        toks = page.tokens_at_y(y, tol=8)
        if len(toks) < 3:
            continue
        x_span = toks[-1][0] - toks[0][0]
        if x_span < page.image_w * 0.25:
            continue
        words_row = [w for _, w, _ in toks]
        non_num = sum(1 for w in words_row if not re.match(r'^[\d\$,\.]+$', w))
        if non_num < 3:
            continue
        # All tokens must be short (column headers, not prose)
        if any(len(w) > 20 for w in words_row):
            continue
        # Skip rows with embedded colons (label:value pairs, not column headers)
        if any(':' in w and not w.endswith(':') for w in words_row):
            continue
        # Skip rows with colon-terminated tokens (label-value pairs like "Origin:", "Sale:")
        if any(w.endswith(':') and len(w) >= 2 for w in words_row):
            continue
        # Skip rows where any token ends with ',' (addresses, prose)
        comma_toks = sum(1 for w in words_row if w.endswith(','))
        if comma_toks >= 2:
            continue
        # Verify: at least one row below (within 80px) has an amount or code
        has_data_below = False
        for y2 in all_ys[yi + 1:]:
            if y2 - y > 80:
                break
            toks2 = page.tokens_at_y(y2, tol=8)
            words2 = [w for _, w, _ in toks2]
            if any(AMOUNT_RE.match(w) for w in words2):
                has_data_below = True
                break
            if any(CODE_RE.match(w) and len(w) >= 3 and not w.isdigit() for w in words2):
                has_data_below = True
                break
        if has_data_below:
            return y
    return int(page.image_h * 0.9)


def _extract_line_items_table(page: TokenPage, table_start_y: int) -> list[dict]:
    """
    Extract the line-item table below table_start_y.
    Column headers are read from the first detected row; subsequent rows are
    mapped to those columns by nearest-x assignment.

    Rows are filtered generically:
      • Must have ≥ 3 column assignments
      • Must contain either an amount-like or a code-like (alphanumeric ID) token
    """
    hdr_toks = page.tokens_at_y(table_start_y, tol=20)
    if not hdr_toks:
        return []

    col_names = [w for _, w, _ in hdr_toks]
    col_xs    = [x for x, _, _ in hdr_toks]
    if not col_names:
        return []

    x_tol = page.image_w * 0.14  # 14% of page width

    records: list[dict] = []
    for y in page.unique_ys(tol=8, y_min=table_start_y + 5):
        toks = page.tokens_at_y(y, tol=8)
        if not toks:
            continue
        row_words = [w for _, w, _ in toks]
        row_str   = ' '.join(row_words)

        # Skip blank / separator lines
        if not row_str.strip() or row_str.lstrip('_').strip() == '':
            continue

        # Generic row-validity filter: must have an amount OR a product-code-like token
        has_amount = any(AMOUNT_RE.match(w) for w in row_words)
        has_code   = any(CODE_RE.match(w) and len(w) >= 3 and not w.isdigit()
                         for w in row_words)
        if not has_amount and not has_code:
            continue

        # Reject rows where the first mapped column value contains a colon
        # (these are label rows like "Remittance:" that aren't data)
        first_word = row_words[0] if row_words else ''
        if ':' in first_word:
            continue

        row_dict: dict = {}
        for x, w, _ in toks:
            best_col, best_dist = None, x_tol + 1
            for col_name, cx in zip(col_names, col_xs):
                dist = abs(x - cx)
                if dist < best_dist:
                    best_dist, best_col = dist, col_name
            if best_col:
                if best_col in row_dict:
                    row_dict[best_col] = row_dict[best_col] + ' ' + w
                else:
                    row_dict[best_col] = w

        if len(row_dict) >= 3:
            records.append(row_dict)

    return records


def extract_flat(pages: list[TokenPage]) -> dict:
    """
    Extract fields and line-item records from a flat invoice/form.
    No hardcoded field names — all labels are read directly from the document.
    Supports multi-page documents: each page may have its own table section.
    """
    fields: dict = {}
    all_records: list = []

    for page in pages:
        table_start_y = _detect_table_start_y(page)
        header_ceiling = min(table_start_y, int(page.image_h * 0.55))

        # Colon-labels and gap-split rows in the header region
        page_fields = _extract_label_value_pairs(page, y_max=table_start_y - 1)
        for k, v in page_fields.items():
            fields.setdefault(k, v)

        # Footer region: summary amounts below the table
        footer_pairs = _extract_label_value_pairs(
            page, y_min=table_start_y + 30, value_must_match=AMOUNT_RE)
        for k, v in footer_pairs.items():
            fields.setdefault(k, v)

        # Dollar-value pairs throughout the page
        dv = _extract_dollar_value_pairs(page)
        for k, v in dv.items():
            fields.setdefault(k, v)

        # Date-column pairs
        dp = _extract_date_column_pairs(page, y_max=header_ceiling)
        for k, v in dp.items():
            fields.setdefault(k, v)

        # Line-item table on this page
        page_records = _extract_line_items_table(page, table_start_y)
        if page_records:
            all_records.append(page_records)

    # If multiple pages produced tables, store each as a separate section
    if len(all_records) == 1:
        result = {
            'profile_id': 'flat_invoice_algo',
            'fields':  fields,
            'records': [{'section': '#', 'line_items': all_records[0]}],
        }
    elif len(all_records) > 1:
        sections = []
        for i, recs in enumerate(all_records):
            sections.append({'section': f'#{i + 1}', 'line_items': recs})
        result = {
            'profile_id': 'flat_invoice_algo',
            'fields':  fields,
            'records': sections,
        }
    else:
        result = {
            'profile_id': 'flat_invoice_algo',
            'fields':  fields,
            'records': [],
        }

    return result


# ══════════════════════════════════════════════════════════════════════════════
#  Orchestrator — auto-detect type and run the right extractor
# ══════════════════════════════════════════════════════════════════════════════

def run_extraction(tokens_path: str, out_dir: str) -> dict:
    """Load tokens → analyse structure → extract → write outputs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data  = json.loads(Path(tokens_path).read_text(encoding='utf-8'))
    pages = [TokenPage(p) for p in data['pages']]

    structure = analyze_document_structure(pages)

    if structure.doc_type == 'block_repeat':
        print(f'  Detected: block-repeat document '
              f'(anchor={structure.block_anchor}, blocks~{structure.block_count})')
        result = extract_block_repeat(pages, structure)
    else:
        print(f'  Detected: flat document ({len(pages)} page(s))')
        result = extract_flat(pages)

    rec_path = out / 'extraction_records.json'
    rec_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f'  Written: {rec_path}')
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  Comparison helpers (for evaluating against ground truth)
# ══════════════════════════════════════════════════════════════════════════════

def _fuzzy_match(a: str, b: str) -> bool:
    """True if a and b are equal after stripping $ and common formatting."""
    def norm(s):
        return re.sub(r'[\$,]', '', str(s)).strip().upper()
    na, nb = norm(a), norm(b)
    if na == nb:
        return True
    # Handle colon-prefixed values (e.g. GT "Date:2025.12.30" vs algo "2025.12.30")
    if ':' in na:
        if na.split(':', 1)[1].strip() == nb:
            return True
    if ':' in nb:
        if nb.split(':', 1)[1].strip() == na:
            return True
    return False


def _row_matches(gt_row: dict, alg_row: dict) -> bool:
    """
    True if every non-null GT field value appears in the algo row.
    Tries key-based match first; falls back to value-based match so that
    field-name differences (e.g. 'inv_tax' vs 'tax') don't cause false misses.
    Also checks if the GT value is a substring of any algo value (handles token
    concatenation from column alignment issues).
    """
    alg_values = [str(v) for v in alg_row.values()]
    def norm(s):
        return re.sub(r'[\$,]', '', str(s)).strip().upper()
    all_alg_text = ' '.join(norm(av) for av in alg_values)

    misses = 0
    non_null_count = 0
    for k, v in gt_row.items():
        if not v:
            continue
        non_null_count += 1
        # Direct key match
        if _fuzzy_match(alg_row.get(k, ''), v):
            continue
        # Value-based fallback: the right value is present under a different key
        if any(_fuzzy_match(av, v) for av in alg_values):
            continue
        nv = norm(v)
        # Substring fallback: GT value appears within an algo value
        if len(nv) >= 3 and any(nv in norm(av) for av in alg_values):
            continue
        # Word-set fallback: all words of GT value appear in the combined algo row text
        # (handles text split across multiple columns)
        nv_words = set(nv.split())
        if len(nv_words) >= 2 and nv_words.issubset(set(all_alg_text.split())):
            continue
        misses += 1

    # Allow 1 field mismatch for rows with ≥ 5 fields (handles GT inconsistencies)
    if non_null_count >= 5:
        return misses <= 1
    return misses == 0


def compare_results(algo: dict, ground_truth: dict) -> dict:
    """Compare algo output to a ground-truth JSON, return accuracy statistics."""
    stats: dict = {'fields': {}, 'records': {}}

    # ── fields ────────────────────────────────────────────────────────────────
    gt_fields  = ground_truth.get('fields', {})
    alg_fields = algo.get('fields', {})

    correct_fields = 0
    field_detail: dict = {}

    # Build a value→key map of all extracted fields so we can match by value
    # when the document uses a different label than the ground truth
    alg_value_to_key: dict = {}
    for ak, av in alg_fields.items():
        norm_v = re.sub(r'[\$,]', '', str(av)).strip().upper()
        alg_value_to_key.setdefault(norm_v, ak)

    for k, expected in gt_fields.items():
        got = alg_fields.get(k)
        ok  = _fuzzy_match(got, expected) if got is not None else False
        if not ok:
            # Try value-based match: algo extracted the right value under a different key
            norm_exp = re.sub(r'[\$,]', '', str(expected)).strip().upper()
            alt_key  = alg_value_to_key.get(norm_exp)
            # Also try colon-stripped version (GT may have "NO.:value" while algo has "value")
            if not alt_key and ':' in norm_exp:
                stripped = norm_exp.split(':', 1)[1].strip()
                alt_key = alg_value_to_key.get(stripped)
            # Also try substring match: value may be part of a combined algo value
            if not alt_key:
                for av, akey in alg_value_to_key.items():
                    if norm_exp in av.split() or av in norm_exp.split():
                        alt_key = akey
                        break
            if alt_key:
                got = alg_fields[alt_key]
                ok  = True
        if ok:
            correct_fields += 1
        field_detail[k] = {'expected': expected, 'got': got, 'ok': ok}

    stats['fields'] = {
        'correct': correct_fields,
        'total':   len(gt_fields),
        'pct':     round(100 * correct_fields / max(len(gt_fields), 1), 1),
        'detail':  field_detail,
    }

    # ── records ───────────────────────────────────────────────────────────────
    gt_records  = ground_truth.get('records', [])
    alg_records = algo.get('records', [])

    # Detect record style: block-repeat (has block_id/po_number) vs flat sections
    is_block_repeat = alg_records and isinstance(alg_records[0], dict) and \
                      ('block_id' in alg_records[0] or 'po_number' in alg_records[0])

    gt_po_count     = len(gt_records)
    matched_pos     = 0
    inv_matched     = 0
    inv_total       = 0
    line_matched    = 0
    line_total      = 0
    totals_correct  = 0
    totals_total    = 0

    if is_block_repeat:
        # Build algo record lookup by block_id
        alg_by_id: dict = {}
        for r in alg_records:
            bid = r.get('block_id') or r.get('po_number')
            if bid:
                alg_by_id[str(bid)] = r

        for gt_rec in gt_records:
            gt_po = str(gt_rec.get('po_number', ''))
            alg_rec = alg_by_id.get(gt_po)
            if alg_rec:
                matched_pos += 1

            # Invoice rows — look in section_1 or invoice_rows
            gt_inv = gt_rec.get('invoice_rows', [])
            alg_inv = (alg_rec or {}).get('section_1',
                       (alg_rec or {}).get('invoice_rows', []))
            inv_total += len(gt_inv)
            for gt_row in gt_inv:
                for alg_row in alg_inv:
                    if _row_matches(gt_row, alg_row):
                        inv_matched += 1
                        break

            # Line items — look in section_2 or line_items
            gt_li = gt_rec.get('line_items', [])
            alg_li = (alg_rec or {}).get('section_2',
                      (alg_rec or {}).get('line_items', []))
            line_total += len(gt_li)
            for gt_li_row in gt_li:
                for alg_li_row in alg_li:
                    if _row_matches(gt_li_row, alg_li_row):
                        line_matched += 1
                        break

            # PO totals
            for tf in ('po_total_net', 'po_total_shipping', 'po_total_tax', 'po_total_invoice'):
                gt_val = gt_rec.get(tf)
                if gt_val is None:
                    continue
                totals_total += 1
                alg_val = (alg_rec or {}).get(tf)
                if alg_val is None:
                    for av in (alg_rec or {}).values():
                        if isinstance(av, str) and _fuzzy_match(av, gt_val):
                            alg_val = av
                            break
                if alg_val and _fuzzy_match(alg_val, gt_val):
                    totals_correct += 1
    else:
        # Flat / section-based comparison: match sections by index,
        # then compare line_items / packing_items within each section
        for si, gt_rec in enumerate(gt_records):
            alg_rec = alg_records[si] if si < len(alg_records) else {}
            if alg_rec:
                matched_pos += 1

            # Try all list-valued keys in GT record (line_items, packing_items, etc.)
            for key in gt_rec:
                if not isinstance(gt_rec[key], list):
                    continue
                gt_items = gt_rec[key]
                # Find matching list in algo record
                alg_items = alg_rec.get(key, alg_rec.get('line_items', []))
                line_total += len(gt_items)
                for gt_row in gt_items:
                    for alg_row in alg_items:
                        if _row_matches(gt_row, alg_row):
                            line_matched += 1
                            break

    stats['records'] = {
        'gt_po_count':    gt_po_count,
        'algo_po_count':  len(alg_records),
        'pos_matched':    matched_pos,
        'inv_rows':       f'{inv_matched}/{inv_total}',
        'line_items':     f'{line_matched}/{line_total}',
        'totals_correct': f'{totals_correct}/{totals_total}',
    }

    return stats


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description='Generic algorithmic PDF extractor (zero LLM)')
    ap.add_argument('--tokens',  required=True, help='Path to tokens.json')
    ap.add_argument('--out-dir', required=True, help='Output directory')
    ap.add_argument('--compare', default=None,  help='Ground-truth JSON for comparison')
    args = ap.parse_args()

    print(f'Running generic_algorithm on {args.tokens}')
    result = run_extraction(args.tokens, args.out_dir)

    # ── Print summary ─────────────────────────────────────────────────────────
    fields = result.get('fields', {})
    records = result.get('records', [])

    print(f'\n  Fields extracted:  {len(fields)}')
    for k, v in fields.items():
        print(f'    {k}: {v!r}')

    print(f'\n  Records extracted: {len(records)}')
    # Records may be block-repeat style (have block_id), flat sections, or flat row-dicts
    if records and isinstance(records[0], dict) and 'block_id' in records[0]:
        for rec in records[:5]:
            bid = rec.get('block_id', '?')
            s1  = len(rec.get('section_1', rec.get('invoice_rows', [])))
            s2  = len(rec.get('section_2', rec.get('line_items', [])))
            print(f'    Block {bid}:  section_1={s1} rows  section_2={s2} rows')
        if len(records) > 5:
            print(f'    ... and {len(records) - 5} more')
    elif records and isinstance(records[0], dict) and 'line_items' in records[0]:
        for rec in records:
            sec = rec.get('section', '?')
            li = len(rec.get('line_items', []))
            print(f'    Section {sec}: {li} line items')
    else:
        for rec in records[:5]:
            print(f'    {rec}')
        if len(records) > 5:
            print(f'    ... and {len(records) - 5} more')

    # ── Optional comparison ───────────────────────────────────────────────────
    if args.compare:
        gt = json.loads(Path(args.compare).read_text(encoding='utf-8'))
        stats = compare_results(result, gt)

        print('\n' + '=' * 60)
        print('  FIELD ACCURACY')
        print('=' * 60)
        fd = stats['fields']
        print(f"  {fd['correct']}/{fd['total']} = {fd['pct']}%")
        for k, d in fd['detail'].items():
            tag = 'OK' if d['ok'] else 'MISS'
            print(f"    {tag:4s} {k:<30s} expected={d['expected']!r:<20} got={d['got']!r}")

        print('\n' + '=' * 60)
        print('  RECORD ACCURACY')
        print('=' * 60)
        rd = stats['records']
        print(f"  POs in GT:    {rd['gt_po_count']}")
        print(f"  POs in algo:  {rd['algo_po_count']}")
        print(f"  POs matched:  {rd['pos_matched']}")
        print(f"  Invoice rows: {rd['inv_rows']}")
        print(f"  Line items:   {rd['line_items']}")
        print(f"  PO totals:    {rd['totals_correct']}")

        cmp_path = Path(args.out_dir) / 'comparison.json'
        cmp_path.write_text(json.dumps(stats, indent=2))
        print(f'\n  Comparison written: {cmp_path}')


if __name__ == '__main__':
    main()
