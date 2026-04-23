"""
classifier.py — Stage 2: Classify a PDF token dict into a document type.

Returns one of:
  "bank_statement"  — Nordea-style account statement with posting rows
  "block_repeat"    — Multi-page doc with repeating anchor blocks (e.g. PO records)
  "flat"            — Single/few-page invoice/form with header + table

Also exposes the structural analysis (anchor detection, repeating-token finder)
so you can inspect what the classifier found.

Standalone usage:
    python -m final_general.classifier tokens.json
"""

import json, re, sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .tokenizer import page_lines
from ..logger.trace import trace

# ── Regex patterns (shared across modules) ────────────────────────────────────

# Matches both MM/DD/YYYY and YYYY-MM-DD formats
DATE_RE   = re.compile(r'^(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}|\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2})$')
AMOUNT_RE = re.compile(r'^\$?[\d,]+\.\d{2}$')
CODE_RE   = re.compile(r'^[A-Z0-9]{2,}[-/]?[A-Z0-9]*$')

# ── TokenPage wrapper ─────────────────────────────────────────────────────────

class TokenPage:
    """Thin wrapper giving spatial queries over one page's words + boxes."""
    @trace
    def __init__(self, d: dict):
        self.page_num = d['page']
        self.words    = d['words']
        self.boxes    = d['boxes']
        self.image_w  = d.get('image_w', 1000)
        self.image_h  = d.get('image_h', 1000)

    @trace
    def tokens_at_y(self, y, tol=8):
        return sorted([(b[0], w, b) for w, b in zip(self.words, self.boxes)
                        if abs(b[1] - y) <= tol], key=lambda t: t[0])

    @trace
    def row_text(self, y, tol=8):
        return ' '.join(w for _, w, _ in self.tokens_at_y(y, tol))

    @trace
    def unique_ys(self, tol=8, y_min=0, y_max=9999):
        raw = sorted({b[1] for b in self.boxes if y_min <= b[1] <= y_max})
        groups = []
        for y in raw:
            if not groups or y - groups[-1] > tol:
                groups.append(y)
        return groups

# ── Document structure dataclass ──────────────────────────────────────────────

@dataclass
class DocStructure:
    doc_type: str           # 'block_repeat' or 'flat'
    block_anchor: list      # token sequence marking each block start
    anchor_x_max: int       # x threshold for accepting anchor occurrence
    block_count: int        # number of detected blocks
    repeating_tokens: set   # boilerplate tokens (page headers/footers)

# ── Repeating-token finder ────────────────────────────────────────────────────

@trace
def find_repeating_tokens(pages: list[TokenPage]) -> set:
    """Tokens at the same position on >=50% of pages (boilerplate)."""
    if len(pages) < 3:
        return set()
    counter = Counter()
    for page in pages:
        seen = set()
        for w, b in zip(page.words, page.boxes):
            key = (w.upper(), b[0] // 20, b[1] // 20)
            if key not in seen:
                counter[key] += 1
                seen.add(key)
    threshold = max(2, len(pages) * 0.5)
    return {k for k, cnt in counter.items() if cnt >= threshold}

# ── Block anchor finder ───────────────────────────────────────────────────────

STOP_WORDS = {'THE','OF','AND','TO','IN','FOR','A','AN','IS','AT','BY',
              'WITH','FROM','OR','BE','AS','ON','NOT','BUT','ARE','WAS'}

@trace
def find_block_anchor(pages, repeating):
    """Discover the repeating left-margin phrase that marks each block start.
    Returns (anchor_words, anchor_x_max, count) or None."""
    if len(pages) < 2:
        return None
    PAGE_Y_STRIDE = 10000
    page_w = max((p.image_w for p in pages), default=1000)
    margin_x = page_w * 0.12
    seq_data = defaultdict(list)

    for pg_idx, page in enumerate(pages):
        y_off = pg_idx * PAGE_Y_STRIDE
        wu = [w.upper() for w in page.words]
        for i in range(len(wu)):
            if page.boxes[i][0] > margin_x:
                continue
            if (wu[i], page.boxes[i][0] // 20, page.boxes[i][1] // 20) in repeating:
                continue
            if re.match(r'^[_\-=]{3,}$', page.words[i]):
                continue
            anchor_y = page.boxes[i][1]
            anchor_x = page.boxes[i][0]
            # Only row-starting tokens (nothing to the left)
            if any(abs(page.boxes[k][1] - anchor_y) <= 8
                   and page.boxes[k][0] < anchor_x for k in range(i)):
                continue
            for length in range(2, 5):
                if i + length > len(wu):
                    break
                if any(page.boxes[j][0] > margin_x + 80
                       for j in range(i, i + length)):
                    break
                seq = tuple(wu[i:i + length])
                following = wu[i + length] if i + length < len(wu) else ''
                seq_data[seq].append((following, anchor_y + y_off))

    min_occ = max(5, len(pages) // 4)
    candidates = []
    for seq, data in seq_data.items():
        if len(data) < min_occ:
            continue
        unique_following = {f for f, _ in data}
        if len(unique_following) < 2:
            continue
        if sum(1 for w in seq if w in STOP_WORDS) / len(seq) > 0.5:
            continue
        non_amount = sum(1 for f, _ in data if not AMOUNT_RE.match(f) and f != '')
        if non_amount / max(len(data), 1) < 0.5:
            continue
        ys = sorted(y for _, y in data)
        gaps = [ys[k + 1] - ys[k] for k in range(len(ys) - 1)]
        median_gap = sorted(gaps)[len(gaps) // 2] if gaps else 0
        score = median_gap * len(unique_following) * len(seq)
        candidates.append((seq, len(data), score))

    if not candidates:
        return None
    candidates.sort(key=lambda x: -x[2])
    for seq, count, _ in candidates:
        if any(sum(c.isalpha() for c in w) > len(w) * 0.5 for w in seq):
            return list(seq), int(margin_x + 80), count
    return None

# ── Main classifier ──────────────────────────────────────────────────────────

@trace
def analyze_structure(pages: list[TokenPage]) -> DocStructure:
    """Full structural analysis returning DocStructure."""
    repeating = find_repeating_tokens(pages)
    result = find_block_anchor(pages, repeating)
    if result:
        anchor_words, anchor_x_max, count = result
        return DocStructure('block_repeat', anchor_words, anchor_x_max,
                            count, repeating)
    return DocStructure('flat', [], 0, 0, repeating)

@trace
def classify_document(td: dict) -> str:
    """Top-level: return 'block_repeat' or 'flat'. No hardcoded document types."""
    if not td.get("pages"):
        return "flat"
    pages = [TokenPage(p) for p in td["pages"]]
    structure = analyze_structure(pages)
    return structure.doc_type

# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    td = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    doc_type = classify_document(td)
    pages = [TokenPage(p) for p in td["pages"]]
    structure = analyze_structure(pages)
    print(f"Type: {doc_type}")
    print(f"Anchor: {structure.block_anchor}")
    print(f"Blocks: {structure.block_count}")
