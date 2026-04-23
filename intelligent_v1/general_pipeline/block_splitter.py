"""block_splitter.py — Generic repeating-section detection.

Some documents (summary bills, batch invoices, remittance runs, delivery
histories) are logically a SEQUENCE of small records glued into one PDF.
Each record starts with a consistent label — `PURCHASE ORDER #: 12345`,
`INVOICE #: ABC`, `TRANSACTION ID: …` — but the concrete label varies by
vendor. This module finds whatever that label turns out to be in a given
document and returns the positions / text-chunks so a downstream LLM can
extract each record independently.

No hardcoded patterns — the detector works off frequency + shape alone:
a line that appears many times, always containing a digit-run, with an
ALL-CAPS label word and a colon, is almost certainly the record-start
marker regardless of vocabulary.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Optional

from .tokenizer import page_lines, page_line_tokens
from ..logger.trace import trace


_DIGIT_RUN = re.compile(r"\d+")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]{2,}")


@trace
def _normalise_line(line: str) -> str:
    """Replace digit runs with `#` so two lines that differ only by ID cluster
    to the same normalised key."""
    return _DIGIT_RUN.sub("#", line).strip()


@trace
def _detect_page_header_lines(
    pages: list[dict], probe_first_n: int = 3, threshold: float = 0.6,
) -> set[str]:
    """Return the set of normalised lines that appear in the TOP few rows
    of most pages. These are the repeating page header (logo / batch
    number / page-of-N banner) that bleed into blocks crossing a page
    boundary and confuse downstream LLM extraction.

    Probe is intentionally narrow (first 3 lines). Looking deeper
    catches legitimate per-record content like column-header rows that
    also happen to repeat on every page — stripping those would destroy
    the LLM's ability to find per-PO fields."""
    if len(pages) < 3:
        return set()
    counts: Counter = Counter()
    for page in pages:
        for line in page_lines(page)[:probe_first_n]:
            norm = _normalise_line(line)
            if norm:
                counts[norm] += 1
    cutoff = max(2, int(len(pages) * threshold))
    return {norm for norm, cnt in counts.items() if cnt >= cutoff}


@trace
def _clean_page_lines(pages: list[dict]) -> list[list[str]]:
    """Return per-page line lists with the repeating page header stripped
    off the top of each page. The stripped lines only come off the
    *beginning* of a page — header-ish content that legitimately appears
    mid-record stays intact."""
    headers = _detect_page_header_lines(pages)
    out: list[list[str]] = []
    for page in pages:
        lines = page_lines(page)
        i = 0
        while i < len(lines) and _normalise_line(lines[i]) in headers:
            i += 1
        out.append(lines[i:])
    return out


@trace
def _is_record_start_candidate(norm: str) -> bool:
    """Heuristic: does this normalised line look like the start of a record?
    Must contain a digit-placeholder (was an ID), a colon (was a label), and
    at least one ALL-CAPS word of length ≥ 3 (labels are typically capitalised
    on business documents)."""
    if "#" not in norm or ":" not in norm:
        return False
    if not (15 <= len(norm) <= 80):
        return False
    words = _WORD.findall(norm)
    caps_words = [w for w in words if w.isupper() and len(w) >= 3]
    return bool(caps_words)


@trace
def detect_section_anchor(pages: list[dict]) -> Optional[dict]:
    """Scan token pages for the single best repeating record-start anchor.

    Returns None when no candidate meets the bar (which is the correct
    answer for single-record documents — the caller should then fall back
    to per-page or whole-doc extraction).

    Otherwise:
        {
          "pattern":  "<normalised line>",       # e.g. "PURCHASE ORDER #: #"
          "positions": [(page_idx, line_idx), …],
          "count":    <int>,
          "pages_spanned": <int>,
        }
    """
    if not pages:
        return None

    # Flat list: (page_idx, line_idx_within_page, original_text, normalised_text)
    flat: list[tuple[int, int, str, str]] = []
    for pi, page in enumerate(pages):
        for li, line in enumerate(page_lines(page)):
            flat.append((pi, li, line, _normalise_line(line)))

    if not flat:
        return None

    counts = Counter(item[3] for item in flat)

    total_pages = len(pages)

    @trace
    def _block_consistency(norm: str) -> float:
        """Return 1 / (1 + std/mean) of block sizes if we split on `norm`.
        A record-start anchor produces uniformly-sized blocks (close to 1.0);
        a mid-record anchor produces blocks whose sizes swing wildly (closer
        to 0). This is the strongest structural signal we have for
        separating start labels from mid-record labels without vocabulary."""
        positions = {(pi, li) for pi, li, _, n in flat if n == norm}
        anchor_indices = sorted(
            i for i, (pi, li, _, _) in enumerate(flat) if (pi, li) in positions
        )
        if len(anchor_indices) < 2:
            return 0.0
        block_lens = []
        for idx, start in enumerate(anchor_indices):
            end = (
                anchor_indices[idx + 1]
                if idx + 1 < len(anchor_indices)
                else len(flat)
            )
            block_lens.append(end - start)
        mean = sum(block_lens) / len(block_lens)
        if mean <= 0:
            return 0.0
        var = sum((b - mean) ** 2 for b in block_lens) / len(block_lens)
        std = var ** 0.5
        return 1.0 / (1.0 + std / mean)

    # Candidates: repeating label-like lines. Score by count × coverage ×
    # block-size-consistency. Consistency is what separates start anchors
    # from mid-record ones: splitting at a start yields equal-sized blocks;
    # splitting mid-record yields blocks whose size pattern matches the
    # record-length distribution but offset, producing much higher variance.
    candidates: list[tuple[str, int, int, float]] = []
    for norm, cnt in counts.items():
        if cnt < 3:
            continue
        if not _is_record_start_candidate(norm):
            continue
        pages_hit = len({pi for pi, _, _, n in flat if n == norm})
        consistency = _block_consistency(norm)
        candidates.append((norm, cnt, pages_hit, consistency))

    if not candidates:
        return None

    @trace
    def _score(c: tuple[str, int, int, float]) -> float:
        norm, cnt, pages_hit, consistency = c
        coverage = pages_hit / max(total_pages, 1)
        # Consistency is the strongest signal we have for separating record-
        # start anchors from mid-record labels (both can repeat ≈ once per
        # record; only the start yields uniformly-sized blocks when used as
        # a split point). Raising it to the 5th power lets a consistency
        # edge of even a few percent overcome a ~20-25 % count advantage
        # from a noisier mid-record candidate.
        return cnt * coverage * (consistency ** 5)

    candidates.sort(key=_score, reverse=True)
    best_norm, best_cnt, best_pages_hit, _ = candidates[0]

    # Require the winner to span at least 40% of pages OR appear more times
    # than the page count (single-PO-per-page docs span 100% of pages; a
    # single-page multi-PO doc has cnt > 1 but pages_hit = 1).
    if best_pages_hit < max(2, int(0.4 * total_pages)) and best_cnt < total_pages:
        return None

    positions = [(item[0], item[1]) for item in flat if item[3] == best_norm]
    return {
        "pattern": best_norm,
        "positions": positions,
        "count": len(positions),
        "pages_spanned": best_pages_hit,
    }


@trace
def split_into_blocks_with_rows(
    pages: list[dict], positions: list[tuple[int, int]]
) -> list[dict]:
    """Like split_into_blocks but each block also carries `rows`, a list
    of per-row token lists (each token is `(x0, word, bbox)`). This is
    what the structural column-aligner consumes — text lines alone throw
    away the x-coordinates it needs."""
    if not positions:
        return []

    # Flat list with both text line AND token row for the same bucket index.
    flat_text: list[tuple[int, int, str]] = []
    flat_rows: list[list[tuple]] = []
    for pi, page in enumerate(pages):
        lines = page_lines(page)
        rows = page_line_tokens(page)
        # page_lines and page_line_tokens both sort by y-bucket — same order.
        # Guard against length mismatch by truncating to shortest.
        n = min(len(lines), len(rows))
        for li in range(n):
            flat_text.append((pi, li, lines[li]))
            flat_rows.append(rows[li])

    pos_set = set(positions)
    anchor_indices = [
        i for i, (pi, li, _) in enumerate(flat_text) if (pi, li) in pos_set
    ]
    anchor_indices.sort()

    blocks: list[dict] = []
    for order, start in enumerate(anchor_indices):
        end = (
            anchor_indices[order + 1]
            if order + 1 < len(anchor_indices)
            else len(flat_text)
        )
        segment_text = flat_text[start:end]
        segment_rows = flat_rows[start:end]
        lines = [s[2] for s in segment_text]
        text = "\n".join(lines)
        anchor_line = lines[0] if lines else ""
        m = _DIGIT_RUN.search(anchor_line)
        block_id = m.group(0) if m else f"block_{order}"
        start_page = segment_text[0][0] if segment_text else 0
        end_page = segment_text[-1][0] if segment_text else start_page
        blocks.append({
            "block_id": block_id,
            "start_page": start_page,
            "end_page": end_page,
            "text": text,
            "lines": lines,
            "rows": segment_rows,
        })
    return blocks


@trace
def split_into_blocks(
    pages: list[dict], positions: list[tuple[int, int]]
) -> list[dict]:
    """Cut the full document text into one block per anchor occurrence.

    Each block spans from its anchor line through the last line before the
    next anchor (or EOF). Returns a list of dicts:
        {
          "block_id":   "<digit run from anchor line or index fallback>",
          "start_page": <page_idx>,
          "end_page":   <page_idx>,
          "text":       "<\\n-joined block text>",
          "lines":      [<str>, …],
        }
    """
    if not positions:
        return []

    # Flat line list mirroring detect_section_anchor
    flat: list[tuple[int, int, str]] = []
    for pi, page in enumerate(pages):
        for li, line in enumerate(page_lines(page)):
            flat.append((pi, li, line))

    pos_set = set(positions)
    anchor_indices = [i for i, (pi, li, _) in enumerate(flat) if (pi, li) in pos_set]
    anchor_indices.sort()

    blocks: list[dict] = []
    for order, start in enumerate(anchor_indices):
        end = (
            anchor_indices[order + 1]
            if order + 1 < len(anchor_indices)
            else len(flat)
        )
        segment = flat[start:end]
        lines = [s[2] for s in segment]
        text = "\n".join(lines)
        # Pull the first digit-run from the anchor line as the block id.
        anchor_line = lines[0] if lines else ""
        m = _DIGIT_RUN.search(anchor_line)
        block_id = m.group(0) if m else f"block_{order}"
        start_page = segment[0][0] if segment else 0
        end_page = segment[-1][0] if segment else start_page
        blocks.append({
            "block_id": block_id,
            "start_page": start_page,
            "end_page": end_page,
            "text": text,
            "lines": lines,
        })
    return blocks


@trace
def build_pseudo_page(lines: list[str]) -> dict:
    """Wrap a list of text lines into the minimum page-dict that
    `page_lines` can read back. Each line becomes one pseudo-token at its
    own y-coordinate so the LLM sees the lines in order with no spatial
    noise. Used to feed a block into `phase_refine_canonical` unchanged."""
    words: list[str] = []
    boxes: list[list[int]] = []
    y = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        words.append(line)
        boxes.append([0, y, 100, y + 10])
        y += 20
    return {
        "page": 1,
        "words": words,
        "boxes": boxes,
        "image_w": 1000,
        "image_h": max(y, 100),
        "rotation": 0,
    }
