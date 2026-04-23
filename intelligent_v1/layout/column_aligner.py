"""column_aligner.py — positional extraction of money-column rows.

Many business documents print a tight horizontal row of numbers under a
header row of labels (e.g. `NET AMOUNT | SHIPPING | TAX | TOTAL`). Small
LLMs frequently map values to the wrong column because they rely on
label-proximity heuristics rather than actual column alignment. This
module does the alignment *structurally*:

1. Scan each row of token tuples `(x, word, bbox)` looking for one that
   looks like a column header — a row with multiple tokens whose labels
   contain canonical-field-ish words AND whose boxes are evenly spread
   across the page.
2. Record each header token's horizontal centre.
3. Read the next row of tokens and bucket each one into the column whose
   header centre it's closest to.
4. Return a `{header_label: concatenated_value}` dict for that row.

Then downstream code can map the returned header labels → canonical
field keys using the existing `_key_score` mapper (which already knows
how to connect 'SHIPPING' → shipping, 'TAX' → tax, etc.).

No hardcoded column names — the header-row detection uses generic
shape-of-document signals (multi-token, reasonably spread, mostly
letters above mostly numerics on the following row).
"""
from __future__ import annotations

import re
from typing import Any
from ..logger.trace import trace


_NUMERIC_RE = re.compile(r"^[\$\s]*-?[\d,]+\.?\d*$")
_ALPHA_RE = re.compile(r"[A-Za-z]")


def _is_numeric_token(word: str) -> bool:
    return bool(_NUMERIC_RE.match(word.strip()))


def _is_label_token(word: str) -> bool:
    """Header tokens are mostly-alpha and have at least 2 letters."""
    letters = sum(1 for c in word if c.isalpha())
    return letters >= 2 and letters / max(len(word), 1) >= 0.6


@trace
def _row_is_money_header(row: list[tuple]) -> bool:
    """Does this row look like a money-column header?

    Signals:
      • ≥ 3 tokens
      • ≥ 3 of them are label-like (alpha words, not numbers)
      • AT LEAST 3 DISTINCT label tokens — excludes decoy rows like
        `EA EA EA EA EA EA` which are the UoM column repeating across
        many data rows at similar x-positions.
      • The left-right spread covers at least 400 px (proxy for "these
        tokens actually represent distinct columns, not a dense clump").
      • ≤ 1 numeric token — real header rows are mostly-alphabetic.
        A data row like "3 BX OF 10 EA 31720 SPIGOT FOR IGLOO 59.900"
        has many alpha tokens BUT also multiple numerics; this filter
        rejects it so we don't mistake a data row for a header.
      • The FOLLOWING row (checked by caller) contains at least 2 numeric
        tokens.
    """
    if len(row) < 3:
        return False
    label_tokens = [t for t in row if _is_label_token(t[1])]
    if len(label_tokens) < 3:
        return False
    distinct_labels = {t[1].lower() for t in label_tokens}
    if len(distinct_labels) < 3:
        return False
    numeric_tokens = [t for t in row if _is_numeric_token(t[1])]
    if len(numeric_tokens) > 1:
        return False  # rows with multiple numerics aren't headers
    xs = [t[0] for t in row]
    if max(xs) - min(xs) < 400:
        return False
    return True


def _row_numeric_count(row: list[tuple]) -> int:
    return sum(1 for _, w, _ in row if _is_numeric_token(w))


@trace
def _merge_adjacent_label_tokens(row: list[tuple]) -> list[tuple]:
    """Collapse touching label tokens into one column label so
    'NET' + 'AMOUNT' → 'NET AMOUNT' (still one column). Two tokens are
    'touching' if their boxes are within 25 px of each other and both
    are label-like. Keeps numeric tokens untouched."""
    if not row:
        return row
    merged: list[tuple] = []
    for tok in row:
        if not merged:
            merged.append(tok)
            continue
        prev_x, prev_w, prev_b = merged[-1]
        x, w, b = tok
        gap = x - prev_b[2]
        if (
            _is_label_token(prev_w)
            and _is_label_token(w)
            and gap < 25
        ):
            merged_box = [
                min(prev_b[0], b[0]),
                min(prev_b[1], b[1]),
                max(prev_b[2], b[2]),
                max(prev_b[3], b[3]),
            ]
            merged[-1] = (prev_x, f"{prev_w} {w}", merged_box)
        else:
            merged.append(tok)
    return merged


@trace
def align_block_columns(rows: list[list[tuple]]) -> list[dict]:
    """Find every column-aligned row-pair in a block. Returns a list of
    `{"header_labels": [...], "values": {label: value}}` dicts, one per
    detected pair. Most blocks yield at most one — the invoice-row line
    with NET / SHIPPING / TAX / TOTAL — but bills-of-lading and
    multi-invoice pages can have two or three.

    Skips any header row whose next row isn't mostly numeric (so plain
    prose tables don't register as money rows)."""
    results: list[dict] = []

    for ri, row in enumerate(rows):
        if not _row_is_money_header(row):
            continue
        # The next non-empty row is the data row
        data_row: list[tuple] | None = None
        for rj in range(ri + 1, min(ri + 3, len(rows))):
            if rows[rj] and _row_numeric_count(rows[rj]) >= 2:
                data_row = rows[rj]
                break
        if not data_row:
            continue

        header = _merge_adjacent_label_tokens(row)
        header_centres = [
            (((b[0] + b[2]) / 2), w, b) for _, w, b in header
            if _is_label_token(w)
        ]
        if len(header_centres) < 2:
            continue

        assignments: dict[str, list[str]] = {}
        for _, dw, db in data_row:
            if not _is_numeric_token(dw):
                continue
            dc = (db[0] + db[2]) / 2
            best = min(header_centres, key=lambda h: abs(h[0] - dc))
            assignments.setdefault(best[1], []).append(dw)

        if assignments:
            results.append({
                "header_labels": [w for _, w, _ in header_centres],
                "values": {k: " ".join(v) for k, v in assignments.items()},
            })

    return results


# ── Line-item row extraction (multi-row, structural only) ──────────────────

def _row_has_any_numeric(row: list[tuple]) -> bool:
    return any(_is_numeric_token(w) for _, w, _ in row)


def _row_numeric_count(row: list[tuple]) -> int:
    return sum(1 for _, w, _ in row if _is_numeric_token(w))


def _row_x_range(row: list[tuple]) -> tuple[float, float]:
    if not row:
        return (0.0, 0.0)
    xs0 = [b[0] for _, _, b in row]
    xs1 = [b[2] for _, _, b in row]
    return (min(xs0), max(xs1))


@trace
def _columns_match_pattern(
    row: list[tuple], column_centres: list[float], tol: float = 70.0,
) -> int:
    """How many of the given column centres have at least one token in
    `row` within `tol` pixels? Data values (stock numbers, prices)
    tend to sit slightly offset from header label centres — the label
    is often left-aligned inside its column while the data right-aligns
    to the column boundary. A ±70 px tolerance picks up typical PO
    column widths without merging columns that ought to stay distinct."""
    if not row or not column_centres:
        return 0
    hits = 0
    for c in column_centres:
        for _, _, b in row:
            mid = (b[0] + b[2]) / 2
            if abs(mid - c) <= tol:
                hits += 1
                break
    return hits


@trace
def _detect_data_row_cluster(
    rows: list[list[tuple]], min_run: int = 3,
) -> tuple[int, int, list[float]] | None:
    """Find a run of consecutive rows that look like a line-item data
    table — same column layout, multiple numeric tokens per row. Used
    when the header-label-based detection fails because the main
    header row is missing or mis-tokenised (e.g. Forestry, whose
    'QUANTITY / DESCRIPTION / UNIT PRICE' header never makes it
    through OCR).

    Returns `(start_idx, end_idx_exclusive, column_centres)` or None.

    Algorithm: for each position i, consider the next `min_run` rows
    as a potential data cluster. Each row must have ≥ 2 numeric tokens
    AND all of them must sit near (±70px) the same x-centres across
    rows. The cluster's column centres are the MEDIAN x-centre of each
    column position across the cluster's rows.
    """
    if len(rows) < min_run:
        return None

    @trace
    def _numeric_centres(row):
        # Return numeric-token centres sorted RIGHT-TO-LEFT. The
        # rightmost numeric (often UNIT PRICE) is typically the most
        # consistently-aligned across rows in a PO line-item table,
        # while the leftmost (quantity / line number) varies because
        # quantities are strings of different widths. Right-aligned
        # indexing ensures we compare like columns across rows.
        return sorted(
            ((b[0] + b[2]) / 2)
            for _, w, b in row if _is_numeric_token(w)
        )[::-1]

    i = 0
    while i < len(rows) - min_run + 1:
        row_centres: list[list[float]] = []
        row_indices: list[int] = []
        j = i
        # Allow up to 2 consecutive rows with <2 numerics inside the
        # cluster — typical for PO line items where each entry spans
        # a data row (qty/stock#/price) plus 1-2 continuation rows
        # (description wrap, extended-cost line). Break when the gap
        # exceeds the tolerance.
        consecutive_gap = 0
        while j < len(rows):
            centres = _numeric_centres(rows[j])
            if len(centres) >= 2:
                row_centres.append(centres)
                row_indices.append(j)
                consecutive_gap = 0
                j += 1
            else:
                consecutive_gap += 1
                if consecutive_gap > 2:
                    break
                j += 1

        if len(row_centres) >= min_run:
            # Anchor on the RIGHTMOST column (col 0 in right-to-left
            # sort). In PO line-item tables the rightmost numeric is
            # almost always UNIT PRICE (or TOTAL), and its x-position
            # is the most consistent across rows. Use its median as
            # the cluster's defining column, then DROP rows whose
            # rightmost numeric falls far from that median — those
            # are prose / footer lines whose numerics happen to land
            # elsewhere on the page (e.g. Forestry's "41 CFR 250.4"
            # disclaimer row).
            col0_xs = [rc[0] for rc in row_centres]
            col0_sorted = sorted(col0_xs)
            col0_median = col0_sorted[len(col0_sorted) // 2]
            kept: list[tuple[int, list[float]]] = []
            for idx, centres in zip(row_indices, row_centres):
                if abs(centres[0] - col0_median) <= 80:
                    kept.append((idx, centres))

            if len(kept) >= min_run:
                kept_centres = [c for _, c in kept]
                # For the remaining (inlier) rows, derive column
                # medians — once per column position — but only for
                # columns present across ≥ 50% of rows. That way a
                # spurious numeric in ONE row doesn't push the median
                # around, and it's fine for some rows to have more
                # numerics than others.
                min_cols = min(len(rc) for rc in kept_centres)
                column_medians: list[float] = []
                if min_cols >= 2:
                    for col in range(min_cols):
                        col_xs = sorted(rc[col] for rc in kept_centres)
                        median = col_xs[len(col_xs) // 2]
                        outliers = sum(1 for x in col_xs if abs(x - median) > 80)
                        if outliers / len(col_xs) > 0.4:
                            # Column too noisy to trust — stop here
                            # but keep the reliable columns we DID
                            # find. A 1-2 column anchor is still
                            # useful for UNIT PRICE extraction.
                            break
                        column_medians.append(median)
                if len(column_medians) >= 2:
                    column_medians.sort()
                    kept_start = kept[0][0]
                    kept_end = kept[-1][0] + 1

                    # Extend the cluster backwards. Some data rows near
                    # the TOP of the table may have been excluded from
                    # the initial scan because they contain spurious
                    # numerics in the description column (e.g. Forestry
                    # rows with "5 GALLON" / "400 SERIES"), which
                    # inflate col 1's outlier count and cause the
                    # cluster to start mid-table. Any row whose rightmost
                    # numeric sits within 80 px of the anchor column
                    # IS a data row regardless of what its other
                    # numerics look like. Walk backwards and include.
                    anchor_x = column_medians[-1]
                    ext_start = kept_start
                    scan = kept_start - 1
                    while scan >= 0:
                        row = rows[scan]
                        if not row:
                            scan -= 1
                            continue
                        row_numerics = sorted(
                            ((b[0] + b[2]) / 2)
                            for _, w, b in row if _is_numeric_token(w)
                        )
                        if not row_numerics:
                            # Allow at most one empty intervening row
                            # (description continuation).
                            if ext_start - scan > 2:
                                break
                            scan -= 1
                            continue
                        rightmost = row_numerics[-1]
                        if abs(rightmost - anchor_x) <= 80:
                            ext_start = scan
                            scan -= 1
                        else:
                            break
                    kept_start = ext_start
                    return (kept_start, kept_end, column_medians)
        i += 1
    return None


@trace
def extract_line_item_rows(rows: list[list[tuple]]) -> list[dict]:
    """Find a multi-row table and emit one `{column_label: value}` dict
    per data row. **Purely structural** — no hardcoded column names or
    end-marker phrases.

    How it works:
      1. Score every candidate row (≥3 label-like tokens, spread ≥400px)
         by how many of the next ~8 rows contain numeric tokens whose
         x-centres coincide with the candidate's header column centres.
         Pick the single highest-scoring candidate document-wide —
         NOT the first match. Every page typically has a few row
         patterns that superficially look like headers (Terms / Ship Via,
         Bill To / Instructions), but only one leads into a real
         line-item table.
      2. If the row immediately below the winner also scores as a
         header (≥3 label tokens at similar x-centres), merge the two
         (they're a two-row stacked header like "LINE / NO." or
         "QUANTITY / ORDERED").
      3. Walk rows below, emitting one item per numeric-aligned row and
         treating text-only rows as description continuations.
    """
    # ── 1. Score every candidate row, pick the best ──────────────────
    # Line-item tables are structurally denser than any other header-like
    # row in a typical document:
    #   • The header has 4+ distinct column labels (otherwise a `Terms /
    #     Ship Via / Other1` three-column strip can outscore the real
    #     line-item header).
    #   • Its data rows have ≥ 2 numeric tokens aligned to ≥ 3 of the
    #     header's column centres.
    # The scoring counts how many such confirming rows follow the
    # candidate, capped by running into two consecutive non-matching rows
    # (natural end-of-table). Consecutive label-only continuation rows
    # (stacked two-row headers like "LINE / NO." + "QUANTITY / ORDERED")
    # are SKIPPED rather than counted as empty — otherwise the streak
    # trips before the data rows below are ever seen.
    # Build VIRTUAL header candidates — a single row OR the union of
    # up to 3 consecutive mostly-label rows. The second case rescues
    # documents like Forestry where the column headers "QUANTITY",
    # "STOCK #", "DESCRIPTION", "UNIT PRICE" render at different
    # y-positions and pdfplumber buckets them into separate rows,
    # so no individual row has ≥ 3 labels with a wide spread.
    virtual_candidates: list[tuple[int, list[tuple]]] = []
    for i, row in enumerate(rows):
        merged_single = _merge_adjacent_label_tokens(row)
        if _row_is_money_header(merged_single):
            virtual_candidates.append((i, merged_single))
        # Also try merging with the next 1-2 label-only rows to form
        # a virtual header. Only consider pure-label continuations to
        # keep data rows out.
        for span in (2, 3):
            if i + span > len(rows):
                break
            combined: list[tuple] = []
            ok_chain = True
            for k in range(i, i + span):
                rk = rows[k]
                if not rk:
                    ok_chain = False
                    break
                numeric_here = sum(1 for _, w, _ in rk if _is_numeric_token(w))
                label_here = sum(1 for _, w, _ in rk if _is_label_token(w))
                if numeric_here > 0 or label_here == 0:
                    ok_chain = False
                    break
                combined.extend(_merge_adjacent_label_tokens(rk))
            if not ok_chain:
                break
            if _row_is_money_header(combined):
                virtual_candidates.append((i, combined))

    best_idx = -1
    best_tokens: list[tuple] | None = None
    best_score = 0.0
    for i, merged in virtual_candidates:
        label_count = sum(1 for _, w, _ in merged if _is_label_token(w))
        if label_count < 4:
            continue
        centres = [
            ((b[0] + b[2]) / 2)
            for _, w, b in merged if _is_label_token(w)
        ]

        # Score by walking rows below, counting confirming data rows
        # (≥3 align + ≥2 numerics) and bailing when we hit a run of
        # rows that look like end-of-table. Layouts like Choctaw put a
        # long disclaimer block between the header and the first data
        # row, so we skip label-only prose AND tolerate more "empty"
        # rows before the first data row than after.
        confirmed = 0
        empty_streak = 0
        saw_data = False
        for rj in range(i + 1, min(i + 80, len(rows))):
            if not rows[rj]:
                continue
            align = _columns_match_pattern(rows[rj], centres)
            num_count = _row_numeric_count(rows[rj])
            if num_count == 0:
                lc_raw = sum(1 for _, w, _ in rows[rj] if _is_label_token(w))
                if lc_raw >= 2:
                    # Prose / label-only row — don't count as empty.
                    continue
            if align >= 3 and num_count >= 2:
                confirmed += 1
                saw_data = True
                empty_streak = 0
            else:
                empty_streak += 1
                # Tolerant before first data row (prose boilerplate),
                # stricter after (end-of-table signal).
                if saw_data and empty_streak >= 2:
                    break
                if not saw_data and empty_streak >= 10:
                    break
        # Score weights confirmed rows heavily, with a mild tiebreaker
        # on label count so a 6-column line-item header beats a 4-column
        # decoy when both have the same data-row count.
        score = confirmed + 0.1 * label_count
        if confirmed >= 2 and score > best_score:
            best_score = score
            best_idx = i
            best_tokens = merged

    @trace
    def _cluster_fallback() -> list[dict]:
        """Header-free fallback: detect a cluster of consecutive data
        rows with consistent numeric column x-positions. Used when no
        label-based header wins (Forestry) AND as a backup when the
        label path picked a prose candidate that yields zero items.

        Some layouts split one logical line item across two physical
        rows: a MAIN row (qty / stock# / description / unit_price,
        multiple numerics) followed by a CONTINUATION row (SKU code +
        'EXTENDED COST' + total_price, a single numeric). We detect
        this by numeric-count per row and MERGE continuation rows
        into the preceding main row under a virtual ``col_total``
        key — downstream mapping turns that into ``total_price`` via
        value-shape scoring.
        """
        cluster = _detect_data_row_cluster(rows, min_run=3)
        if cluster is None:
            return []
        start, end, column_centres = cluster
        # When the cluster exposes the document's tabular structure
        # positionally, we know the RIGHTMOST column is the unit-price
        # column (the anchor in _detect_data_row_cluster — all data
        # rows align their rightmost numeric there). We ALSO know
        # continuation rows (single-numeric, usually "EXTENDED COST
        # N.NN") carry the total_price for the preceding main row.
        # Build raw items directly in canonical-key terms so the
        # mapper can't get confused about which column is which.
        items: list[dict] = []
        anchor_x = column_centres[-1]  # sorted ascending → rightmost

        @trace
        def _row_numerics(row):
            return [
                (b, w) for _, w, b in row if _is_numeric_token(w)
            ]

        for rj in range(start, end):
            row = rows[rj]
            if not row:
                continue
            numerics = _row_numerics(row)
            # Single-numeric continuation row: attach its numeric as
            # TOTAL_PRICE to the previous main item.
            if len(numerics) == 1 and items:
                text_tokens = [
                    w for _, w, _ in row
                    if not _is_numeric_token(w)
                ]
                num_val = numerics[0][1]
                items[-1].setdefault("total_price", num_val)
                if text_tokens:
                    prev_desc = items[-1].get("item_description", "")
                    items[-1]["item_description"] = (
                        prev_desc + " " + " ".join(text_tokens)
                    ).strip()
                continue
            # Pure-text row (no numerics) — append to previous item's
            # description.
            if not numerics:
                if items:
                    text_tokens = [w for _, w, _ in row]
                    if text_tokens:
                        prev_desc = items[-1].get("item_description", "")
                        items[-1]["item_description"] = (
                            prev_desc + " " + " ".join(text_tokens)
                        ).strip()
                continue
            # Main data row: split into quantity (leftmost numeric),
            # unit_price (rightmost numeric = anchor column), and
            # item_description (everything else).
            item: dict[str, str] = {}
            # Pick quantity = leftmost numeric token. For layouts
            # like "10 CTN OF 2 EA" the leftmost IS the quantity
            # (10); subsequent numerics in the qty phrase (2) are
            # noise from unit-of-measure packaging.
            sorted_num_by_x = sorted(numerics, key=lambda nb: nb[0][0])
            qty_tok = sorted_num_by_x[0][1]
            item["quantity"] = qty_tok
            # unit_price = rightmost numeric within tolerance of the
            # anchor column. Fall back to the rightmost numeric if
            # no anchor match (covers degenerate cases).
            unit_price_tok = None
            for b, w in sorted(numerics, key=lambda nb: -nb[0][0]):
                mid = (b[0] + b[2]) / 2
                if abs(mid - anchor_x) <= 80:
                    unit_price_tok = w
                    break
            if unit_price_tok is None:
                unit_price_tok = sorted(numerics, key=lambda nb: -nb[0][0])[0][1]
            item["unit_price"] = unit_price_tok
            # item_description = every non-numeric word in row order.
            desc_tokens = [w for _, w, _ in row if not _is_numeric_token(w)]
            if desc_tokens:
                item["item_description"] = " ".join(desc_tokens)
            items.append(item)
        return items

    if best_idx < 0 or best_tokens is None:
        return _cluster_fallback()

    header_idx = best_idx
    header_tokens = list(best_tokens)
    column_centres = [
        ((b[0] + b[2]) / 2)
        for _, w, b in header_tokens if _is_label_token(w)
    ]

    # ── 2. Skip any stacked-label continuation rows ────────────────
    # Two-line headers like "LINE / NO." "QUANTITY / ORDERED" show up as
    # a label-heavy row immediately below the header. We keep the first
    # row's column centres (they represent the logical columns) and just
    # bump header_idx past the continuation so the data walk starts on
    # the real data rows below. No column-centre merging — two stacked
    # labels for ONE column should collapse to ONE centre, not two.
    while header_idx + 1 < len(rows):
        next_row = rows[header_idx + 1]
        next_merged = _merge_adjacent_label_tokens(next_row)
        next_labels = [w for _, w, _ in next_merged if _is_label_token(w)]
        next_numerics = [w for _, w, _ in next_merged if _is_numeric_token(w)]
        if len(next_labels) >= 2 and not next_numerics:
            header_idx += 1
        else:
            break

    if not column_centres:
        return []

    columns = [
        (((b[0] + b[2]) / 2), w, b)
        for _, w, b in header_tokens
        if _is_label_token(w)
    ]
    if len(columns) < 2:
        return []

    # ── 3. Walk rows below the header, emit items ────────────────────
    items: list[dict] = []
    # Track which column ends up with the MOST text across data rows —
    # that's the description column, identified by behaviour not name.
    text_token_count: dict[str, int] = {w: 0 for _, w, _ in columns}
    # Default to whichever column has the LONGEST header label; in
    # most business-document tables the description column has the
    # fullest label (e.g. "PRODUCT AND DESCRIPTION" vs "LINE", "QTY").
    # Once data-driven `text_token_count` accumulates real text token
    # counts this preference gets overridden naturally.
    default_desc_col = max(
        (w for _, w, _ in columns), key=len
    ) if columns else None

    # Stop after several consecutive unaligned rows (classic totals /
    # summary dropoff). We're tolerant here because the block between
    # the header and the first item may contain boilerplate prose.
    empty_streak = 0
    saw_any_item = False

    for row in rows[header_idx + 1:]:
        if not row:
            continue
        align = _columns_match_pattern(row, column_centres)
        numeric_hits = _row_numeric_count(row)

        # Label-only prose rows (disclaimer paragraphs, email lines,
        # multi-word sentences) sit between the header and the first
        # data row in some layouts. Skip them rather than counting
        # them as end-of-table evidence.
        if numeric_hits == 0:
            raw_label_count = sum(
                1 for _, w, _ in row if _is_label_token(w)
            )
            if raw_label_count >= 2:
                if saw_any_item:
                    # After the first item, a label-only row is a
                    # description continuation — handled below by the
                    # is_new_item branch.
                    pass
                else:
                    continue  # prose before first item — skip

        if align == 0 and numeric_hits == 0:
            empty_streak += 1
            # Before any item has been emitted we tolerate long empty
            # runs (boilerplate blocks between the header and the first
            # data row are common in real POs — e.g. Choctaw has ~15
            # lines of disclaimer between the column header and the
            # first product row). After we start emitting items, a
            # streak of 2 usually signals end-of-table (totals).
            threshold = 2 if saw_any_item else 25
            if empty_streak >= threshold:
                break
            continue

        # Structural terminator: a row that has ONE numeric token and ≥ 3
        # word tokens AND sits well LEFT of the header column block (i.e.
        # a summary line like "Purchase Total: 10686.51"). Detect purely
        # positionally.
        if numeric_hits == 1 and align == 1:
            row_left = row[0][2][0] if row else 0
            header_left = column_centres[0] if column_centres else 0
            if row_left < header_left - 100:
                break

        empty_streak = 0

        # Assign each token to its closest header column
        assignments: dict[str, list[str]] = {}
        for _, w, b in row:
            centre = (b[0] + b[2]) / 2
            best = min(columns, key=lambda c: abs(c[0] - centre))
            assignments.setdefault(best[1], []).append(w)

        # New item vs description-continuation?
        is_new_item = numeric_hits >= 1 and align >= 2
        if not is_new_item:
            if items:
                # Treat as continuation of the previous item — append
                # text tokens to the description column (auto-detected
                # by behaviour once we've seen a few items; defaulting
                # to the header-label-with-longest-text while we're
                # still early).
                if any(text_token_count.values()):
                    desc_col = max(text_token_count, key=text_token_count.get)
                elif default_desc_col is not None:
                    desc_col = default_desc_col
                else:
                    desc_col = max(
                        assignments, key=lambda k: len(assignments[k]),
                    )
                appended = " ".join(
                    tok
                    for toks in assignments.values()
                    for tok in toks
                    if not _is_numeric_token(tok)
                )
                if appended:
                    prev = items[-1].get(desc_col, "")
                    items[-1][desc_col] = (prev + " " + appended).strip()
            # Don't emit a row with zero numerics as a standalone item —
            # that's how stray separators like "*****" would leak in.
            continue

        # Commit as a new item
        item_value = {k: " ".join(v) for k, v in assignments.items()}
        items.append(item_value)
        saw_any_item = True
        # Count non-numeric tokens per column to learn the description col
        for col_label, toks in assignments.items():
            text_tokens = sum(1 for t in toks if not _is_numeric_token(t))
            text_token_count[col_label] = (
                text_token_count.get(col_label, 0) + text_tokens
            )

    # If the header-based walk produced no items (e.g. the scorer
    # picked a prose-heavy decoy "header" like an address block),
    # fall through to the cluster detector.
    if not items:
        return _cluster_fallback()

    return items


@trace
def line_items_to_canonical(
    raw_items: list[dict],
    canonical_keys: list[str],
    canonical_types: dict[str, str] | None = None,
) -> list[dict]:
    """Map each raw-column dict (e.g. `{'DESCRIPTION': 'COOLER...',
    'UNIT PRICE': '9.54', 'AMOUNT': '228.96'}`) onto canonical keys.

    Mapping runs in three passes, best-signal-first:
      1. `_key_score` on column labels (handles exact / token-overlap
         matches like "DESCRIPTION" → item_description).
      2. **Value-shape matching** using `canonical_types` — e.g. for
         a `quantity` field typed `integer`, prefer the remaining
         source column whose sample value is a small whole number
         (`600`) over one that's a long dollar-and-cents decimal
         (`6,252.00`). This is the single biggest lift for
         abbreviated headers like "Qty" / "Rate" / "Amount" where the
         LLM label-match is inconsistent.
      3. `_llm_match_unmatched` for anything still unclaimed.

    Purely structural — no hardcoded vocabulary."""
    if not raw_items or not canonical_keys:
        return []
    from ..layout.profile_builder import (
        _key_score, _value_type_score, _llm_match_unmatched,
    )
    canonical_types = canonical_types or {}

    # ── Pass 1: combined key-score + value-type score ──────────────
    # We add the value-type score of the SAMPLE row so that a label
    # with good token overlap but wrong value shape (e.g. Choctaw's
    # "PRICE" column which contains "EA COOLER..." text) loses to a
    # label with weaker label-match but a numeric value (e.g. "UNIT"
    # containing "9.54" for the unit_price field). Matches how the
    # canonical mapper `map_to_schema` has always worked — applying it
    # here so line-item mapping is consistent with header mapping.
    sample = raw_items[0]
    label_to_ck: dict[str, str] = {}
    used_labels: set[str] = set()
    remaining_cks: list[str] = []
    for ck in canonical_keys:
        ct = canonical_types.get(ck, "string")
        best_label: str | None = None
        best_score = 0.0
        for raw_label in sample:
            if raw_label in used_labels:
                continue
            ks = _key_score(raw_label, ck)
            raw_value = str(sample[raw_label] or "").strip()
            vs = _value_type_score(raw_value, ct) if raw_value else 0.0

            # Integer vs currency/float discriminator. `_value_type_score`
            # treats any numeric-shaped string the same, but quantities
            # (integer type) are almost always whole-number strings like
            # "600" while unit_price / total_price are decimal strings
            # like "10.42" or "6,252.00". Bias the score toward the
            # shape that matches the canonical type so `quantity` can't
            # claim Amount when Qty is also available.
            shape_bonus = 0.0
            cleaned = raw_value.replace(",", "").replace("$", "").strip()
            if cleaned:
                try:
                    f = float(cleaned)
                    is_integer_shape = (
                        f == int(f) and "." not in cleaned
                    )
                    has_decimal = "." in cleaned
                    if ct == "integer" and is_integer_shape:
                        shape_bonus = 0.25
                    elif ct == "integer" and has_decimal:
                        shape_bonus = -0.25  # penalise currency-shaped value
                    elif ct in ("currency", "float") and has_decimal:
                        shape_bonus = 0.15
                    elif ct in ("currency", "float") and is_integer_shape:
                        shape_bonus = -0.1  # currency field shouldn't pick bare integer
                except ValueError:
                    pass

            # Double-weight vs so the sample VALUE outweighs token
            # overlap for numeric canonical keys — "PRICE" column
            # filled with "EA COOLER…" loses to "UNIT" filled with
            # "9.54" for a currency canonical key.
            total = min(1.0, ks + 2.0 * vs + shape_bonus)
            if total > best_score and total >= 0.3:
                best_score = total
                best_label = raw_label
        if best_label is not None:
            label_to_ck[best_label] = ck
            used_labels.add(best_label)
        else:
            remaining_cks.append(ck)

    # ── Pass 2: value-shape matching ───────────────────────────────
    # For remaining canonical keys whose type is numeric/date, look at
    # the SAMPLE VALUES of unclaimed columns and pick the one whose
    # shape matches the canonical type. Uses existing `_value_type_score`
    # plus simple numeric-shape tie-breakers (integer vs decimal,
    # magnitude).
    still_remaining: list[str] = []
    for ck in remaining_cks:
        ct = canonical_types.get(ck, "string")
        if ct == "string":
            still_remaining.append(ck)
            continue
        candidates: list[tuple[str, float, str]] = []
        for raw_label in sample:
            if raw_label in used_labels:
                continue
            raw_value = str(sample[raw_label] or "").strip()
            if not raw_value:
                continue
            score = _value_type_score(raw_value, ct)
            if score <= 0:
                continue
            # Extra signal for integer vs float distinction:
            # quantities are typically whole integers, prices decimals.
            cleaned = raw_value.replace(",", "").replace("$", "").strip()
            try:
                f = float(cleaned)
                is_integer_shape = (f == int(f))
            except ValueError:
                is_integer_shape = False
            bonus = 0.0
            if ct == "integer" and is_integer_shape:
                bonus = 0.3
            elif ct in ("currency", "float") and not is_integer_shape:
                bonus = 0.2
            candidates.append((raw_label, score + bonus, raw_value))
        candidates.sort(key=lambda x: -x[1])
        if candidates:
            best_label = candidates[0][0]
            label_to_ck[best_label] = ck
            used_labels.add(best_label)
        else:
            still_remaining.append(ck)

    # ── Pass 3: LLM-assisted mapping for whatever's left ───────────
    if still_remaining:
        available = [lab for lab in sample if lab not in used_labels]
        try:
            llm_map = _llm_match_unmatched(still_remaining, available, sample)
        except Exception:
            llm_map = {}
        for ck, lab in llm_map.items():
            if lab and lab not in used_labels and ck in still_remaining:
                label_to_ck[lab] = ck
                used_labels.add(lab)

    # ── Apply the learned mapping to every row ──────────────────────
    # For numeric-typed canonical fields, extract ONLY the numeric
    # substring from the raw cell value. A structural column that
    # captured "600T 104.020" should land 104.020 in `unit_price`,
    # not the prose-plus-number soup — otherwise downstream
    # math-fix and confidence-scoring see a None after float()
    # fails. Prefer the LAST numeric-looking token (typical
    # right-aligned money columns put the numeric at the end).
    import re as _re
    numeric_types_set = {"currency", "float", "integer"}

    @trace
    def _extract_numeric(value: str) -> str:
        tokens = _re.findall(r"-?\d[\d,]*\.?\d*", value)
        if not tokens:
            return value
        # Return the longest numeric token (handles cases where a
        # stray "1" sneaks in alongside "104.020" — length picks the
        # real value). Ties broken by later-in-string.
        return max(tokens, key=lambda t: (len(t.replace(",", "")), value.index(t)))

    mapped: list[dict] = []
    for raw in raw_items:
        item: dict[str, str | None] = {k: None for k in canonical_keys}
        for raw_label, raw_value in raw.items():
            ck = label_to_ck.get(raw_label)
            if ck is not None and item.get(ck) is None:
                if canonical_types.get(ck) in numeric_types_set:
                    raw_str = str(raw_value or "").strip()
                    item[ck] = _extract_numeric(raw_str) if raw_str else None
                else:
                    item[ck] = raw_value
        mapped.append(item)
    return mapped


# ── Canonical-key matching ──────────────────────────────────────────────────

@trace
def assign_column_values_to_canonical(
    aligned: list[dict], canonical_keys: list[str]
) -> dict[str, str]:
    """For each canonical key, pick the aligned-column whose header label
    best matches it (via the existing generic key-score matcher). Returns
    `{canonical_key: value}` — only fields we could confidently assign.

    Uses the same `_key_score` used elsewhere in the pipeline so 'NET
    AMOUNT' → subtotal, 'SHIPPING' → shipping, 'TAX' → tax, 'TOTAL' →
    total, etc., without any per-document vocabulary."""
    if not aligned or not canonical_keys:
        return {}

    from ..layout.profile_builder import _key_score

    out: dict[str, str] = {}
    for ck in canonical_keys:
        best_value: str | None = None
        best_score = 0.0
        for alignment in aligned:
            for label, value in alignment["values"].items():
                score = _key_score(label, ck)
                if score > best_score and score >= 0.3:
                    best_score = score
                    best_value = value
        if best_value is not None:
            out[ck] = best_value
    return out
