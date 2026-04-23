"""
layout_extractor.py — Stage 4: Extract tables, blocks, and sections from spatial layout.

Handles:
  - Block-repeat docs: detects block boundaries via anchor, extracts per-block
    invoice rows + line items into section_1 / section_2
  - Flat docs: detects table header row, extracts line items below it

All detection is structural (zero LLM, zero hardcoded field names).

Standalone usage:
    python -m final_general.layout_extractor tokens.json [--out extraction.json]
"""

import json, re, sys
from collections import defaultdict
from pathlib import Path

from .classifier import (
    TokenPage, DocStructure, analyze_structure,
    DATE_RE, AMOUNT_RE, CODE_RE,
)
from .field_extractor import (
    normalise_label, extract_all_fields,
    extract_label_value_pairs, extract_dollar_value_pairs,
    extract_parenthesized_ids, extract_date_column_pairs,
    extract_contextual_dates,
)
from .tokenizer import page_lines
from ..logger.trace import trace

# ── Shared helpers ────────────────────────────────────────────────────────────

@trace
def first_token_right_of(words, boxes, anchor_x, y, y_tol=8):
    cands = [(b[0], w) for w, b in zip(words, boxes)
             if abs(b[1] - y) <= y_tol and b[0] > anchor_x]
    return min(cands, key=lambda t: t[0])[1] if cands else None

@trace
def _col_headers_to_x_map(header_tokens):
    """Merge adjacent header tokens into compound column names → x positions."""
    toks = [(x, w) for x, w, _ in header_tokens]
    col_map = {}
    i = 0
    while i < len(toks):
        x, w = toks[i]
        label = w.upper()
        if i + 1 < len(toks) and (toks[i + 1][0] - (x + len(w) * 6)) < 28:
            label = w.upper() + ' ' + toks[i + 1][1].upper()
            i += 2
        else:
            i += 1
        col_map[label] = x
    return col_map

# ── Column header detection ───────────────────────────────────────────────────

@trace
def find_column_header_rows(sorted_rows, page_w):
    """Detect column-header rows: >=3 text tokens spanning >=25% page width."""
    headers = []
    for y, toks in sorted_rows:
        if len(toks) < 3:
            continue
        if toks[-1][0] - toks[0][0] < page_w * 0.25:
            continue
        words_row = [w for _, w, _ in toks]
        if any(AMOUNT_RE.match(w) or DATE_RE.match(w) for w in words_row):
            continue
        non_num = sum(1 for w in words_row if not re.match(r'^[\d\$,\.]+$', w))
        short = sum(1 for w in words_row if len(w) <= 15)
        if non_num >= 3 and short >= 3:
            headers.append((y, _col_headers_to_x_map(toks)))
    return headers

# ── Row extraction by column map ──────────────────────────────────────────────

@trace
def extract_rows_for_columns(sorted_rows, y_after, y_before, col_map, page_w):
    """Map data rows between y_after and y_before to columns by nearest-x."""
    x_tol = page_w * 0.08
    records = []
    for y, toks in sorted_rows:
        if not (y_after < y < y_before):
            continue
        words_row = [w for _, w, _ in toks]
        row_str = ' '.join(words_row)
        if not row_str.strip() or row_str.lstrip('_').strip() == '':
            continue
        if len(re.sub(r'[_\-=\s]', '', row_str)) < 3:
            continue
        if re.search(r'\bTOTAL\s+FOR\b', row_str, re.IGNORECASE):
            continue
        row_dict = {}
        for x, w, _ in toks:
            best_col, best_dist = None, x_tol + 1
            for cn, cx in col_map.items():
                d = abs(x - cx)
                if d < best_dist:
                    best_dist, best_col = d, cn
            if best_col:
                row_dict[best_col] = (row_dict.get(best_col, '') + ' ' + w).strip()
        if len(row_dict) >= 2:
            norm = {normalise_label(k): v for k, v in row_dict.items()
                    if normalise_label(k)}
            if norm:
                records.append(norm)
    return records

# ── Section filtering ─────────────────────────────────────────────────────────

@trace
def filter_numbered_section(rows):
    """Keep only rows whose first value is a small integer (line number)."""
    if not rows:
        return rows
    numbered = [r for r in rows
                if re.match(r'^\d+$', str(next(iter(r.values()), '')))
                and int(next(iter(r.values()))) < 1000]
    return numbered if numbered else rows

# ── Block totals extraction ───────────────────────────────────────────────────

@trace
def _find_block_totals_y(sorted_rows):
    for y, toks in reversed(sorted_rows):
        if sum(1 for _, w, _ in toks if AMOUNT_RE.match(w)) >= 3:
            return y
    return 9_999_999

@trace
def extract_block_totals(sorted_rows, col_map, page_w):
    """Extract per-column totals from the totals row of a block."""
    totals_y = _find_block_totals_y(sorted_rows)
    if totals_y == 9_999_999:
        return {}
    totals = {}
    for y, toks in sorted_rows:
        if y != totals_y:
            continue
        x_tol = page_w * 0.10
        for ax, av, _ in toks:
            if not AMOUNT_RE.match(av):
                continue
            best_col, best_dist = None, x_tol + 1
            for cn, cx in col_map.items():
                d = abs(ax - cx)
                if d < best_dist:
                    best_dist, best_col = d, cn
            key = (normalise_label(best_col) + '_total') if best_col else f'total_{len(totals) + 1}'
            totals[key] = av
        break
    return totals

# ── Block-repeat extraction ───────────────────────────────────────────────────

@trace
def extract_block_repeat(pages, structure):
    """Full extraction for block-repeat documents (e.g. Grainger PO blocks)."""
    page_w = pages[0].image_w
    p1 = pages[0]

    # Header fields from page 1
    fields = {}
    fields.update(extract_label_value_pairs(p1))
    for k, v in extract_dollar_value_pairs(p1).items():
        fields.setdefault(k, v)
    for k, v in extract_parenthesized_ids(p1).items():
        fields.setdefault(k, v)
    for k, v in extract_date_column_pairs(p1).items():
        fields.setdefault(k, v)
    for k, v in extract_contextual_dates(p1).items():
        fields.setdefault(k, v)

    # Collect all tokens from pages 2+ with y offset
    PAGE_Y_STRIDE = 10000
    all_pairs = []
    for pg_idx, page in enumerate(pages[1:]):
        y_off = pg_idx * PAGE_Y_STRIDE
        for w, b in zip(page.words, page.boxes):
            all_pairs.append((w, [b[0], b[1] + y_off, b[2], b[3] + y_off]))
    all_pairs.sort(key=lambda t: (t[1][1], t[1][0]))

    # Find block boundaries
    words_upper = [w.upper() for w, _ in all_pairs]
    anchor_upper = [a.upper() for a in structure.block_anchor]
    n_anchor = len(anchor_upper)
    boundaries = []
    i = 0
    while i <= len(words_upper) - n_anchor:
        if words_upper[i:i + n_anchor] == anchor_upper:
            if all_pairs[i][1][0] <= structure.anchor_x_max:
                ay = all_pairs[i][1][1]
                ax = all_pairs[i][1][0]
                if not any(abs(b[1] - ay) <= 8 and b[0] < ax
                           for _, b in all_pairs[:i]):
                    boundaries.append(i)
            i += n_anchor
        else:
            i += 1

    # Parse each block
    records = []
    last_col_headers = []
    for bi, start in enumerate(boundaries):
        end = boundaries[bi + 1] if bi + 1 < len(boundaries) else len(all_pairs)
        block = all_pairs[start:end]
        block_id = block[n_anchor][0] if len(block) > n_anchor else None

        # Group into rows
        rows_by_bucket = defaultdict(list)
        for w, b in block:
            rows_by_bucket[(b[1] // 8) * 8].append((b[0], w, b))
        sorted_rows = sorted([(y, sorted(toks, key=lambda t: t[0]))
                               for y, toks in rows_by_bucket.items()])

        col_headers = find_column_header_rows(sorted_rows, page_w)
        using_inherited = False
        if col_headers:
            last_col_headers = col_headers
        elif last_col_headers:
            col_headers = last_col_headers
            using_inherited = True

        totals_y = _find_block_totals_y(sorted_rows)
        record = {'block_id': block_id}

        if col_headers:
            merged_cm = {}
            for _, cm in col_headers:
                merged_cm.update(cm)
            record.update(extract_block_totals(sorted_rows, merged_cm, page_w))
            block_start_y = sorted_rows[0][0] if sorted_rows else 0

            if using_inherited:
                inv_ys, li_ys = [], []
                for y, toks in sorted_rows:
                    if not (block_start_y - 1 < y < totals_y):
                        continue
                    wr = [w for _, w, _ in toks]
                    rs = ' '.join(wr)
                    if not rs.strip() or len(re.sub(r'[_\-=\s]', '', rs)) < 3:
                        continue
                    if re.search(r'\bTOTAL\s+FOR\b', rs, re.I):
                        continue
                    first = wr[0] if wr else ''
                    if re.match(r'^\d+$', first) and int(first) < 1000:
                        li_ys.append(y)
                    elif any(DATE_RE.match(w) for w in wr) or any(AMOUNT_RE.match(w) for w in wr):
                        inv_ys.append(y)
                    else:
                        li_ys.append(y)
                inv_cm = col_headers[0][1] if col_headers else merged_cm
                li_cm = col_headers[1][1] if len(col_headers) >= 2 else merged_cm
                inv_rows = []
                for y, toks in sorted_rows:
                    if y in inv_ys:
                        inv_rows.extend(extract_rows_for_columns(
                            [(y, toks)], y - 1, y + 1, inv_cm, page_w))
                li_rows = []
                for y, toks in sorted_rows:
                    if y in li_ys:
                        li_rows.extend(extract_rows_for_columns(
                            [(y, toks)], y - 1, y + 1, li_cm, page_w))
                record['section_1'] = inv_rows
                record['section_2'] = filter_numbered_section(li_rows)
            else:
                section_groups = {}
                for hi, (hdr_y, cm) in enumerate(col_headers):
                    nxt = col_headers[hi + 1][0] if hi + 1 < len(col_headers) else totals_y
                    rows = extract_rows_for_columns(sorted_rows, hdr_y, nxt, cm, page_w)
                    gk = tuple(sorted(normalise_label(c) for c in cm))
                    section_groups.setdefault(gk, []).extend(rows)
                for gi, (_, rows) in enumerate(section_groups.items()):
                    record[f'section_{gi + 1}'] = filter_numbered_section(rows)
        else:
            bf = {}
            for _, toks in sorted_rows:
                for x, w, b in toks:
                    if w.endswith(':') and len(w) >= 2:
                        val = first_token_right_of(
                            [tw for _, tw, _ in toks], [tb for _, _, tb in toks],
                            x, b[1])
                        if val:
                            k = normalise_label(w[:-1])
                            if k:
                                bf.setdefault(k, val)
            record['block_fields'] = bf

        records.append(record)

    return {'profile_id': 'block_repeat_algo',
            'doc_structure': {'block_anchor': structure.block_anchor,
                              'block_count': len(records)},
            'fields': fields, 'records': records}

# ── Flat-document extraction ──────────────────────────────────────────────────

@trace
def detect_table_start_y(page):
    """Find y where the line-item table begins (column header row).

    A column-header row must have:
      - >= 3 non-numeric tokens spanning >= 25% of page width
      - All tokens short (<= 20 chars), no embedded colons, no commas
      - Looks like column labels (short words), not a field:value row
      - Data (amounts or codes) present within 80px below
    """
    all_ys = page.unique_ys(tol=8)
    for yi, y in enumerate(all_ys):
        toks = page.tokens_at_y(y, tol=8)
        if len(toks) < 3:
            continue
        if toks[-1][0] - toks[0][0] < page.image_w * 0.25:
            continue
        wr = [w for _, w, _ in toks]
        if sum(1 for w in wr if not re.match(r'^[\d\$,\.]+$', w)) < 3:
            continue
        if any(len(w) > 20 for w in wr):
            continue
        if any(':' in w and not w.endswith(':') for w in wr):
            continue
        if any(w.endswith(':') and len(w) >= 2 for w in wr):
            continue
        if sum(1 for w in wr if w.endswith(',')) >= 2:
            continue

        # Reject field:value rows disguised as headers.
        # A true column header has ONLY short label-like words (<=12 chars each,
        # no periods except abbreviations, no dashes between words).
        # Rows with proper nouns / values (e.g. "IGLOO PRODUCTS CORP. - LOCKBOX")
        # have punctuation or very long combined text relative to token count.
        text_no_space = ''.join(wr)
        avg_word_len = len(text_no_space) / max(len(wr), 1)
        has_punct = any(w.endswith('.') or w == '-' for w in wr)
        if has_punct and avg_word_len > 4:
            # Looks like a value string, not column labels
            continue

        # Reject rows containing amounts, dates, or long ID codes — column
        # headers are pure text labels, never data values.
        if any(AMOUNT_RE.match(w) or DATE_RE.match(w) for w in wr):
            continue
        if any(CODE_RE.match(w) and len(w) >= 6 and not w.isdigit() for w in wr):
            continue

        # Reject rows with too many repeated words (e.g. "Total debit Total credit Total")
        # True column headers have mostly unique words.
        word_upper = [w.upper() for w in wr]
        if len(word_upper) >= 3 and len(set(word_upper)) <= len(word_upper) * 0.6:
            continue

        # Verify: at least one data row below (within half the page height)
        # has tokens that map to >= 3 distinct columns of THIS header.
        # Generous range handles multi-page docs where continuation details
        # appear between the repeating header and the next data row.
        col_xs = [x for x, _, _ in toks]
        x_tol = page.image_w * 0.14
        good_data_rows = 0
        max_look = page.image_h // 2
        for y2 in all_ys[yi + 1:]:
            if y2 - y > max_look:
                break
            toks2 = page.tokens_at_y(y2, tol=8)
            w2 = [w for _, w, _ in toks2]
            if not any(AMOUNT_RE.match(w) for w in w2) and \
               not any(CODE_RE.match(w) and len(w) >= 3 and not w.isdigit()
                       for w in w2):
                continue
            # Count how many header columns get a token mapped to them
            cols_hit = set()
            for x2, _, _ in toks2:
                for ci, cx in enumerate(col_xs):
                    if abs(x2 - cx) < x_tol:
                        cols_hit.add(ci)
                        break
            if len(cols_hit) >= 3:
                good_data_rows += 1
                if good_data_rows >= 2:
                    break
        if good_data_rows >= 2:
            return y
    return int(page.image_h * 0.9)

@trace
def extract_line_items_table(page, table_start_y):
    """Extract line-item rows below the table header by nearest-x column mapping."""
    hdr_toks = page.tokens_at_y(table_start_y, tol=20)
    if not hdr_toks:
        return []
    col_names = [w for _, w, _ in hdr_toks]
    col_xs = [x for x, _, _ in hdr_toks]
    x_tol = page.image_w * 0.14
    records = []
    for y in page.unique_ys(tol=8, y_min=table_start_y + 5):
        toks = page.tokens_at_y(y, tol=8)
        if not toks:
            continue
        wr = [w for _, w, _ in toks]
        rs = ' '.join(wr)
        if not rs.strip() or rs.lstrip('_').strip() == '':
            continue
        if not any(AMOUNT_RE.match(w) for w in wr) and \
           not any(CODE_RE.match(w) and len(w) >= 3 and not w.isdigit() for w in wr):
            continue
        # Skip rows with colon tokens (label:value pairs, not table data)
        if any(w.endswith(':') or (':' in w and not w.startswith('$'))
               for w in wr):
            continue
        row = {}
        for x, w, _ in toks:
            best_col, best_dist = None, x_tol + 1
            for cn, cx in zip(col_names, col_xs):
                d = abs(x - cx)
                if d < best_dist:
                    best_dist, best_col = d, cn
            if best_col:
                row[best_col] = (row.get(best_col, '') + ' ' + w).strip()
        if len(row) >= 3:
            records.append(row)
    return records

@trace
def extract_flat(pages):
    """Full extraction for flat invoices/forms."""
    fields = {}
    all_records = []
    for page in pages:
        ty = detect_table_start_y(page)
        fields.update(extract_all_fields(page, ty))
        items = extract_line_items_table(page, ty)
        if items:
            all_records.append(items)
    if len(all_records) == 1:
        recs = [{'section': '#', 'line_items': all_records[0]}]
    elif len(all_records) > 1:
        recs = [{'section': f'#{i + 1}', 'line_items': r}
                for i, r in enumerate(all_records)]
    else:
        recs = []
    return {'profile_id': 'flat_invoice_algo', 'fields': fields, 'records': recs}

# ── Orchestrator: auto-detect + extract ───────────────────────────────────────

@trace
def run_extraction(tokens_path, out_dir=None):
    """Load tokens, analyse structure, extract. Returns result dict."""
    data = json.loads(Path(tokens_path).read_text(encoding='utf-8'))
    pages = [TokenPage(p) for p in data['pages']]
    structure = analyze_structure(pages)
    if structure.doc_type == 'block_repeat':
        result = extract_block_repeat(pages, structure)
    else:
        result = extract_flat(pages)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'extraction.json').write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result

# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Extract tables/blocks from tokens")
    ap.add_argument("tokens", help="Path to tokens.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    result = run_extraction(args.tokens, args.out)
    nf = len(result.get('fields', {}))
    nr = len(result.get('records', []))
    print(f"Fields: {nf}  Records: {nr}")
    if not args.out:
        print(json.dumps(result, indent=2, default=str)[:2000])
