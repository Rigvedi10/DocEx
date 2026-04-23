"""
field_extractor.py — Stage 3: Extract key-value header fields from token positions.

Strategies (all document-agnostic, zero LLM):
  A. Colon-label    — "Invoice #: 12345" or "Date:2025.12.30"
  B. Gap-split      — Large x-gap separating label from value
  C. Dollar-value   — "Subtotal  $  31,191.00"
  D. Parenthesized  — "Account (804433613)"
  E. Date-columns   — Two+ dates on same row matched to column headers
  F. Contextual     — Date embedded in text like "*** DUE ON 03/16/2026 ***"

Standalone usage:
    python -m final_general.field_extractor tokens.json
"""

import json, re, sys
from collections import defaultdict
from pathlib import Path

from .classifier import TokenPage, DATE_RE, AMOUNT_RE
from ..logger.trace import trace

# ── Label normaliser ─────────────────────────────────────────────────────────

@trace
def normalise_label(label: str) -> str:
    """Convert 'Invoice #:' → 'invoice_number' (snake_case, no synonyms)."""
    s = label
    s = re.sub(r'#(?=\s|$|:)', ' number', s)
    s = re.sub(r'#:', ' number', s)
    s = re.sub(r'(?i)\bNbr\.?\b', 'number', s)
    s = re.sub(r'(?i)\bNo\.?\b', 'number', s)
    s = re.sub(r'[^a-zA-Z0-9 ]', ' ', s)
    key = '_'.join(p for p in s.lower().split() if p)
    return re.sub(r'_+', '_', key).strip('_')

# ── Strategy A + B: colon-labels and gap-split ────────────────────────────────

@trace
def extract_label_value_pairs(page: TokenPage, y_min=0, y_max=9999,
                               min_gap=40, value_must_match=None) -> dict:
    """Extract label→value from colon-labels and large-gap rows."""
    fields = {}
    for y in page.unique_ys(tol=8, y_min=y_min, y_max=y_max):
        toks = page.tokens_at_y(y, tol=8)

        # Single-token embedded colon (e.g. "Date:2025.12.30")
        if len(toks) < 2:
            if len(toks) == 1:
                _, w, _ = toks[0]
                if ':' in w and not w.endswith(':') and len(w) >= 4:
                    ci = w.index(':')
                    k = normalise_label(w[:ci])
                    if k and k not in fields:
                        fields[k] = w[ci + 1:]
            continue

        # Embedded-colon tokens (e.g. "NO.:GP-204/2025")
        embedded = False
        for ti, (_, w, _) in enumerate(toks):
            if ':' in w and not w.endswith(':') and not w.startswith(':') and len(w) >= 4:
                ci = w.index(':')
                lp, vp = w[:ci], w[ci + 1:]
                if lp and vp and lp[0].isupper():
                    pre = []
                    for j in range(ti - 1, max(ti - 3, -1), -1):
                        pw = toks[j][1].rstrip(':')
                        if pw and pw[0].isupper() and not pw.endswith(','):
                            pre.insert(0, pw)
                        else:
                            break
                    k = normalise_label((' '.join(pre) + ' ' + lp).strip())
                    if k and k not in fields:
                        fields[k] = vp
                        embedded = True

        # Colon-terminated token (e.g. "Ship To:")
        ci = next((ti for ti, (_, w, _) in enumerate(toks)
                    if w.endswith(':') and len(w) >= 2), -1)
        if ci >= 0:
            _, cw, _ = toks[ci]
            pre = [w.rstrip(':') for _, w, _ in toks[:ci]]
            label = (' '.join(pre) + ' ' + cw[:-1]).strip()
            vals = [(x, w) for x, w, _ in toks[ci + 1:]]
            if vals:
                k = normalise_label(label)
                if k and k not in fields:
                    fields[k] = ' '.join(v for _, v in sorted(vals))
            continue

        if embedded:
            continue

        # Gap-split: large x-gap between label group and value group
        if len(toks) >= 2:
            gaps = [toks[i + 1][0] - toks[i][0] for i in range(len(toks) - 1)]
            mg = max(gaps)
            if mg >= min_gap:
                sp = gaps.index(mg)
                label = ' '.join(w.rstrip(':') for _, w, _ in toks[:sp + 1])
                val = ' '.join(w for _, w, _ in toks[sp + 1:])
                lw = label.split()
                vw = val.split()
                val_ok = (len(vw) > 1 or any(c.isdigit() for c in val)
                          or AMOUNT_RE.match(val) or DATE_RE.match(val))
                if (1 <= len(lw) <= 5
                        and all(w_[0].isupper() for w_ in lw if w_)
                        and val_ok
                        and (value_must_match is None
                             or value_must_match.match(val))):
                    k = normalise_label(label)
                    if k and k not in fields and val:
                        fields[k] = val
    return fields

# ── Strategy C: dollar-value pairs ────────────────────────────────────────────

@trace
def extract_dollar_value_pairs(page: TokenPage, y_min=0, y_max=9999) -> dict:
    """Extract "Label  $  amount" patterns."""
    fields = {}
    for y in page.unique_ys(tol=10, y_min=y_min, y_max=y_max):
        toks = page.tokens_at_y(y, tol=10)
        if not toks:
            continue
        for di in (i for i, (_, w, _) in enumerate(toks) if w == '$'):
            amts = [(x, w) for x, w, _ in toks[di + 1:] if AMOUNT_RE.match(w)]
            if not amts:
                continue
            parts = [w.rstrip(':') for _, w, _ in toks[:di]
                     if w.strip() not in ('', '.')]
            if not parts or len(parts) > 6:
                continue
            k = normalise_label(' '.join(parts))
            if k and k not in fields:
                fields[k] = amts[0][1]
    return fields

# ── Strategy D: parenthesized IDs ────────────────────────────────────────────

@trace
def extract_parenthesized_ids(page: TokenPage) -> dict:
    """Find (DIGITS) tokens and label by preceding context."""
    fields = {}
    for w, b in zip(page.words, page.boxes):
        m = re.fullmatch(r'\((\d{4,})\)', w)
        if not m:
            continue
        y = b[1]
        left = sorted([(bx[0], pw) for pw, bx in zip(page.words, page.boxes)
                        if abs(bx[1] - y) <= 8 and bx[0] < b[0]],
                       key=lambda t: -t[0])
        if not left:
            continue
        ctx = [pw for _, pw in left[:4]][::-1]
        k = normalise_label(' '.join(ctx))
        if k and k not in fields:
            fields[k] = m.group(1)
    return fields

# ── Strategy E: date-column pairs ─────────────────────────────────────────────

@trace
def extract_date_column_pairs(page: TokenPage, y_max=9999) -> dict:
    """Two+ dates on one row → match to column headers above."""
    fields = {}
    date_rows = defaultdict(list)
    for w, b in zip(page.words, page.boxes):
        if DATE_RE.match(w) and b[1] <= y_max:
            date_rows[b[1]].append((b[0], w))
    for y, dates in sorted(date_rows.items()):
        if len(dates) < 2:
            continue
        dates.sort()
        # Find labels above
        labels = []
        for y2 in page.unique_ys(tol=8, y_min=y - 65, y_max=y - 5):
            above = page.tokens_at_y(y2, tol=8)
            if above:
                lc = [(x, w) for x, w, _ in above]
                i = 0
                while i < len(lc):
                    lx, lw = lc[i]
                    lab = lw
                    while i + 1 < len(lc) and (lc[i + 1][0] - lx) < 100:
                        i += 1
                        lab += ' ' + lc[i][1]
                    labels.append((lx, lab))
                    i += 1
                break
        if labels:
            for dx, dv in dates:
                closest = min(labels, key=lambda t: abs(t[0] - dx))
                k = normalise_label(closest[1].rstrip(':'))
                if k and k not in fields:
                    fields[k] = dv
        else:
            for idx, (_, dv) in enumerate(dates):
                fields[f'date_{idx + 1}'] = dv
        break
    return fields

# ── Strategy F: contextual dates ──────────────────────────────────────────────

@trace
def extract_contextual_dates(page: TokenPage) -> dict:
    """Dates embedded in text like '*** DUE ON 03/16/2026 ***'."""
    fields = {}
    for y in page.unique_ys(tol=8):
        toks = page.tokens_at_y(y, tol=8)
        if len(toks) < 2:
            continue
        words = [(x, w) for x, w, _ in toks]
        for i, (_, w) in enumerate(words):
            if DATE_RE.match(w):
                ctx = []
                for j in range(i - 1, max(i - 4, -1), -1):
                    pw = words[j][1].strip('*').strip()
                    if pw and not re.match(r'^[_\-=*]+$', pw):
                        ctx.insert(0, pw)
                if ctx:
                    k = normalise_label(' '.join(ctx))
                    if k and k not in fields:
                        fields[k] = w
    return fields

# ── Combined: run all strategies on a page ────────────────────────────────────

@trace
def extract_all_fields(page: TokenPage, table_y: int = 9999) -> dict:
    """Run all field-extraction strategies on one page, return merged dict."""
    fields = {}
    fields.update(extract_label_value_pairs(page, y_max=table_y - 1))
    footer = extract_label_value_pairs(page, y_min=table_y + 30,
                                        value_must_match=AMOUNT_RE)
    for k, v in footer.items():
        fields.setdefault(k, v)
    for k, v in extract_dollar_value_pairs(page).items():
        fields.setdefault(k, v)
    for k, v in extract_date_column_pairs(page, y_max=min(table_y, int(page.image_h * 0.55))).items():
        fields.setdefault(k, v)
    return fields

# ── Confidence-scored output (common intermediate schema) ─────────────────────

@trace
def _find_bbox(page: TokenPage, value: str) -> list | None:
    """Find the bounding box of a value string on the page.
    Returns [x0, y0, x1, y1] or None."""
    # Try exact single-token match first
    for w, b in zip(page.words, page.boxes):
        if w == value:
            return b
    # Try multi-token match (value may span adjacent tokens)
    for y in page.unique_ys(tol=8):
        toks = page.tokens_at_y(y, tol=8)
        row_text = " ".join(w for _, w, _ in toks)
        if value in row_text:
            xs = [x for x, w, _ in toks if w in value or value in w]
            if xs:
                all_b = [(b[0], b[1], b[2], b[3]) for _, w, b in toks
                         if w in value or value in w]
                if all_b:
                    return [min(b[0] for b in all_b), min(b[1] for b in all_b),
                            max(b[2] for b in all_b), max(b[3] for b in all_b)]
    return None


@trace
def _strategy_confidence(strategy: str) -> float:
    """Assign a base confidence score per extraction strategy."""
    return {
        "colon_label": 0.95,      # "Key: Value" is very reliable
        "embedded_colon": 0.90,   # "Key:Value" in single token
        "gap_split": 0.75,        # positional guess, less reliable
        "dollar_value": 0.92,     # "Label $ amount" pattern
        "parenthesized": 0.80,    # "(12345)" context-guessed
        "date_column": 0.85,      # date matched to column header
        "contextual_date": 0.70,  # date in freeform text
        "footer_amount": 0.88,    # amount below table
    }.get(strategy, 0.60)


@trace
def extract_all_fields_with_confidence(page: TokenPage,
                                        table_y: int = 9999) -> dict:
    """Run all strategies and return the common intermediate schema:
    { field_key: { raw_value, confidence, bounding_box } }

    This is the canonical output format for downstream stages."""
    schema = {}

    @trace
    def _add(fields: dict, strategy: str):
        conf = _strategy_confidence(strategy)
        for k, v in fields.items():
            if k not in schema:
                schema[k] = {
                    "raw_value": v,
                    "confidence": conf,
                    "bounding_box": _find_bbox(page, str(v)),
                }

    # Run each strategy with its confidence tag
    colon_fields = extract_label_value_pairs(page, y_max=table_y - 1)
    _add(colon_fields, "colon_label")

    footer = extract_label_value_pairs(page, y_min=table_y + 30,
                                        value_must_match=AMOUNT_RE)
    _add(footer, "footer_amount")

    _add(extract_dollar_value_pairs(page), "dollar_value")

    _add(extract_date_column_pairs(
        page, y_max=min(table_y, int(page.image_h * 0.55))), "date_column")

    _add(extract_contextual_dates(page), "contextual_date")

    _add(extract_parenthesized_ids(page), "parenthesized")

    return schema


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    td = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    pages = [TokenPage(p) for p in td["pages"]]
    # Use confidence-scored output by default
    schema = {}
    for p in pages:
        schema.update(extract_all_fields_with_confidence(p))
    print(json.dumps(schema, indent=2))
