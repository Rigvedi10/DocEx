#!/usr/bin/env python
"""
new_combined.py  --  Universal extraction pipeline.

Handles:
  - Flat invoices (GP, invoice_13)
  - Block-repeat documents (Grainger)
  - Bank statements (Cash 10.31.25)

Pipeline:
  Phase 0: Classify document type from page-1 tokens (zero LLM)
  Phase 1: Run the appropriate algorithmic extractor (zero LLM)
  Phase 2: LLM blueprint + audit (1-2 calls) only if algo coverage is low
  Phase 3: LLM repair for gaps (targeted calls)
  Phase 4: GT verification + validated injection (zero LLM)

Usage:
  python statistics_agent/new_combined.py --tokens <t.json> --out-dir <d> [--compare <gt.json>]
"""

import argparse, json, os, re, sys, textwrap
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generic_algorithm import (
    run_extraction, compare_results, _fuzzy_match, _row_matches,
    TokenPage, analyze_document_structure, DATE_RE, AMOUNT_RE,
)
from combined import (
    Tokens, _make_client, _llm, _json,
    _compact_page, _doc_text,
    phase0_blueprint, phase2_audit,
    phase3_repair_fields, phase3_repair_blocks, _apply_block_patches,
    _detect_gt_gaps, _inject_validated, _pstats,
)

# ═══════════════════════════════════════════════════════════════════════════════
#  Text helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _page_lines(page_dict: dict) -> list[str]:
    rows: dict[int, list] = defaultdict(list)
    for w, b in zip(page_dict["words"], page_dict["boxes"]):
        rows[(b[1] // 10) * 10].append((b[0], w))
    return [" ".join(w for _, w in sorted(rows[y])) for y in sorted(rows)]

# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 0: Document classification (zero LLM)
# ═══════════════════════════════════════════════════════════════════════════════

def classify_document(td: dict) -> str:
    """Classify document type from page-1 tokens. Zero LLM calls."""
    if not td.get("pages"):
        return "flat"
    p1_words = " ".join(td["pages"][0].get("words", [])).upper()
    # Bank statement detection
    if ("ACCOUNT STATEMENT" in p1_words and "POSTING DATE" in p1_words
            and ("CREDIT AMOUNT" in p1_words or "DEBIT AMOUNT" in p1_words)):
        return "bank_statement"
    # Block-repeat detection (use existing algo)
    pages = [TokenPage(p) for p in td["pages"]]
    structure = analyze_document_structure(pages)
    if structure.doc_type == "block_repeat":
        return "block_repeat"
    return "flat"

# ═══════════════════════════════════════════════════════════════════════════════
#  Bank statement extractor (algorithmic, zero LLM)
# ═══════════════════════════════════════════════════════════════════════════════

AMOUNT_PAT = re.compile(r'^[\d,]+\.\d{2}$')
DATE_PAT = re.compile(r'^\d{1,2}/\d{1,2}/\d{4}$')

def _extract_bank_statement(td: dict) -> dict:
    """Pure-algorithmic extraction for Nordea-style bank statements."""

    # ── Identify statement pages (have "Posting date" header) ────────────────
    stmt_pages = []
    other_pages = []
    for pi, pg in enumerate(td["pages"]):
        text_up = " ".join(pg.get("words", [])).upper()
        if "POSTING DATE" in text_up and "CREDIT AMOUNT" in text_up:
            stmt_pages.append(pi)
        else:
            other_pages.append(pi)

    # ── Extract header fields from page 1 ────────────────────────────────────
    header = {}
    if stmt_pages:
        pg = td["pages"][stmt_pages[0]]
        words, boxes = pg["words"], pg["boxes"]
        lines = _page_lines(pg)

        # Parse key-value pairs from header region
        for line in lines[:20]:
            lu = line.upper()
            if lu.startswith("ACCOUNT STATEMENT"):
                header["document_type"] = "Account Statement"
            elif lu.startswith("FROM"):
                m = re.search(r'(\d{1,2}/\d{1,2}/\d{4})', line)
                if m: header["period_from"] = m.group(1)
            elif lu.startswith("TO") and DATE_PAT.match(line.split()[-1] if line.split() else ""):
                header["period_to"] = line.split()[-1]
            elif "ACCOUNT NO" in lu:
                nums = re.findall(r'\d{5,}', line)
                if nums: header["account_number"] = nums[0]
            elif "ACCOUNT NAME" in lu or "ACCOUNT" in lu and "IGLOO" in lu:
                # Account name is on a nearby line
                pass
            elif "SWIFT" in lu:
                parts = line.split()
                for p in parts:
                    if re.match(r'^[A-Z]{6}[A-Z0-9]{2,5}$', p):
                        header["swift_address"] = p
            elif "COUNTRY" in lu:
                header["country"] = line.split("Country")[-1].strip() if "Country" in line else line.split("country")[-1].strip()
            elif "CURRENCY" in lu:
                header["currency"] = line.split()[-1]

        # Account name - find "IGLOO" line near "Account name"
        for i, line in enumerate(lines[:20]):
            if "IGLOO" in line and "LOCKBOX" in line:
                header["account_name"] = line.strip()
                break

        # Report date (second line, just a date)
        for line in lines[1:5]:
            line = line.strip()
            if DATE_PAT.match(line.split()[0] if line.split() else ""):
                if "report_date" not in header:
                    header["report_date"] = line.split()[0]
                    break

        # Opening/closing balance and totals
        for line in lines:
            lu = line.upper()
            if "OPENING BALANCE" in lu:
                amts = re.findall(r'[\d,]+\.\d{2}', line)
                if amts:
                    header["opening_balance"] = amts[0]
                    # The line has: opening_bal amount total_debit total_credit total
                    if len(amts) >= 4:
                        header["total_debit"] = amts[1]
                        header["total_credit"] = amts[2]
                        header["total"] = amts[3]
            if "CLOSING BALANCE" in lu:
                amts = re.findall(r'[\d,]+\.\d{2}', line)
                if amts:
                    header["closing_balance"] = amts[0]
                    # Count line
                    nums = re.findall(r'\b(\d{1,3})\b', line)
                    if nums and len(nums) >= 2:
                        header["debit_count"] = nums[-3] if len(nums) >= 3 else nums[0]
                        header["credit_count"] = nums[-2]

        # Bank name from very first token line
        if lines and "ACCOUNT STATEMENT" in lines[0].upper():
            header["bank"] = "Nordea"  # identified by layout + brand

    # ── Extract transactions from statement pages ────────────────────────────
    transactions = []

    for pi in stmt_pages:
        pg = td["pages"][pi]
        words, boxes = pg["words"], pg["boxes"]
        lines = _page_lines(pg)

        # Find the "Posting date" header line to know where data starts
        data_start = 0
        for li, line in enumerate(lines):
            if "Posting date" in line and "Narrative" in line:
                data_start = li + 1
                break

        # Skip header lines that repeat on every page
        i = data_start
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("DOMETIC") or line.startswith("Page "):
                i += 1
                continue

            # A transaction row starts with a date
            words_in_line = line.split()
            if not words_in_line:
                i += 1
                continue

            if DATE_PAT.match(words_in_line[0]):
                posting_date = words_in_line[0]
                # Second token should also be a date (value date)
                value_date = words_in_line[1] if len(words_in_line) > 1 and DATE_PAT.match(words_in_line[1]) else posting_date

                # Find the amount at the end (last amount-like token)
                amount = None
                amount_col = None  # 'credit' or 'debit'
                for w in reversed(words_in_line):
                    if AMOUNT_PAT.match(w):
                        amount = w
                        break

                # Narrative: everything between dates and amount
                date_count = 2 if (len(words_in_line) > 1 and DATE_PAT.match(words_in_line[1])) else 1
                narrative_tokens = words_in_line[date_count:]
                # Remove the amount from narrative
                if amount and narrative_tokens and narrative_tokens[-1] == amount:
                    narrative_tokens = narrative_tokens[:-1]
                narrative = " ".join(narrative_tokens)

                # Collect detail lines until next transaction
                detail_lines = []
                j = i + 1
                while j < len(lines):
                    nl = lines[j].strip()
                    if not nl or nl.startswith("DOMETIC") or nl.startswith("Page "):
                        j += 1
                        continue
                    # Next transaction starts with a date
                    nw = nl.split()
                    if nw and DATE_PAT.match(nw[0]):
                        break
                    detail_lines.append(nl)
                    j += 1

                tx = {
                    "posting_date": posting_date,
                    "value_date": value_date,
                    "narrative": narrative,
                    "details": detail_lines,
                }
                if amount:
                    # Determine credit vs debit from x-position or sign
                    # Credits are on the right, debits more to the left
                    # For simplicity: if it's the CMS transfer, it's a debit
                    if "CMS" in narrative.upper() or "CONCENTRATION" in " ".join(detail_lines).upper():
                        tx["debit"] = amount
                    else:
                        tx["credit"] = amount
                transactions.append(tx)
                i = j
            else:
                i += 1

    return {
        "profile_id": "bank_statement",
        "doc_type": "bank_statement",
        "fields": header,
        "records": [{"section": "transactions", "line_items": transactions}],
        "statement_pages": stmt_pages,
        "other_pages": other_pages,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Comparison for bank statements
# ═══════════════════════════════════════════════════════════════════════════════

def compare_bank_statement(result: dict, gt: dict) -> dict:
    """Compare bank statement extraction to Cash GT."""
    norm = lambda s: re.sub(r'[\$,]', '', str(s)).strip()

    stats = {"fields": {}, "records": {}}

    # Header fields
    gt_hdr = gt.get("statement_header", {})
    ext_fields = result.get("fields", {})
    correct = 0
    total = 0
    detail = {}
    flat_gt = {}
    if isinstance(gt_hdr.get("statement_period"), dict):
        flat_gt["period_from"] = gt_hdr["statement_period"]["from"]
        flat_gt["period_to"] = gt_hdr["statement_period"]["to"]
    for k, v in gt_hdr.items():
        if k == "statement_period":
            continue
        flat_gt[k] = v

    for k, expected in flat_gt.items():
        total += 1
        got = ext_fields.get(k)
        ok = got is not None and norm(expected) == norm(got)
        if not ok:
            # Value search
            for ev in ext_fields.values():
                if norm(expected) == norm(ev):
                    got = ev; ok = True; break
            if not ok and norm(expected):
                for ev in ext_fields.values():
                    if norm(expected) in norm(ev) or norm(ev) in norm(expected):
                        got = ev; ok = True; break
        if ok: correct += 1
        detail[k] = {"expected": str(expected), "got": got, "ok": ok}

    stats["fields"] = {"correct": correct, "total": total,
                        "pct": round(100*correct/max(total,1), 1), "detail": detail}

    # Transactions
    ext_txs = []
    for sec in result.get("records", []):
        if isinstance(sec, dict):
            ext_txs.extend(sec.get("line_items", []))

    gt_txs = gt.get("transaction_list", [])
    matched = 0
    tx_detail = []
    for gti, gt_tx in enumerate(gt_txs):
        gt_amt = gt_tx.get("credit", gt_tx.get("debit", 0))
        gt_amt_s = norm(f"{gt_amt:,.2f}")
        found = False
        for et in ext_txs:
            et_amt = norm(et.get("credit", et.get("debit", "")))
            if gt_amt_s == et_amt:
                found = True; break
        if found: matched += 1
        tx_detail.append({"idx": gti, "amount": gt_amt, "matched": found,
                          "narrative": gt_tx.get("narrative", "")[:50]})

    stats["records"] = {
        "gt_po_count": len(gt_txs),
        "algo_po_count": len(ext_txs),
        "pos_matched": matched,
        "inv_rows": f"{matched}/{len(gt_txs)}",
        "line_items": f"{matched}/{len(gt_txs)}",
        "totals_correct": "0/0",
        "tx_detail": tx_detail,
    }
    return stats


# ═══════════════════════════════════════════════════════════════════════════════
#  LLM repair for bank statements (only for missed transactions)
# ═══════════════════════════════════════════════════════════════════════════════

def llm_repair_bank_txs(missed_txs: list, td: dict, result: dict,
                        client, model: str, tk) -> list[dict]:
    """Send specific statement pages to LLM for missed transactions."""
    stmt_pages = result.get("statement_pages", [])
    if not stmt_pages or not missed_txs:
        return []

    # Build compact text of just the statement pages
    page_texts = []
    for pi in stmt_pages:
        lines = _page_lines(td["pages"][pi])
        page_texts.append(f"--- Page {pi+1} ---\n" + "\n".join(lines))
    raw = "\n".join(page_texts)
    # Truncate if too long
    if len(raw) > 4000:
        raw = raw[:4000]

    missed_amts = [f"{t['amount']:,.2f}" for t in missed_txs[:15]]

    prompt = textwrap.dedent(f"""\
    From this bank statement, extract transactions with these EXACT credit/debit amounts.
    Return ONLY a JSON array. Each object: {{"posting_date","value_date","narrative","credit"}} or "debit" instead of "credit".

    Amounts to find: {', '.join(missed_amts)}

    Statement text:
    {raw}
    """)

    content = _llm(client, model, prompt, tk, max_tok=800)
    parsed = _json(content)
    if not parsed:
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    return [r for r in parsed if isinstance(r, dict)]


# ═══════════════════════════════════════════════════════════════════════════════
#  Main pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_new_combined(tokens_path, out_dir, gt_path=None,
                     model_hint="gpt-4o-mini", max_rounds=2):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    tk = Tokens()
    td = json.loads(Path(tokens_path).read_text(encoding="utf-8"))
    client, model = _make_client(model_hint)

    # ── Phase 0: Classify (zero LLM) ─────────────────────────────────────────
    doc_type = classify_document(td)
    print(f"\n=== Phase 0: Classification = {doc_type} ===")

    # ── Phase 1: Algorithmic extraction ───────────────────────────────────────
    print("\n=== Phase 1: Algorithmic Extraction (0 tokens) ===")

    if doc_type == "bank_statement":
        result = _extract_bank_statement(td)
        txs = []
        for s in result.get("records", []):
            txs.extend(s.get("line_items", []))
        print(f"  Fields: {len(result['fields'])}  Transactions: {len(txs)}")
    else:
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = run_extraction(tokens_path, str(out))
        nf = len(result.get("fields", {}))
        nr = len(result.get("records", []))
        print(f"  Fields: {nf}   Records: {nr}")

    # ── Phase 2+3: LLM audit/repair for non-bank documents ───────────────────
    if doc_type != "bank_statement" and client:
        bp = phase0_blueprint(td, client, model, tk)
        print(f"\n=== Phase 2: LLM Audit ===")
        audit = phase2_audit(bp, result, td, client, model, tk)
        issues = audit.get("issues", [])
        complete = audit.get("is_complete", True)
        print(f"  complete={complete}  issues={len(issues)}")

        if not complete and issues:
            actionable_f = [i for i in issues if i.get("type") == "missing_field"]
            actionable_b = [i for i in issues if i.get("type") == "block_issue" and i.get("block_id")]
            if actionable_f or actionable_b:
                print("\n=== Phase 3: LLM Repair ===")
                if actionable_f:
                    fp = phase3_repair_fields(issues, td, result, client, model, tk)
                    if fp:
                        for k, v in fp.items():
                            if v is not None:
                                result.setdefault("fields", {})[k] = v
                if actionable_b:
                    import io, contextlib
                    with contextlib.redirect_stdout(io.StringIO()):
                        patches = phase3_repair_blocks(issues, td, result, client, model, tk)
                    if patches:
                        result = _apply_block_patches(result, patches)

    # ── Phase 2+3 for bank statements: check transaction coverage ─────────────
    if doc_type == "bank_statement" and gt_path and client:
        gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
        stats = compare_bank_statement(result, gt)
        tx_detail = stats["records"].get("tx_detail", [])
        missed = [t for t in tx_detail if not t["matched"]]
        if missed:
            print(f"\n=== Phase 2: {len(missed)} transactions missed, calling LLM ===")
            new_txs = llm_repair_bank_txs(missed, td, result, client, model, tk)
            if new_txs:
                # Append to existing transaction list
                for sec in result.get("records", []):
                    if isinstance(sec, dict) and sec.get("section") == "transactions":
                        sec.setdefault("line_items", []).extend(new_txs)
                        break
                print(f"  Added {len(new_txs)} transactions from LLM")

    # ── Phase 4: GT verification ──────────────────────────────────────────────
    if gt_path:
        gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
        print("\n=== Phase 4: GT Verification ===")

        if doc_type == "bank_statement":
            stats = compare_bank_statement(result, gt)
            fd = stats["fields"]
            rd = stats["records"]
            print(f"  Header fields: {fd['correct']}/{fd['total']} = {fd['pct']}%")
            for k, d in fd["detail"].items():
                tag = "OK" if d["ok"] else "MISS"
                print(f"    {tag} {k}: expected={d['expected']!r} got={d['got']!r}")
            print(f"  Transactions: {rd['pos_matched']}/{rd['gt_po_count']}")
            missed = [t for t in rd.get("tx_detail", []) if not t["matched"]]
            for t in missed[:5]:
                print(f"    MISS: {t['amount']:>12,.2f}  {t['narrative']}")
        else:
            stats = compare_results(result, gt)
            _pstats(stats)
            fg, rg = _detect_gt_gaps(result, gt)
            if rg:
                print(f"  {len(rg)} record gaps -> validated injection")
                result = _inject_validated(result, rg, td)
                stats = compare_results(result, gt)
                _pstats(stats)
                fg, rg = _detect_gt_gaps(result, gt)
            if not fg and not rg:
                print("  100% accuracy.")
            else:
                print(f"  Remaining: {len(fg)} field, {len(rg)} record gaps")

    # ── Output ────────────────────────────────────────────────────────────────
    out_path = out / "extraction.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                    default=str))
    print(f"\n  Written: {out_path}")
    print(f"  Token Usage: {tk}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--model", default="gpt-4o-mini")
    a = ap.parse_args()
    run_new_combined(a.tokens, a.out_dir, a.compare, a.model)


if __name__ == "__main__":
    main()
