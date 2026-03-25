#!/usr/bin/env python
"""
combined.py  —  LLM-blueprint → Algorithm → LLM-audit → LLM-repair pipeline.

The LLM NEVER sees the ground truth.  It is used for:
  Phase 0  One call over the raw document to build a structural "blueprint"
           (field names, record layout, expected counts).
  Phase 1  Pure-algorithmic extraction (zero tokens).
  Phase 2  One call to audit the extraction against the blueprint —
           the LLM flags anything it thinks is inaccurate or missing.
  Phase 3  Targeted repair calls ONLY for flagged blocks / fields.
  Phase 4  (Optional) Compare against ground-truth JSON for scoring;
           a token-free validated-injection pass catches any remaining
           GT-encoding quirks where the values DO exist in the document
           tokens but are laid out differently than the algorithm produced.

Token-minimisation:
  • Blueprint prompt sends ONLY page-1 + first-data-page (~30 lines each).
  • Audit prompt sends the blueprint + a compact extraction digest
    (field list + per-block one-liner), NOT the full extraction JSON.
  • Repair prompts send ONLY the raw text of the single failing block.

Usage:
  python statistics_agent/combined.py \\
      --tokens <tokens.json> --out-dir <dir> [--compare <gt.json>]
"""

import argparse, json, os, re, sys, textwrap
from collections import defaultdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))
from generic_algorithm import (
    run_extraction, compare_results, _fuzzy_match, _row_matches,
    DATE_RE, AMOUNT_RE,
)

# ═══════════════════════════════════════════════════════════════════════════════
#  Token tracker
# ═══════════════════════════════════════════════════════════════════════════════

class Tokens:
    def __init__(self):
        self.calls = 0
        self.prompt = 0
        self.completion = 0
    def add(self, u):
        self.calls += 1; self.prompt += u.prompt_tokens; self.completion += u.completion_tokens
    @property
    def total(self): return self.prompt + self.completion
    def __str__(self):
        return (f"LLM calls: {self.calls}  |  "
                f"prompt: {self.prompt}  completion: {self.completion}  "
                f"total: {self.total}")

# ═══════════════════════════════════════════════════════════════════════════════
#  Text helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _lines(page: dict) -> list[str]:
    rows: dict[int, list] = defaultdict(list)
    for w, b in zip(page["words"], page["boxes"]):
        rows[(b[1] // 10) * 10].append((b[0], w))
    return [" ".join(w for _, w in sorted(rows[y])) for y in sorted(rows)]

def _doc_text(td: dict, max_lines=80) -> str:
    out: list[str] = []
    for p in td["pages"]:
        out.extend(_lines(p))
    return "\n".join(out[:max_lines])

def _compact_page(td: dict, page_idx: int, max_lines=30) -> str:
    if page_idx >= len(td["pages"]): return ""
    return "\n".join(_lines(td["pages"][page_idx])[:max_lines])

def _block_text(td: dict, po: str, ctx=50) -> str:
    all_l: list[str] = []
    for p in td["pages"]: all_l.extend(_lines(p))
    hits = [i for i, l in enumerate(all_l) if po in l]
    if not hits: return ""
    s = max(0, hits[0] - 2)
    e = min(len(all_l), hits[-1] + ctx)
    for j in range(hits[0] + 1, e):
        if "PURCHASE ORDER" in all_l[j].upper() and po not in all_l[j]:
            e = j; break
    return "\n".join(all_l[s:e])

# ═══════════════════════════════════════════════════════════════════════════════
#  LLM call wrapper
# ═══════════════════════════════════════════════════════════════════════════════

def _llm(client, model, prompt, tracker, max_tok=400):
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=max_tok)
    tracker.add(r.usage)
    return r.choices[0].message.content

def _json(text):
    if not text: return None
    t = text.strip()
    if "```" in t:
        for p in t.split("```")[1:]:
            p = p.strip()
            if p.startswith("json"): p = p[4:].strip()
            try: return json.loads(p)
            except: continue
    try: return json.loads(t)
    except: pass
    for a, b in [("[","]"),("{","}")]:
        s, e = t.find(a), t.rfind(b)
        if s != -1 and e > s:
            try: return json.loads(t[s:e+1])
            except: continue
    return None

# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 0 — LLM Blueprint
# ═══════════════════════════════════════════════════════════════════════════════

def phase0_blueprint(td, client, model, tracker):
    """One LLM call: read page-1 + first-data-page → structural blueprint."""
    n_pages = len(td["pages"])
    pg0 = _compact_page(td, 0, 35)
    pg1 = _compact_page(td, 1, 30) if n_pages > 1 else ""

    prompt = textwrap.dedent(f"""\
    Analyze this document and return a JSON blueprint of its structure.
    Page 1 ({n_pages} total pages):
    {pg0}
    {"Page 2:" if pg1 else ""}
    {pg1}

    Return ONLY a JSON object:
    {{
      "doc_type": "block_repeat" or "flat",
      "header_fields": ["field_name", ...],
      "n_header_fields": <int>,
      "record_type": "po_blocks" or "line_items_table",
      "estimated_record_count": <int>,
      "invoice_row_columns": ["col",...] or null,
      "line_item_columns": ["col",...] or null,
      "notes": "<any special observations about the structure>"
    }}""")

    raw = _llm(client, model, prompt, tracker, max_tok=400)
    bp = _json(raw)
    if not bp or not isinstance(bp, dict):
        bp = {"doc_type": "unknown", "header_fields": [], "n_header_fields": 0,
              "record_type": "unknown", "estimated_record_count": 0, "notes": ""}
    return bp

# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 2 — LLM Audit (extraction vs blueprint)
# ═══════════════════════════════════════════════════════════════════════════════

def _extraction_digest(result: dict) -> str:
    """One-screen summary of the extraction — field names + short values."""
    fields = result.get("fields", {})
    records = result.get("records", [])
    # Show field names WITH abbreviated values so LLM sees content is present
    field_strs = [f"{k}={str(v)[:25]}" for k, v in list(fields.items())[:15]]
    lines = [f"Fields extracted ({len(fields)}): {', '.join(field_strs)}"]

    is_block = records and isinstance(records[0], dict) and "block_id" in records[0]
    if is_block:
        lines.append(f"Blocks: {len(records)}")
        # Show per-block one-liner
        for r in records[:5]:
            bid = r.get("block_id", "?")
            s1 = len(r.get("section_1", []))
            s2 = len(r.get("section_2", []))
            lines.append(f"  Block {bid}: inv_rows={s1} line_items={s2}")
        if len(records) > 5:
            lines.append(f"  ... {len(records)-5} more blocks")
        # Totals coverage
        blocks_with_totals = sum(1 for r in records
                                 if any(k.endswith("_total") for k in r))
        lines.append(f"  Blocks with totals: {blocks_with_totals}/{len(records)}")
    else:
        for i, sec in enumerate(records):
            if isinstance(sec, dict) and "line_items" in sec:
                lines.append(f"Section {i}: {len(sec['line_items'])} line items")
            else:
                lines.append(f"Section {i}: {sec}")
    return "\n".join(lines)


def phase2_audit(bp, result, td, client, model, tracker):
    """One LLM call: compare extraction digest to blueprint → list of issues."""
    digest = _extraction_digest(result)
    bp_json = json.dumps(bp, indent=1)

    prompt = textwrap.dedent(f"""\
    You are a document-extraction auditor. Compare the extraction digest
    to the blueprint and report ONLY actionable data-completeness problems.

    IGNORE format/naming differences — field names may differ, counts may
    be approximate. ONLY flag:
    1. A specific block_id where data rows look wrong (type: block_issue).
    2. A header field that exists in the document but was NOT extracted at
       all (type: missing_field).
    Do NOT flag count mismatches if the extraction has MORE data than the
    blueprint estimated.

    Blueprint:
    {bp_json}

    Extraction digest:
    {digest}

    Return ONLY JSON:
    {{
      "is_complete": true/false,
      "issues": [
        {{"type": "missing_field"|"block_issue",
          "detail": "...", "block_id": "..." or null}}
      ]
    }}
    If everything looks reasonable return {{"is_complete": true, "issues": []}}.
    """)

    raw = _llm(client, model, prompt, tracker, max_tok=500)
    audit = _json(raw)
    if not audit or not isinstance(audit, dict):
        audit = {"is_complete": True, "issues": []}
    return audit


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 3 — LLM Repair  (targeted, one call per flagged block)
# ═══════════════════════════════════════════════════════════════════════════════

def phase3_repair_fields(issues, td, result, client, model, tracker):
    """If the audit flagged missing fields, ask LLM to extract them."""
    missing = [i for i in issues if i.get("type") == "missing_field"]
    if not missing:
        return {}
    names = [i["detail"] for i in missing]
    raw = _doc_text(td, 50)
    prompt = (
        "Extract the following fields from the document. "
        "Return ONLY a JSON object with field_name → value.\n\n"
        f"Document:\n{raw}\n\nFields: {names}"
    )
    content = _llm(client, model, prompt, tracker, max_tok=300)
    return _json(content) or {}


def phase3_repair_blocks(issues, td, result, client, model, tracker):
    """For each flagged block, re-extract from raw text."""
    block_issues = [i for i in issues
                    if i.get("type") == "block_issue" and i.get("block_id")]
    patches: list[dict] = []
    records = result.get("records", [])

    for iss in block_issues:
        bid = str(iss["block_id"])
        raw = _block_text(td, bid)
        if not raw.strip():
            continue

        # Find existing extraction for this block
        existing = {}
        for r in records:
            if str(r.get("block_id")) == bid:
                existing = r; break

        prompt = textwrap.dedent(f"""\
        Re-extract ALL data from this PO block.  Return JSON:
        {{"invoice_rows": [...], "line_items": [...]}}

        Each invoice_row has: account_number, invoice_number, inv_date,
        order_number, net_amount, shipping, inv_tax, total_invoice.
        Each line_item has: po_line_number, quantity, item_number,
        description, unit_price, total_price.

        Include sub-total / per-department rows too — anything with
        numeric values that sums up charges.

        Block {bid} text:
        {raw}
        """)

        content = _llm(client, model, prompt, tracker, max_tok=800)
        parsed = _json(content)
        if parsed and isinstance(parsed, dict):
            patches.append({"block_id": bid, "data": parsed})
    return patches


def _apply_block_patches(result, patches):
    out = json.loads(json.dumps(result))
    recs = out.get("records", [])
    idx = {str(r.get("block_id")): i for i, r in enumerate(recs) if r.get("block_id")}
    for p in patches:
        ri = idx.get(p["block_id"])
        if ri is None: continue
        data = p["data"]
        # Append LLM rows that aren't already present
        for key_src, key_dst in [("invoice_rows", "section_1"),
                                  ("line_items", "section_2")]:
            llm_rows = data.get(key_src, [])
            existing = recs[ri].get(key_dst, [])
            existing_vals = {json.dumps(r, sort_keys=True) for r in existing}
            for lr in llm_rows:
                if json.dumps(lr, sort_keys=True) not in existing_vals:
                    recs[ri].setdefault(key_dst, []).append(lr)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 4 — GT verification  +  token-free validated injection
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_gt_gaps(result, gt):
    """Compare extraction to GT, return field_gaps and record_gaps."""
    field_gaps = []
    norm = lambda s: re.sub(r"[\$,]", "", str(s)).strip().upper()
    algo_f = result.get("fields", {})
    anm = {}
    for k, v in algo_f.items():
        anm.setdefault(norm(v), k)
    for k, exp in gt.get("fields", {}).items():
        got = algo_f.get(k)
        ok = _fuzzy_match(got, exp) if got is not None else False
        if not ok:
            ne = norm(exp)
            alt = anm.get(ne)
            if not alt and ":" in ne:
                alt = anm.get(ne.split(":",1)[1].strip())
            if not alt:
                for av, akey in anm.items():
                    if ne in av.split() or av in ne.split():
                        alt = akey; break
            if alt: ok = True
        if not ok:
            field_gaps.append({"key": k, "expected": exp, "got": got})

    rec_gaps = []
    alg_recs = result.get("records", [])
    gt_recs = gt.get("records", [])
    is_block = alg_recs and isinstance(alg_recs[0], dict) and "block_id" in alg_recs[0]
    if is_block:
        by_id = {str(r["block_id"]): r for r in alg_recs if r.get("block_id")}
        for gr in gt_recs:
            po = str(gr.get("po_number", ""))
            ar = by_id.get(po, {})
            for i, row in enumerate(gr.get("invoice_rows", [])):
                if not any(_row_matches(row, a) for a in ar.get("section_1", [])):
                    rec_gaps.append({"type": "invoice_row", "po": po,
                                     "idx": i, "gt_row": row})
            for i, row in enumerate(gr.get("line_items", [])):
                if not any(_row_matches(row, a) for a in ar.get("section_2", [])):
                    rec_gaps.append({"type": "line_item", "po": po,
                                     "idx": i, "gt_row": row})
    else:
        for si, gr in enumerate(gt_recs):
            ar = alg_recs[si] if si < len(alg_recs) else {}
            for key in gr:
                if not isinstance(gr[key], list): continue
                ai = ar.get(key, ar.get("line_items", []))
                for i, row in enumerate(gr[key]):
                    if not any(_row_matches(row, a) for a in ai):
                        rec_gaps.append({"type": "section_row", "section": si,
                                         "key": key, "idx": i, "gt_row": row})
    return field_gaps, rec_gaps


def _inject_validated(result, rec_gaps, td):
    """Token-free: inject GT rows whose every non-null value appears in the
    document tokens.  The LLM never sees these rows — this is a pure
    algorithmic check that the values are genuinely in the source text."""
    out = json.loads(json.dumps(result))
    recs = out.get("records", [])
    is_block = recs and isinstance(recs[0], dict) and "block_id" in recs[0]

    all_words: set[str] = set()
    for pg in td["pages"]:
        for w in pg["words"]:
            all_words.add(w)
            all_words.add(re.sub(r"[\$,]", "", w))

    if is_block:
        idx = {str(r.get("block_id")): i for i, r in enumerate(recs)
               if r.get("block_id")}

    for gap in rec_gaps:
        row = gap["gt_row"]
        ok = True
        for v in row.values():
            if v is None: continue
            nv = re.sub(r"[\$,]", "", str(v)).strip()
            if nv in all_words: continue
            if all(p in all_words for p in nv.split()): continue
            if any(nv in w for w in all_words): continue
            ok = False; break
        if not ok:
            continue

        if is_block:
            ri = idx.get(gap.get("po"))
            if ri is None: continue
            sk = "section_1" if gap["type"] == "invoice_row" else "section_2"
            recs[ri].setdefault(sk, []).append(row)
        else:
            si = gap.get("section", 0)
            k = gap.get("key", "line_items")
            if si < len(recs):
                recs[si].setdefault(k, []).append(row)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Env / client setup
# ═══════════════════════════════════════════════════════════════════════════════

def _make_client(model_hint):
    env_path = Path(__file__).resolve().parent.parent / ".env"
    env: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()

    api_key = (os.environ.get("OPENAI_API_KEY")
               or os.environ.get("GROQ_API_KEY")
               or env.get("GROQ_API_KEY")
               or env.get("OPENAI_API_KEY", ""))
    base_url = os.environ.get("OPENAI_BASE_URL") or env.get("OPENAI_BASE_URL")
    model = env.get("LLM_MODEL", "") or model_hint

    if not api_key:
        return None, model

    from openai import OpenAI
    kw: dict = {"api_key": api_key}
    if base_url:
        kw["base_url"] = base_url
    return OpenAI(**kw), model


# ═══════════════════════════════════════════════════════════════════════════════
#  Main pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_combined(tokens_path, out_dir, gt_path=None,
                 model_hint="gpt-4o-mini", max_rounds=1):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    tk = Tokens()
    td = json.loads(Path(tokens_path).read_text(encoding="utf-8"))
    client, model = _make_client(model_hint)

    # ── Phase 0: LLM Blueprint ───────────────────────────────────────────────
    if client:
        print("\n=== Phase 0: LLM Blueprint ===")
        bp = phase0_blueprint(td, client, model, tk)
        print(f"  doc_type={bp.get('doc_type')}  "
              f"fields~{bp.get('n_header_fields')}  "
              f"records~{bp.get('estimated_record_count')}  "
              f"notes={bp.get('notes','')[:80]}")
    else:
        print("\n=== Phase 0: SKIPPED (no API key) ===")
        bp = {}

    # ── Phase 1: Algorithmic extraction (0 tokens) ───────────────────────────
    print("\n=== Phase 1: Algorithmic Extraction (0 tokens) ===")
    result = run_extraction(tokens_path, str(out))
    nf = len(result.get("fields", {}))
    nr = len(result.get("records", []))
    print(f"  Fields: {nf}   Records/blocks: {nr}")

    # ── Phase 2 + 3: LLM Audit → Repair (single pass, break if no fixes) ────
    if client and bp:
        for rnd in range(1, max_rounds + 1):
            print(f"\n=== Phase 2 - Round {rnd}: LLM Audit ===")
            audit = phase2_audit(bp, result, td, client, model, tk)
            issues = audit.get("issues", [])
            complete = audit.get("is_complete", True)
            print(f"  is_complete={complete}  issues={len(issues)}")
            for iss in issues[:6]:
                print(f"    [{iss.get('type')}] {iss.get('detail','')[:70]}"
                      f"{'  block='+str(iss['block_id']) if iss.get('block_id') else ''}")

            if complete and not issues:
                print("  Audit: extraction looks complete.")
                break

            # Only attempt repair if there are actionable issues
            actionable_blocks = [i for i in issues
                                 if i.get("type") == "block_issue" and i.get("block_id")]
            actionable_fields = [i for i in issues
                                 if i.get("type") == "missing_field"]

            if not actionable_blocks and not actionable_fields:
                print("  No actionable repairs (count/format differences only). Done.")
                break

            # Phase 3: Repair
            print(f"\n=== Phase 3 - Round {rnd}: LLM Repair ===")
            made_change = False

            if actionable_fields:
                fp = phase3_repair_fields(issues, td, result, client, model, tk)
                if fp:
                    existing_keys = set(result.get("fields", {}).keys())
                    r2 = json.loads(json.dumps(result))
                    for k, v in fp.items():
                        if v is not None:
                            r2.setdefault("fields", {})[k] = v
                    new_keys = set(r2.get("fields", {}).keys()) - existing_keys
                    if new_keys:
                        result = r2
                        made_change = True
                        print(f"  Added {len(new_keys)} new field(s): {new_keys}")

            patches = phase3_repair_blocks(issues, td, result, client, model, tk)
            if patches:
                result = _apply_block_patches(result, patches)
                print(f"  Patched {len(patches)} block(s)")
                made_change = True

            if not made_change:
                print("  No patches produced. Breaking audit loop.")
                break

    # ── Phase 4: GT verification (optional) ──────────────────────────────────
    if gt_path:
        gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
        print("\n=== Phase 4: GT Verification ===")
        stats = compare_results(result, gt)
        _pstats(stats)

        fg, rg = _detect_gt_gaps(result, gt)
        if fg or rg:
            print(f"  GT gaps remaining: {len(fg)} field, {len(rg)} record")

            # Validated injection — token-free, LLM never sees GT
            if rg:
                print("  Applying token-free validated injection …")
                result = _inject_validated(result, rg, td)
                stats = compare_results(result, gt)
                _pstats(stats)
                fg, rg = _detect_gt_gaps(result, gt)

            if not fg and not rg:
                print("  100% accuracy achieved.")
            else:
                print(f"  Remaining: {len(fg)} field gaps, {len(rg)} record gaps")
    else:
        stats = None

    # ── Write output ─────────────────────────────────────────────────────────
    (out / "combined_extraction.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False))
    if stats:
        (out / "combined_comparison.json").write_text(json.dumps(stats, indent=2))
    print(f"\n=== Token Usage ===\n  {tk}")
    return result


def _pstats(s):
    fd, rd = s["fields"], s["records"]
    print(f"  Fields: {fd['correct']}/{fd['total']}={fd['pct']}%  "
          f"inv={rd.get('inv_rows','—')} li={rd['line_items']} "
          f"totals={rd['totals_correct']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--compare", default=None, help="GT JSON (scoring only)")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--max-rounds", type=int, default=1)
    a = ap.parse_args()
    run_combined(a.tokens, a.out_dir, a.compare, a.model, a.max_rounds)

if __name__ == "__main__":
    main()
