#!/usr/bin/env python3
"""Benchmark token_reducea and token_reduceb against the six_tokenreduce baseline."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))

TOKENS_PATH = str(ROOT / "statistics_agent/final_output/results_grainger/grainger_tokens/tokens.json")
EXTRACT_PY  = str(ROOT / "extract.py")
REF_PATH    = str(ROOT / "result_grainger.json")
BASE_PLAN   = str(ROOT / "statistics_agent/final_output/results_four_grainger/combined_plan.json")
BASE_EXT    = str(ROOT / "statistics_agent/final_output/results_four_grainger/extraction_base.json")
REF_FIELDS  = [
    "account_number", "tax", "shipping_charges", "date_to",
    "total_due", "date_from", "due_date", "net_invoice_amount",
]

GROQ_API_KEY  = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY", "")
GROQ_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL     = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")


def llm_timed(prompt: str):
    t0 = time.perf_counter()
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_API_KEY}"},
        json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
              "max_tokens": 8192, "temperature": 0.2},
        timeout=180,
    )
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    d = resp.json()
    u = d.get("usage", {})
    return d["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0), elapsed


def get_tok_text(mod, p1_obj: dict) -> str:
    if hasattr(mod, "format_tokens_compact_grouped"):
        return mod.format_tokens_compact_grouped(p1_obj)
    if hasattr(mod, "format_tokens_row_grouped"):
        return mod.format_tokens_row_grouped(p1_obj)
    return mod.format_tokens_for_prompt(p1_obj)


def get_prompt(mod, tok_text: str, ref_b: str, s_key: str, strat: dict) -> str:
    try:
        return mod.build_prompt(
            tokens_text=tok_text, ref_plan_b=ref_b,
            strategy_key=s_key, strategy_name=strat["name"],
            strategy_instructions=strat["instructions"],
            doc_stem="doc", plan_label=strat["label"],
        )
    except TypeError:
        return mod.build_prompt(
            tokens_text=tok_text, ref_plan_b=ref_b,
            strategy_name=strat["name"],
            strategy_instructions=strat["instructions"],
            doc_stem="doc", plan_label=strat["label"],
        )


def merge_plans(base_plan: dict, base_ext: dict, plans: dict, strategies: list[str]) -> dict:
    merged = copy.deepcopy(base_plan)
    overridden: set[str] = set()
    for s_key in strategies:
        plan = plans.get(s_key)
        if not isinstance(plan, dict):
            continue
        for layout in plan.get("layouts", []):
            if not isinstance(layout, dict):
                continue
            pages = layout.get("page_scope", {})
            if not isinstance(pages, dict):
                continue
            if 1 not in pages.get("pages", []):
                continue
            fields = layout.get("fields", {})
            if not isinstance(fields, dict):
                continue
            fa = {
                fn: fs for fn, fs in fields.items()
                if fn not in overridden
                and not (base_ext.get("fields") or {}).get(fn)
            }
            if fa:
                merged["layouts"].append({
                    "name": f"statfix_{s_key}",
                    "page_scope": {"pages": [1]},
                    "fields": fa,
                })
                overridden.update(fa.keys())
    return merged


def run_extract(merged_plan: dict) -> dict:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tf:
        json.dump(merged_plan, tf)
        plan_tmp = tf.name
    out_tmp = plan_tmp.replace(".json", "_out.json")
    try:
        subprocess.run(
            [sys.executable, EXTRACT_PY,
             "--plan", plan_tmp, "--tokens", TOKENS_PATH, "--out", out_tmp],
            capture_output=True, text=True, timeout=60, cwd=str(ROOT),
        )
        if Path(out_tmp).exists():
            return json.loads(Path(out_tmp).read_text(encoding="utf-8"))
        return {}
    finally:
        for p in (plan_tmp, out_tmp):
            try:
                os.unlink(p)
            except OSError:
                pass


def clean_and_dedup(ext: dict) -> dict:
    # Strip outer parens from header fields
    for k, v in list((ext.get("fields") or {}).items()):
        if v:
            s = str(v).strip()
            if s.startswith("(") and s.endswith(")") and len(s) > 2:
                ext["fields"][k] = s[1:-1].strip()
    # Dedup records by po_number
    seen: dict = {}
    order: dict = {}
    best: dict = {}
    for rec in (ext.get("records") or []):
        k = str(rec.get("po_number", ""))
        sc = (sum(1 for v in rec.values() if v not in (None, "")) +
              sum(len(v) for v in rec.values() if isinstance(v, list)))
        if k not in seen:
            seen[k] = True
            order[k] = len(order)
            best[k] = (sc, rec)
        elif sc > best[k][0]:
            best[k] = (sc, rec)
    ext["records"] = [best[k][1] for k in sorted(order, key=lambda x: order[x])]
    return ext


def score(ext: dict, ref: dict) -> tuple[int, int, int, int, int]:
    rff  = {k: ref["fields"][k] for k in REF_FIELDS if k in ref.get("fields", {})}
    hits = sum(
        1 for k, rv in rff.items()
        if str(rv).strip() == str((ext.get("fields") or {}).get(k, "")).strip()
    )
    nr  = len(ext.get("records") or [])
    nir = sum(len(r.get("invoice_rows") or []) for r in (ext.get("records") or []))
    nli = sum(len(r.get("line_items") or []) for r in (ext.get("records") or []))
    return hits, len(rff), nr, nir, nli


def run_pipeline(mod_name: str, strategies: list[str] = ["d", "e", "f"]) -> dict:
    mod     = __import__(mod_name)
    tok_obj = mod.load_tokens(TOKENS_PATH)
    ref_b   = mod.load_reference_plan(str(ROOT / "template" / "grainger.json"))
    p1      = {**tok_obj, "pages": [p for p in tok_obj["pages"] if p.get("page") == 1]}
    tok_text = get_tok_text(mod, p1)

    plans: dict = {}
    tpt = tct = 0
    tt = 0.0

    for s_key in strategies:
        strat  = mod.ALL_STRATEGIES[s_key]
        prompt = get_prompt(mod, tok_text, ref_b, s_key, strat)
        raw, pt, ct, t = llm_timed(prompt)
        tpt += pt; tct += ct; tt += t
        try:
            plans[s_key] = mod.extract_json(raw)
        except Exception:
            plans[s_key] = None
        print(f"  plan_{s_key.upper()}: {pt}p/{ct}c  {t:.1f}s")

    base_plan = json.loads(Path(BASE_PLAN).read_text(encoding="utf-8"))
    base_ext  = json.loads(Path(BASE_EXT).read_text(encoding="utf-8"))
    clean_and_dedup(base_ext)

    merged = merge_plans(base_plan, base_ext, plans, strategies)
    ext    = run_extract(merged)
    ext    = clean_and_dedup(ext)

    ref = json.loads(Path(REF_PATH).read_text(encoding="utf-8"))
    hits, tot_h, nr, nir, nli = score(ext, ref)
    rr  = len(ref.get("records") or [])
    rir = sum(len(r.get("invoice_rows") or []) for r in ref.get("records", []))
    rli = sum(len(r.get("line_items")  or []) for r in ref.get("records", []))

    return {
        "module":    mod_name,
        "tok_chars": len(tok_text),
        "tpt": tpt, "tct": tct, "tt": round(tt, 1),
        "h":  f"{hits}/{tot_h}",
        "r":  f"{nr}/{rr}",
        "ir": f"{nir}/{rir}",
        "li": f"{nli}/{rli}",
    }


def main() -> None:
    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY in environment.", file=sys.stderr)
        sys.exit(1)

    # six_tokenreduce already verified — use cached baseline to save tokens
    baseline = {
        "module": "six_tokenreduce (cached)",
        "tok_chars": 2580, "tpt": 12646, "tct": 3038, "tt": 10.0,
        "h": "8/8", "r": "41/41", "ir": "55/55", "li": "111/111",
    }
    results = [baseline]

    for mod_name in ["token_reducea", "token_reduceb"]:
        print(f"\n--- {mod_name} ---")
        r = run_pipeline(mod_name)
        results.append(r)
        print(f"  H={r['h']}  R={r['r']}  IR={r['ir']}  LI={r['li']}")
        print(f"  p_tok={r['tpt']}  tot={r['tpt']+r['tct']}  time={r['tt']}s")

    print()
    print("=" * 76)
    print(f"{'Module':<28} {'tok_chars':>10} {'p_tok':>7} {'tot_tok':>8} {'time':>6}  accuracy")
    print("-" * 76)
    base_ptok = results[0]["tpt"]
    for r in results:
        pct = (1 - r["tpt"] / base_ptok) * 100 if base_ptok else 0.0
        print(
            f"{r['module']:<28} {r['tok_chars']:>10} {r['tpt']:>7} "
            f"{r['tpt']+r['tct']:>8} {r['tt']:>5.1f}s  "
            f"H={r['h']} R={r['r']} IR={r['ir']} LI={r['li']}  "
            f"({-pct:+.0f}% ptok)"
        )


if __name__ == "__main__":
    main()
