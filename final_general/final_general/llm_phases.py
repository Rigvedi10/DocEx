"""
llm_phases.py — Stage 6: LLM blueprint, audit, and repair.

Three phases (each optional, each a single LLM call):
  Blueprint  — Ask LLM to describe the document's structure from page 1-2 text
  Audit      — Compare the algorithmic extraction digest to the blueprint
  Repair     — Extract any fields the audit flagged as missing

Default: Ollama at localhost:11434. Override with .env or env vars.
Token-minimised: each prompt sends only compact page text, not full document.

Standalone usage:
    python -m final_general.llm_phases tokens.json extraction.json
"""

import json, os, sys
from pathlib import Path

from .tokenizer import page_lines

# ── Token tracker ─────────────────────────────────────────────────────────────

class Tokens:
    """Tracks LLM call count and token usage."""
    def __init__(self):
        self.calls = 0
        self.prompt = 0
        self.completion = 0

    def add(self, usage):
        self.calls += 1
        self.prompt += usage.prompt_tokens
        self.completion += usage.completion_tokens

    @property
    def total(self):
        return self.prompt + self.completion

    def to_dict(self):
        return {"calls": self.calls, "prompt": self.prompt,
                "completion": self.completion, "total": self.total}

# ── Client factory ────────────────────────────────────────────────────────────

def make_client(model_hint="llama3"):
    """Create OpenAI-compatible client. Default: Ollama at localhost:11434.
    Set OPENAI_API_KEY / GROQ_API_KEY in env or .env to use cloud providers."""
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    env = {}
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

    # Default to Ollama if no explicit key
    if not api_key:
        base_url = base_url or "http://localhost:11434/v1"
        api_key = "ollama"

    from openai import OpenAI
    kw = {"api_key": api_key}
    if base_url:
        kw["base_url"] = base_url
    return OpenAI(**kw), model

# ── LLM call + JSON parser ───────────────────────────────────────────────────

def llm_call(client, model, prompt, tracker, max_tok=400):
    """Single LLM call. Returns raw text response."""
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=max_tok)
    tracker.add(r.usage)
    return r.choices[0].message.content

def parse_json(text):
    """Robustly extract JSON from LLM response (handles markdown fences)."""
    if not text:
        return None
    t = text.strip()
    # Try markdown code blocks first
    if "```" in t:
        for p in t.split("```")[1:]:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            try:
                return json.loads(p)
            except Exception:
                continue
    try:
        return json.loads(t)
    except Exception:
        pass
    # Fallback: find first JSON object or array
    for a, b in [("[", "]"), ("{", "}")]:
        s, e = t.find(a), t.rfind(b)
        if s != -1 and e > s:
            try:
                return json.loads(t[s:e + 1])
            except Exception:
                continue
    return None

# ── Phase: Blueprint ──────────────────────────────────────────────────────────

def phase_blueprint(td, client, model, tracker):
    """One LLM call: page 1-2 text → structural blueprint JSON."""
    n = len(td["pages"])
    pg0 = "\n".join(page_lines(td["pages"][0])[:35])
    pg1 = "\n".join(page_lines(td["pages"][1])[:30]) if n > 1 else ""
    prompt = f"""Analyze this document and return a JSON blueprint of its structure.
Page 1 ({n} total pages):
{pg0}
{"Page 2:" if pg1 else ""}
{pg1}

Return ONLY a JSON object:
{{"doc_type":"block_repeat" or "flat","header_fields":["field_name",...],"n_header_fields":<int>,"record_type":"po_blocks" or "line_items_table","estimated_record_count":<int>,"notes":"<any special observations>"}}"""
    raw = llm_call(client, model, prompt, tracker, max_tok=400)
    bp = parse_json(raw)
    if not bp or not isinstance(bp, dict):
        bp = {"doc_type": "unknown", "header_fields": [],
              "n_header_fields": 0, "estimated_record_count": 0, "notes": ""}
    return bp

# ── Phase: Audit ──────────────────────────────────────────────────────────────

def _extraction_digest(result):
    """One-screen summary of extraction for the audit prompt."""
    fields = result.get("fields", {})
    records = result.get("records", [])
    fstrs = [f"{k}={str(v)[:25]}" for k, v in list(fields.items())[:15]]
    lines = [f"Fields extracted ({len(fields)}): {', '.join(fstrs)}"]
    is_block = records and isinstance(records[0], dict) and "block_id" in records[0]
    if is_block:
        lines.append(f"Blocks: {len(records)}")
        for r in records[:5]:
            bid = r.get("block_id", "?")
            lines.append(f"  Block {bid}: inv={len(r.get('section_1',[]))} li={len(r.get('section_2',[]))}")
        if len(records) > 5:
            lines.append(f"  ... {len(records) - 5} more")
    else:
        for i, sec in enumerate(records):
            if isinstance(sec, dict) and "line_items" in sec:
                lines.append(f"Section {i}: {len(sec['line_items'])} line items")
    return "\n".join(lines)

def phase_audit(bp, result, td, client, model, tracker):
    """One LLM call: compare extraction digest to blueprint → issues list."""
    digest = _extraction_digest(result)
    bp_json = json.dumps(bp, indent=1)
    prompt = f"""You are a document-extraction auditor. Compare the extraction digest to the blueprint and report ONLY actionable data-completeness problems.
IGNORE format/naming differences. ONLY flag:
1. A specific block_id where data rows look wrong (type: block_issue).
2. A header field that exists in the document but was NOT extracted (type: missing_field).
Do NOT flag count mismatches if extraction has MORE data than estimated.

Blueprint:
{bp_json}

Extraction digest:
{digest}

Return ONLY JSON:
{{"is_complete":true/false,"issues":[{{"type":"missing_field"|"block_issue","detail":"...","block_id":"..." or null}}]}}
If everything looks reasonable return {{"is_complete":true,"issues":[]}}.
"""
    raw = llm_call(client, model, prompt, tracker, max_tok=500)
    audit = parse_json(raw)
    if not audit or not isinstance(audit, dict):
        audit = {"is_complete": True, "issues": []}
    return audit

# ── Phase: Repair ─────────────────────────────────────────────────────────────

def phase_repair_fields(issues, td, result, client, model, tracker):
    """One LLM call: extract fields the audit flagged as missing."""
    missing = [i for i in issues if i.get("type") == "missing_field"]
    if not missing:
        return {}
    names = [i["detail"] for i in missing]
    all_lines = []
    for p in td["pages"]:
        all_lines.extend(page_lines(p))
    raw_text = "\n".join(all_lines[:50])
    prompt = (f"Extract the following fields from the document. "
              f"Return ONLY a JSON object with field_name -> value.\n\n"
              f"Document:\n{raw_text}\n\nFields: {names}")
    content = llm_call(client, model, prompt, tracker, max_tok=300)
    return parse_json(content) or {}

# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tokens_path = sys.argv[1]
    extraction_path = sys.argv[2] if len(sys.argv) > 2 else None

    td = json.loads(Path(tokens_path).read_text(encoding="utf-8"))
    tk = Tokens()
    client, model = make_client()

    bp = phase_blueprint(td, client, model, tk)
    print(f"Blueprint: {json.dumps(bp, indent=2)}")

    if extraction_path:
        result = json.loads(Path(extraction_path).read_text(encoding="utf-8"))
        audit = phase_audit(bp, result, td, client, model, tk)
        print(f"Audit: complete={audit.get('is_complete')} issues={len(audit.get('issues', []))}")

        if not audit.get("is_complete") and audit.get("issues"):
            patches = phase_repair_fields(audit["issues"], td, result, client, model, tk)
            print(f"Repair: {patches}")

    print(f"Tokens: {tk.to_dict()}")
