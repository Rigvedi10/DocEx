"""
party_identifier.py — Stage 2b: Identify the sending party of a document.

Runs between classification and field extraction. Uses configurable signals
(checked in priority order):

  1. Submitter token  — HTTP header / API metadata (e.g. X-Submitter: acme-corp)
  2. Sender email     — From address if doc arrived via email-to-API bridge
  3. Filename pattern — Regex rules on the original filename
  4. Content fingerprint — First-page text patterns (company name, address, logo text)

Output:
  Adds _party to the pipeline data dict:
    {
      "party_id":   "acme_corp" or None,
      "party_name": "Acme Corporation" or None,
      "signal":     "content_fingerprint" (which signal matched),
      "confidence": 0.85
    }

When no party is matched, party_id is None and downstream stages proceed
without party-specific behavior (fully generic extraction).

Standalone usage:
    python -m intelligent_v1.party_identifier tokens.json
    python -m intelligent_v1.party_identifier tokens.json --submitter acme-corp
"""

import json, re, sys
from pathlib import Path
from .tokenizer import page_lines
from ..logger.trace import trace

# ── Configurable party registry ──────────────────────────────────────────────
# In production, load from a config file or database.
# Each entry: { patterns: [regex], name: str, signal_type: str }

PARTY_REGISTRY: list[dict] = [
    # Example entries (add real parties here):
    # {
    #     "party_id": "acme_corp",
    #     "party_name": "Acme Corporation",
    #     "filename_patterns": [r"acme", r"ACME"],
    #     "content_patterns": [r"ACME\s+CORP", r"acme\.com"],
    #     "email_patterns": [r"@acme\.com$"],
    #     "submitter_tokens": ["acme-corp", "acme"],
    # },
]


# ── Signal checkers (priority order) ─────────────────────────────────────────

@trace
def _check_submitter_token(submitter: str | None) -> dict | None:
    """Check if a submitter token matches a known party."""
    if not submitter:
        return None
    s = submitter.strip().lower()
    for party in PARTY_REGISTRY:
        if s in [t.lower() for t in party.get("submitter_tokens", [])]:
            return {"party_id": party["party_id"],
                    "party_name": party["party_name"],
                    "signal": "submitter_token", "confidence": 0.99}
    return None


@trace
def _check_sender_email(email: str | None) -> dict | None:
    """Check if a sender email matches a known party."""
    if not email:
        return None
    for party in PARTY_REGISTRY:
        for pat in party.get("email_patterns", []):
            if re.search(pat, email, re.IGNORECASE):
                return {"party_id": party["party_id"],
                        "party_name": party["party_name"],
                        "signal": "sender_email", "confidence": 0.95}
    return None


@trace
def _check_filename(filename: str | None) -> dict | None:
    """Check if the filename matches a known party pattern."""
    if not filename:
        return None
    for party in PARTY_REGISTRY:
        for pat in party.get("filename_patterns", []):
            if re.search(pat, filename, re.IGNORECASE):
                return {"party_id": party["party_id"],
                        "party_name": party["party_name"],
                        "signal": "filename_pattern", "confidence": 0.80}
    return None


@trace
def _check_content_fingerprint(first_page_text: str) -> dict | None:
    """Check if page-1 text matches a known party's content fingerprint."""
    if not first_page_text:
        return None
    for party in PARTY_REGISTRY:
        for pat in party.get("content_patterns", []):
            if re.search(pat, first_page_text, re.IGNORECASE):
                return {"party_id": party["party_id"],
                        "party_name": party["party_name"],
                        "signal": "content_fingerprint", "confidence": 0.85}
    return None


# ── Main identification function ──────────────────────────────────────────────

@trace
def identify_party(data: dict, submitter: str = None,
                   sender_email: str = None) -> dict:
    """Identify the sending party using all available signals.

    Args:
        data:         Pipeline data dict (must have _tokens or _result).
        submitter:    Optional submitter token from HTTP header.
        sender_email: Optional sender email from forwarding bridge.

    Returns:
        Party info dict {party_id, party_name, signal, confidence} or
        {party_id: None, ...} if no match.
    """
    filename = None
    if "_tokens" in data:
        filename = Path(data["_tokens"].get("source_pdf", "")).name
    elif "_result" in data:
        filename = data.get("_result", {}).get("doc_type", "")

    # Check signals in priority order
    result = _check_submitter_token(submitter)
    if result:
        return result

    result = _check_sender_email(sender_email)
    if result:
        return result

    result = _check_filename(filename)
    if result:
        return result

    # Content fingerprint: use first page text
    first_page_text = ""
    if "_tokens" in data and data["_tokens"].get("pages"):
        first_page_text = " ".join(
            data["_tokens"]["pages"][0].get("words", []))
    elif "_result" in data:
        recs = data["_result"].get("records", [])
        if isinstance(recs, list) and recs:
            first_page_text = str(recs[0])

    result = _check_content_fingerprint(first_page_text)
    if result:
        return result

    # No match
    return {"party_id": None, "party_name": None,
            "signal": None, "confidence": 0.0}


# ── Pipeline stage function ───────────────────────────────────────────────────

@trace
def stage_party_id(data: dict, submitter: str = None,
                   sender_email: str = None) -> dict:
    """Pipeline stage: adds _party to the data dict."""
    data["_party"] = identify_party(data, submitter, sender_email)
    return data


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Identify document sender")
    ap.add_argument("filepath", help="tokens.json or raw file")
    ap.add_argument("--submitter", default=None)
    ap.add_argument("--email", default=None)
    args = ap.parse_args()

    td = json.loads(Path(args.filepath).read_text(encoding="utf-8"))
    data = {"_tokens": td, "_ftype": "pdf"}
    party = identify_party(data, args.submitter, args.email)
    print(json.dumps(party, indent=2))
