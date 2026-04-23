"""
tokenizer.py — Stage 1: Ingest any file and produce a structured token dict.

Supports:
  - PDF (native text)  → word + bounding-box tokens per page (pdfplumber)
  - PDF (scanned/image) → OCR via pytesseract, or LLM vision fallback
  - Image (png/jpg/tiff/bmp/webp) → OCR via pytesseract, or LLM vision fallback
  - CSV / TSV           → list of row dicts (pandas)
  - Excel (.xlsx/.xls)  → dict of sheet_name → list of row dicts (pandas)
  - Text / other        → line-by-line fallback

Standalone usage:
    python -m intelligent_v1.tokenizer <filepath> [--out tokens.json]
"""

import base64, io, json, os, re, sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pdfplumber
from ..logger.trace import trace

SCALE = 2.0  # coordinate scale so boxes match ~1200-1700px width
OCR_WORD_THRESHOLD = 20  # if a PDF page has fewer words, try OCR

# ── File type detection ──────────────────────────────────────────────────────

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}

@trace
def detect_file_type(filepath: str) -> str:
    """Detect file type from name. PDF checked first (handles 'GP.xlsx.pdf')."""
    name = Path(filepath).name.lower()
    if name.endswith(".pdf"):
        return "pdf"
    ext = Path(name).suffix
    if ext in IMAGE_EXTS:
        return "image"
    if name.endswith(".csv"):
        return "csv"
    if name.endswith(".tsv"):
        return "tsv"
    if ".xlsx" in name or name.endswith(".xls"):
        return "excel"
    if ext in (".txt", ".log", ".json", ".xml", ".html", ".htm"):
        return "text"
    return "other"

# ── OCR helpers ──────────────────────────────────────────────────────────────

_TESSERACT_CMD_RESOLVED = False


@trace
def _ensure_tesseract_cmd() -> bool:
    """Point pytesseract at the tesseract binary on Windows where it isn't
    on PATH by default. Idempotent: only probes the filesystem once.
    Returns True if a usable binary was located (or we trust PATH)."""
    global _TESSERACT_CMD_RESOLVED
    if _TESSERACT_CMD_RESOLVED:
        return True
    try:
        import shutil
        import pytesseract
    except ImportError:
        return False
    if shutil.which("tesseract"):
        _TESSERACT_CMD_RESOLVED = True
        return True
    for cand in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"),
    ):
        if cand and Path(cand).exists():
            pytesseract.pytesseract.tesseract_cmd = cand
            _TESSERACT_CMD_RESOLVED = True
            return True
    return False


@trace
def _ocr_image(image) -> list[dict]:
    """Run pytesseract on a PIL Image. Returns list of {text, x0, y0, x1, y1}."""
    try:
        import pytesseract
    except ImportError:
        return []
    if not _ensure_tesseract_cmd():
        return []
    try:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    results = []
    for i, txt in enumerate(data["text"]):
        txt = txt.strip()
        if not txt:
            continue
        try:
            conf = int(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1
        results.append({
            "text": txt,
            "x0": data["left"][i],
            "y0": data["top"][i],
            "x1": data["left"][i] + data["width"][i],
            "y1": data["top"][i] + data["height"][i],
            "conf": conf,
        })
    return results


@trace
def _ocr_quality_score(ocr: list[dict]) -> float:
    """Quality metric for an OCR pass — counts ONLY confident words. Used
    to compare rotations. Word-count alone is misleading because tesseract
    happily emits garbage tokens (e.g. '9ZOZ/OL/EO' for an upside-down
    '03/10/2026') with low confidence. We weight high-confidence words
    heavily so the rotation that produces real text wins."""
    if not ocr:
        return 0.0
    confs = [r.get("conf", -1) for r in ocr]
    confident = [c for c in confs if c >= 60]
    return len(confident) + 0.01 * sum(c for c in confs if c >= 0)


@trace
def _best_ocr_rotation(image) -> tuple[list[dict], int]:
    """Try OCR at 0°, 90°, 180°, 270° and pick the rotation that yields the
    cleanest text. Scoring uses confidence (not raw word count) because a
    page rotated 180° still yields ~the same number of garbage tokens as
    the upright orientation.

    Strong bias toward 0°: a non-zero rotation must beat 0° by ≥ 20 % AND
    score significantly better on an English-dictionary hit ratio. Two
    rotations within ~5 % of each other can't usually be told apart by
    tesseract's confidence (e.g. Forestry's 660 vs 648), but one of them
    is the TRUE orientation and the other spins the main body text
    sideways. Defaulting to 0° is safer than letting rotation win a
    coin-flip and silently garbling the layout.
    """
    scored: list[tuple[list[dict], int, float]] = []
    for deg in (0, 90, 180, 270):
        rotated = image.rotate(-deg, expand=True) if deg else image
        ocr = _ocr_image(rotated)
        score = _ocr_quality_score(ocr)
        scored.append((ocr, deg, score))
    # Always try 0° first as baseline
    zero = next(s for s in scored if s[1] == 0)
    best = zero
    for ocr, deg, score in scored:
        if deg == 0:
            continue
        # Require BOTH significant confidence margin AND better English
        # dictionary hit ratio to override the zero-rotation baseline.
        if score <= zero[2] * 1.20:
            continue
        rot_words = [r["text"] for r in ocr]
        zero_words = [r["text"] for r in zero[0]]
        rot_dict = _english_word_hit_ratio(rot_words)
        zero_dict = _english_word_hit_ratio(zero_words)
        if rot_dict <= zero_dict:
            continue
        if score > best[2]:
            best = (ocr, deg, score)
    return best[0], best[1]


@trace
def _vision_ocr_text(image) -> str:
    """Send a page image to the configured vision LLM and return the
    raw text it reads back. Empty string on any failure / refusal /
    missing model configuration. Shared by the fallback tokenizer path
    (`_ocr_image_llm`) AND the always-on token-voting merge — so the
    network round-trip cost is paid at most once per page.
    """
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    env = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()

    vision_model = (os.environ.get("LLM_VISION_MODEL")
                    or env.get("LLM_VISION_MODEL", ""))
    if not vision_model:
        return ""

    api_key = (os.environ.get("OPENAI_API_KEY")
               or os.environ.get("GROQ_API_KEY")
               or env.get("OPENAI_API_KEY")
               or env.get("GROQ_API_KEY", "")
               or "ollama")
    base_url = (os.environ.get("OPENAI_BASE_URL")
                or env.get("OPENAI_BASE_URL")
                or "http://localhost:11434/v1")

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=vision_model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": (
                        "Extract ALL text from this document image. Return ONLY "
                        "the raw text exactly as it appears, preserving line "
                        "breaks. The image may be rotated — read it in whatever "
                        "orientation makes the text readable. Do not summarize "
                        "or add commentary."
                    )},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,{b64}"
                    }},
                ],
            }],
            temperature=0,
            max_tokens=2000,
        )
        text = resp.choices[0].message.content or ""
    except Exception:
        return ""

    low = text.lower()
    refusal_markers = (
        "i'm sorry", "i am sorry", "i can't", "i cannot", "i am unable",
        "safety guidelines", "violates", "i don't see", "no text",
        "appears to be empty", "as an ai",
    )
    if any(m in low for m in refusal_markers):
        return ""
    return text


@trace
def _ocr_image_llm(image) -> list[dict]:
    """Vision-based OCR: send the page image to a vision LLM and parse
    the response into word tokens. Used both as a fallback (when
    pytesseract is unavailable or yields too little text) and as the
    always-on second-pass merge source (see `_merge_tokens_with_vision`).

    Works with both Ollama (local multimodal models like minicpm-v /
    llava) and cloud OpenAI-compatible vision APIs. Returns an empty
    list when no vision model is configured, the model refuses, or the
    HTTP call fails.
    """
    text = _vision_ocr_text(image)
    if not text:
        return []
    results = []
    for word in text.split():
        word = word.strip()
        if word:
            results.append({"text": word, "x0": 0, "y0": 0, "x1": 0, "y1": 0})
    return results


# ── PDF tokenization (native + OCR fallback) ─────────────────────────────────

_VOWEL_SET = set("aeiouyAEIOUY")


def _max_consonant_run(word: str) -> int:
    """Longest run of consecutive consonants in `word`. Used as a
    structural signal for corrupted PDF tokenization — real English
    tokens rarely have > 3 consecutive consonants; fonts with bad
    encoding produce strings like 'FORFSTRY' whose max run blows up
    (RFSTR, 5). Purely structural, no dictionary lookup."""
    run = 0
    best = 0
    for ch in word:
        if not ch.isalpha():
            run = 0
            continue
        if ch in _VOWEL_SET:
            run = 0
        else:
            run += 1
            if run > best:
                best = run
    return best


@trace
def _word_is_suspicious(word: str) -> bool:
    """Heuristic: does this word look like it might be a font-corruption
    artefact that a vision LLM could correct? The vision merge only
    touches SUSPICIOUS words — running merge on every token would swap
    correct words for vision hallucinations. A word is suspicious if:

      • It contains an unusual consonant run (≥ 4 consecutive
        consonants), which is rare in real English.
      • It's ≥ 4 letters and has no vowels at all.
      • It's ≥ 6 letters long AND not in the English dictionary
        (catches single-character substitutions that keep letter
        patterns plausible but break word identity, e.g. 'SUPPITFRS'
        for 'SUPPLIERS'). Length gate keeps legitimate short
        abbreviations (RNCN, WRKMN, etc.) out of the swap path.

    Pure numerics, short acronyms (PO, NO, EA, etc.), and normal words
    are NOT suspicious and will be left alone.
    """
    if len(word) < 4:
        return False
    if not any(c.isalpha() for c in word):
        return False
    if _max_consonant_run(word) >= 4:
        return True
    alpha = [c for c in word if c.isalpha()]
    if alpha and not any(c in _VOWEL_SET for c in alpha) and len(alpha) >= 4:
        return True
    # Dictionary miss on a long word — but only when a dictionary is
    # actually loaded (empty set means we skipped the check).
    if len(alpha) >= 6:
        en = _english_wordlist()
        if en:
            core = "".join(c for c in word if c.isalpha()).lower()
            if core and core not in en:
                return True
    return False


@trace
def _merge_tokens_with_vision(
    base_words: list[str],
    base_boxes: list[list[int]],
    vision_text: str,
) -> tuple[list[str], list[list[int]]]:
    """Merge pdfplumber / tesseract tokens with vision-LLM OCR output by
    word-level fuzzy voting — but only for words that look suspicious.

    For each SUSPICIOUS base token (consonant run ≥ 4, vowel-less, etc.
    — see `_word_is_suspicious`) we find the closest fuzzy match in the
    vision-LLM stream. If the vision version is a close-but-not-
    identical match (one-letter font substitution like 'FORFSTRY' →
    'FORESTRY') we swap it in while keeping the base bbox. Correct
    words are left alone so the merge can't introduce regressions on
    documents the base tokenizer already handled perfectly.
    """
    if not base_words or not vision_text:
        return base_words, base_boxes

    import difflib

    vision_tokens = [t for t in vision_text.split() if t]
    if not vision_tokens:
        return base_words, base_boxes

    # Group vision tokens by length for O(1) lookup per base token.
    by_len: dict[int, list[str]] = {}
    for t in vision_tokens:
        by_len.setdefault(len(t), []).append(t)

    out_words: list[str] = []
    out_boxes: list[list[int]] = []
    for w, bbox in zip(base_words, base_boxes):
        # Skip normal-looking words entirely — merging them risks
        # swapping a correct token for a vision hallucination.
        if not _word_is_suspicious(w):
            out_words.append(w)
            out_boxes.append(bbox)
            continue

        n = len(w)
        candidates: list[str] = []
        for dl in (-1, 0, 1):
            candidates.extend(by_len.get(n + dl, ()))
        if not candidates:
            out_words.append(w)
            out_boxes.append(bbox)
            continue

        if w in candidates:
            out_words.append(w)
            out_boxes.append(bbox)
            continue

        # Best case-insensitive ratio match. Tighter threshold (0.75)
        # since we already filtered to suspicious words.
        w_lower = w.lower()
        best_match: str | None = None
        best_ratio = 0.0
        for cand in candidates:
            r = difflib.SequenceMatcher(None, w_lower, cand.lower()).ratio()
            if r > best_ratio:
                best_ratio = r
                best_match = cand
        if best_match and best_ratio >= 0.75 and best_ratio < 1.0:
            # Preserve base case-pattern
            if w.isupper() and not best_match.isupper():
                best_match = best_match.upper()
            elif w[:1].isupper() and len(w) > 1 and w[1:].islower():
                best_match = best_match.capitalize()
            out_words.append(best_match)
            out_boxes.append(bbox)
        else:
            out_words.append(w)
            out_boxes.append(bbox)
    return out_words, out_boxes


_EN_DICT_CACHE: set[str] | None = None


@trace
def _english_wordlist() -> set[str]:
    """Lazy-load the NLTK English words corpus (or download it on first
    call). Returns a set of lowercase English words for membership
    checks. If NLTK isn't available or the download fails we return an
    empty set — callers must treat that as "dictionary unavailable"
    and fall back to structural heuristics."""
    global _EN_DICT_CACHE
    if _EN_DICT_CACHE is not None:
        return _EN_DICT_CACHE
    try:
        import nltk
        try:
            from nltk.corpus import words as _nltk_words
            raw = _nltk_words.words()
        except LookupError:
            nltk.download("words", quiet=True)
            from nltk.corpus import words as _nltk_words
            raw = _nltk_words.words()
        _EN_DICT_CACHE = {w.lower() for w in raw}
    except Exception:
        _EN_DICT_CACHE = set()
    return _EN_DICT_CACHE


@trace
def _english_word_hit_ratio(words: list[str]) -> float:
    """Return the fraction of alpha-only words in `words` that appear
    in the loaded English dictionary. Used as a dictionary-based
    corruption signal — complements the consonant-run heuristic in
    `_page_text_looks_corrupted`. A clean page returns ≥ 0.75; a
    document with systematic font substitutions (`FORESTRY →
    FORFSTRY`, `IGLOO → IGLOQ`) drops well below that even though
    most per-word letter patterns look benign.

    Returns 1.0 (i.e. "looks fine") when the dictionary isn't
    available or when there aren't enough alpha words to measure — so
    callers that OR this with the structural check are never
    pessimistically pushed to OCR on dict-less systems."""
    en = _english_wordlist()
    if not en:
        return 1.0
    # Consider alpha-only words of length ≥ 3, lowercased. Reject
    # common abbreviation endings like trailing punctuation so
    # 'FORESTRY,' still matches 'forestry'.
    filtered = []
    for w in words:
        core = "".join(c for c in w if c.isalpha())
        if len(core) >= 3:
            filtered.append(core.lower())
    if len(filtered) < 20:
        return 1.0
    hits = sum(1 for w in filtered if w in en)
    return hits / len(filtered)


@trace
def _page_text_looks_corrupted(words: list[str]) -> bool:
    """Heuristic: does this page's extracted text look like pdfplumber
    couldn't decode the font correctly? Signals we act on:
      • > 25 % of multi-letter words have a consonant run ≥ 5 (very
        unusual in real English — a dictionary-free structural tell).
      • total word count is reasonable (so we don't flag truly empty
        pages; those are handled by the < OCR_WORD_THRESHOLD branch).
    """
    if not words or len(words) < 20:
        return False
    multi = [w for w in words if len(w) >= 4 and any(c.isalpha() for c in w)]
    if len(multi) < 10:
        return False
    corrupted = sum(1 for w in multi if _max_consonant_run(w) >= 5)
    return (corrupted / len(multi)) >= 0.25


@trace
def pdf_to_tokens(pdf_path: str) -> dict:
    """Convert a PDF into {pages: [{page, words, boxes, ...}]}.

    Pipeline per page:
      1. pdfplumber — fast native-text extraction (baseline).
      2. Tesseract OCR fallback — kicks in when pdfplumber found too
         few words or its output looks structurally corrupted
         (`_page_text_looks_corrupted`).
      3. **Always-on vision-LLM second pass** — when a vision model is
         configured, also render the page and ask the LLM to read it,
         then run `_merge_tokens_with_vision` to FUZZY-MATCH each
         current word against the vision-LLM stream and swap in the
         vision version when they're close but not identical. Fixes
         single-character font substitutions (`FORESTRY → FORFSTRY`,
         `IGLOO → IGLOQ`) that consonant-run heuristics can't detect
         while keeping pdfplumber / tesseract bounding boxes intact.
         Costs one extra vision call per page (~5-10 s locally); worth
         it for broken-font PDFs.

    Rendering is done at most once per page — the OCR fallback and
    vision merge share the PIL image."""
    pdf = pdfplumber.open(pdf_path)
    pages = []
    for i, p in enumerate(pdf.pages):
        ws, bs = [], []
        page_w = int(p.width * SCALE)
        page_h = int(p.height * SCALE)
        rotation = 0
        rendered_img = None  # lazy-initialised PIL image, shared downstream

        for w in p.extract_words():
            ws.append(w["text"])
            bs.append([int(w["x0"] * SCALE), int(w["top"] * SCALE),
                       int(w["x1"] * SCALE), int(w["bottom"] * SCALE)])

        # Trigger OCR fallback in three cases:
        #   1. pdfplumber found too few words (scanned page).
        #   2. pdfplumber's output LOOKS corrupted (broken font encoding
        #      — e.g. Forestry's 'FORFSTRY' — detected structurally via
        #      consonant-run heuristic).
        #   3. Dictionary-based corruption: fewer than 60% of alpha-
        #      words appear in an English dictionary. Catches cases the
        #      consonant heuristic misses — e.g. single-character
        #      substitutions that keep letter patterns plausible.
        needs_ocr = (
            len(ws) < OCR_WORD_THRESHOLD
            or _page_text_looks_corrupted(ws)
            or _english_word_hit_ratio(ws) < 0.60
        )
        if needs_ocr:
            try:
                rendered_img = p.to_image(resolution=200).original

                # Try pytesseract with auto-rotation detection
                ocr, rot = _best_ocr_rotation(rendered_img)
                ocr_words = [r["text"] for r in ocr]

                # Fall back to LLM vision OCR when tesseract failed,
                # its output looks structurally corrupted, OR most
                # words don't match an English dictionary.
                tesseract_corrupted = (
                    _page_text_looks_corrupted(ocr_words)
                    or _english_word_hit_ratio(ocr_words) < 0.60
                )
                if len(ocr) < OCR_WORD_THRESHOLD or tesseract_corrupted:
                    llm_ocr = _ocr_image_llm(rendered_img)
                    if llm_ocr and len(llm_ocr) >= OCR_WORD_THRESHOLD:
                        ocr = llm_ocr
                        rot = 0  # LLM OCR has no spatial info to rotate

                # Accept OCR output when it's larger than pdfplumber,
                # OR pdfplumber looked corrupted AND OCR produced
                # reasonable text.
                accept_ocr = (
                    len(ocr) > len(ws)
                    or (
                        _page_text_looks_corrupted(ws)
                        and len(ocr) >= max(OCR_WORD_THRESHOLD, len(ws) // 2)
                    )
                )
                if accept_ocr:
                    ws = [r["text"] for r in ocr]
                    bs = [[int(r["x0"] * SCALE), int(r["y0"] * SCALE),
                           int(r["x1"] * SCALE), int(r["y1"] * SCALE)]
                          for r in ocr]
                    rotation = rot
                    if rot in (90, 270):
                        page_w, page_h = page_h, page_w
            except Exception:
                pass

        # ── Vision-LLM token-level voting pass ─────────────────────
        # Run a vision-LLM read of the page and fuzzy-match each
        # SUSPICIOUS-looking base token against its output (see
        # `_word_is_suspicious`). Catches single-character font
        # substitutions ('FORFSTRY' → 'FORESTRY') that structural
        # heuristics miss. Correct words are filtered out by the
        # suspicion gate so the merge can't regress clean PDFs.
        #
        # Fire the vision call when either:
        #   • at least one base word looks suspicious (structural
        #     consonant-run / no-vowel signal), OR
        #   • the page's dictionary-hit ratio is below 70 % — a
        #     stronger catch for systematic font substitutions that
        #     keep letter patterns plausible but break word identity.
        #     Kept under real-world business PO ratios (Sierra ≈ 0.78,
        #     Choctaw ≈ 0.71) where the dict misses come from legit
        #     SKU codes / abbreviations, not OCR corruption.
        # AND the page has enough words for the round trip to pay for
        # itself.
        suspicious_count = sum(1 for w in ws if _word_is_suspicious(w))
        dict_ratio = _english_word_hit_ratio(ws)
        should_verify = suspicious_count >= 1 or dict_ratio < 0.70
        if should_verify and len(ws) >= OCR_WORD_THRESHOLD:
            try:
                if rendered_img is None:
                    rendered_img = p.to_image(resolution=200).original
                vision_img = rendered_img
                if rotation:
                    vision_img = rendered_img.rotate(-rotation, expand=True)
                vision_text = _vision_ocr_text(vision_img)
                if vision_text:
                    ws, bs = _merge_tokens_with_vision(ws, bs, vision_text)
            except Exception:
                pass

        pages.append({
            "page": i + 1, "page_image_path": "",
            "image_w": page_w, "image_h": page_h,
            "rotation": rotation,
            "words": ws, "boxes": bs,
        })
    pdf.close()
    return {"source_pdf": str(pdf_path), "dpi": 144, "pages": pages}

# ── Image tokenization (pure OCR) ────────────────────────────────────────────

@trace
def image_to_tokens(image_path: str) -> dict:
    """Convert an image file to tokens via OCR.

    Strategy: raster images are usually lower-fidelity than PDF-rendered
    pages, so we use vision-LLM OCR (when available) as the *primary*
    text source and fall back to pytesseract. Pytesseract is still used
    to obtain bounding boxes for frontend overlays — the LLM words are
    matched against tesseract tokens by normalised-form equality so we
    get LLM-quality text with tesseract coordinates where possible."""
    from PIL import Image
    img = Image.open(image_path)
    w, h = img.size

    tess_ocr, rot = _best_ocr_rotation(img)
    rotated = img.rotate(-rot, expand=True) if rot else img
    llm_ocr = _ocr_image_llm(rotated)

    # Pick the best text source. If the LLM responded with substantially more
    # (or cleaner) tokens, use its words — they're usually more accurate on
    # low-resolution scans. Otherwise fall back to tesseract.
    use_llm = len(llm_ocr) >= max(OCR_WORD_THRESHOLD, int(0.7 * len(tess_ocr)))
    if use_llm and llm_ocr:
        # Build an index of tesseract tokens by normalised form so LLM words
        # that match can borrow tesseract's bounding box. Words the LLM
        # emitted that tesseract didn't see get bbox=(0,0,0,0) so they still
        # participate in extraction even if their on-page location is unknown.
        @trace
        def _norm(w: str) -> str:
            return "".join(c for c in w.lower() if c.isalnum())
        tess_index: dict[str, list[dict]] = {}
        for t in tess_ocr:
            tess_index.setdefault(_norm(t["text"]), []).append(t)
        merged = []
        for lw in llm_ocr:
            n = _norm(lw["text"])
            cand = tess_index.get(n, [])
            if cand:
                t = cand.pop(0)  # first-come-first-served
                merged.append({**lw, "x0": t["x0"], "y0": t["y0"],
                               "x1": t["x1"], "y1": t["y1"]})
            else:
                merged.append(lw)
        ocr = merged
    else:
        ocr = tess_ocr

    ws = [r["text"] for r in ocr]
    bs = [[int(r["x0"] * SCALE), int(r["y0"] * SCALE),
           int(r["x1"] * SCALE), int(r["y1"] * SCALE)] for r in ocr]
    if rot in (90, 270):
        w, h = h, w
    return {
        "source_image": str(image_path), "dpi": 200,
        "pages": [{
            "page": 1, "page_image_path": str(image_path),
            "image_w": int(w * SCALE), "image_h": int(h * SCALE),
            "rotation": rot,
            "words": ws, "boxes": bs,
        }],
    }

# ── CSV / TSV / Excel / Text extraction ───────────────────────────────────────

@trace
def extract_csv(filepath: str) -> dict:
    """Read CSV into {doc_type, fields, records}."""
    df = pd.read_csv(filepath)
    records = [{col: (None if pd.isna(row[col]) else row[col])
                for col in df.columns} for _, row in df.iterrows()]
    return {"doc_type": "csv",
            "fields": {"columns": list(df.columns), "row_count": len(df)},
            "records": records}

@trace
def extract_tsv(filepath: str) -> dict:
    """Read TSV (tab-separated) into {doc_type, fields, records}."""
    df = pd.read_csv(filepath, sep="\t")
    records = [{col: (None if pd.isna(row[col]) else row[col])
                for col in df.columns} for _, row in df.iterrows()]
    return {"doc_type": "tsv",
            "fields": {"columns": list(df.columns), "row_count": len(df)},
            "records": records}

@trace
def extract_excel(filepath: str) -> dict:
    """Read Excel into {doc_type, fields, records} with all sheets."""
    xls = pd.ExcelFile(filepath)
    sheets = {}
    for name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=name).dropna(how="all")
        sheets[name] = [{col: (None if pd.isna(row[col]) else row[col])
                         for col in df.columns} for _, row in df.iterrows()]
    return {"doc_type": "excel",
            "fields": {"sheets": list(xls.sheet_names),
                        "total_rows": sum(len(v) for v in sheets.values())},
            "records": sheets}

@trace
def extract_text(filepath: str) -> dict:
    """Fallback: read as lines of text."""
    text = Path(filepath).read_text(encoding="utf-8", errors="replace")
    lines = text.strip().split("\n")
    return {"doc_type": "text",
            "fields": {"line_count": len(lines), "char_count": len(text)},
            "records": [{"line": i + 1, "text": l} for i, l in enumerate(lines)]}

# ── Helper: tokens → readable text lines ─────────────────────────────────────

@trace
def page_lines(page_dict: dict) -> list[str]:
    """Group tokens on one page into text lines by y-bucket."""
    rows: dict[int, list] = defaultdict(list)
    for w, b in zip(page_dict["words"], page_dict["boxes"]):
        rows[(b[1] // 10) * 10].append((b[0], w))
    return [" ".join(w for _, w in sorted(rows[y])) for y in sorted(rows)]


@trace
def page_line_tokens(page_dict: dict) -> list[list[tuple]]:
    """Like page_lines() but returns the underlying tokens + boxes so
    downstream callers can do positional / x-range analysis (e.g. aligning
    values to column-header x-ranges). Each row is a list of
    (x0, word, bbox) tuples sorted left-to-right."""
    rows: dict[int, list] = defaultdict(list)
    for w, b in zip(page_dict["words"], page_dict["boxes"]):
        rows[(b[1] // 10) * 10].append((b[0], w, b))
    return [sorted(rows[y], key=lambda t: t[0]) for y in sorted(rows)]

# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Tokenize any document")
    ap.add_argument("filepath")
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    ftype = detect_file_type(args.filepath)
    if ftype == "pdf":      result = pdf_to_tokens(args.filepath)
    elif ftype == "image":  result = image_to_tokens(args.filepath)
    elif ftype == "csv":    result = extract_csv(args.filepath)
    elif ftype == "tsv":    result = extract_tsv(args.filepath)
    elif ftype == "excel":  result = extract_excel(args.filepath)
    else:                   result = extract_text(args.filepath)

    out = args.out or f"{Path(args.filepath).stem}_tokens.json"
    Path(out).write_text(json.dumps(result, indent=2, default=str,
                                     ensure_ascii=False), encoding="utf-8")
    print(f"Tokenized {ftype} → {out}")
