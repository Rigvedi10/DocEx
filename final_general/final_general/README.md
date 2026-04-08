# final_general — Modular Document Extraction Pipeline

Extracts structured data from **any** document (PDF, CSV, Excel, text) using a fully generic algorithm with zero hardcoded field names, document types, or vocabulary.

---

## Files

| File | Stage | Purpose |
|------|-------|---------|
| `tokenizer.py` | 1 | File detection + PDF/CSV/Excel/text ingestion |
| `classifier.py` | 2 | Structural analysis: `flat` or `block_repeat` |
| `field_extractor.py` | 3 | Key-value header field extraction (6 strategies) |
| `layout_extractor.py` | 4 | Table/block/section extraction from spatial layout |
| `llm_phases.py` | 5 | LLM blueprint, audit, repair (Ollama default) |
| `orchestrator.py` | -- | Smart orchestrator with auto-prerequisite resolution |
| `api.py` | -- | FastAPI server wrapping the orchestrator |

---

## Orchestrator — Auto-Prerequisite Resolution

The orchestrator ensures stages always run in the correct order. If you call a later stage on a raw file, it automatically runs all prerequisite stages first.

**Dependency chain:**
```
tokenize (1) → classify (2) → fields (3) → layout (4) → llm (5)
```

### Three ways to use it

**1. Full pipeline** — runs all stages:
```python
from final_general.orchestrator import run_pipeline

result = run_pipeline("invoice.pdf")
print(result["extraction"]["fields"])
print(result["tokens"])
```

**2. Run up to a stage** — from raw file, auto-runs all prerequisites:
```python
from final_general.orchestrator import run_up_to_stage

# "I want fields from this PDF" — tokenizer + classifier run automatically
data = run_up_to_stage("fields", "invoice.pdf")
print(data["_fields"])

# "I just want to know the document type"
data = run_up_to_stage("classify", "report.pdf")
print(data["_doc_type"])  # "flat" or "block_repeat"
```

**3. Run a single stage** — on pre-computed input, no prerequisites:
```python
from final_general.orchestrator import stage_tokenize, run_from_stage

# Tokenize first, then classify separately
tok = stage_tokenize("invoice.pdf")
cls = run_from_stage("classify", tok)
print(cls["_doc_type"])
```

### CLI Usage

```bash
# Full pipeline
python -m final_general.orchestrator invoice.pdf --out result.json

# Run up to a specific stage
python -m final_general.orchestrator invoice.pdf --stage classify
python -m final_general.orchestrator invoice.pdf --stage fields
python -m final_general.orchestrator invoice.pdf --stage layout

# Run a single stage on pre-computed input
python -m final_general.orchestrator tokens.json --only classify
python -m final_general.orchestrator classified.json --only fields
```

**Stage name aliases** (all equivalent):
| Stage | Aliases |
|-------|---------|
| tokenize | `token`, `tok`, `1` |
| classify | `class`, `cls`, `2` |
| fields | `field`, `extract_fields`, `3` |
| layout | `extract`, `table`, `4` |
| llm | `audit`, `repair`, `5` |

---

## Individual Stage Details

### Stage 1: `tokenizer.py` — File Ingestion

Detects file type and converts to structured tokens. Every other stage depends on this.

| Input | Output |
|-------|--------|
| PDF | `{pages: [{page, words, boxes, image_w, image_h}]}` |
| CSV | `{doc_type, fields: {columns, row_count}, records: [...]}` |
| Excel | `{doc_type, fields: {sheets, total_rows}, records: {sheet: [...]}}` |
| Text | `{doc_type, fields: {line_count}, records: [{line, text}]}` |

For CSV/Excel/text, tokenization produces the final extraction directly. Stages 2-5 only apply to PDFs.

```bash
python -m final_general.tokenizer invoice.pdf --out tokens.json
```

### Stage 2: `classifier.py` — Document Classification

Analyzes spatial token patterns to determine document structure. Zero LLM, zero hardcoding.

| Result | Meaning |
|--------|---------|
| `flat` | Single/few-page form (invoices, bank statements, reports) |
| `block_repeat` | Multi-page doc with repeating anchor blocks (e.g. PO records) |

Exposes internals for inspection:
- `find_repeating_tokens()` — boilerplate tokens on every page
- `find_block_anchor()` — left-margin phrase marking each block
- `analyze_structure()` — full `DocStructure` dataclass

```bash
python -m final_general.classifier tokens.json
```

### Stage 3: `field_extractor.py` — Header Field Extraction

Pulls key-value pairs from document headers using six spatial strategies:

| Strategy | Example |
|----------|---------|
| Colon-label | `Invoice #: INV770958` |
| Gap-split | `Ship To   Boston MA` |
| Dollar-value | `Subtotal $ 31,191.00` |
| Parenthesized | `Account (804433613)` |
| Date-columns | `From 01/01/2026  To 01/15/2026` |
| Contextual | `*** DUE ON 03/16/2026 ***` |

```bash
python -m final_general.field_extractor tokens.json
```

### Stage 4: `layout_extractor.py` — Table & Block Extraction

Detects table structures and maps data rows to column positions.

**For flat documents:** finds the column-header row, maps tokens to columns by nearest x-position, filters non-data rows (separators, labels, footers).

**For block-repeat documents:** uses anchor sequences to find block boundaries, extracts per-block invoice rows and line items into sections.

```bash
python -m final_general.layout_extractor tokens.json --out extraction.json
```

### Stage 5: `llm_phases.py` — LLM Audit & Repair

Three optional LLM calls to catch fields the algorithm missed:

| Phase | Purpose | Typical tokens |
|-------|---------|----------------|
| Blueprint | Describe document structure from page 1-2 | ~200 |
| Audit | Compare extraction to blueprint, flag gaps | ~300 |
| Repair | Extract only the flagged missing fields | ~200 |

Default: **Ollama** at `localhost:11434` with model `llama3`.

Override via `.env` file:
```env
OPENAI_API_KEY=sk-...          # use OpenAI
LLM_MODEL=gpt-4o-mini          # different model
OPENAI_BASE_URL=https://...    # custom endpoint
```

```bash
python -m final_general.llm_phases tokens.json extraction.json
```

---

## API Server

```bash
uvicorn final_general.api:app --port 8000
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | LLM status and model info |
| `/extract` | POST | Upload any file, get stage-by-stage JSON |

Docs: `http://localhost:8000/docs`

---

## Quick Examples

```python
# Full extraction of any file
from final_general.orchestrator import run_pipeline
result = run_pipeline("invoice.pdf")

# Just classify a document
from final_general.orchestrator import run_up_to_stage
data = run_up_to_stage("classify", "report.pdf")
print(data["_doc_type"])  # "flat"

# Extract only header fields (auto-tokenizes and classifies first)
data = run_up_to_stage("fields", "statement.pdf")
print(data["_fields"])  # {"account_number": "4172533004", ...}

# Chain stages manually for full control
from final_general.orchestrator import stage_tokenize, run_from_stage
tok = stage_tokenize("invoice.pdf")
cls = run_from_stage("classify", tok)
fld = run_from_stage("fields", cls)
lay = run_from_stage("layout", fld)
print(lay["_result"]["fields"])
print(lay["_result"]["records"])
```
