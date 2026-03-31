# PDF Extractor

A plan-driven document extraction system that pulls structured data from PDFs, invoices, bank statements, and other document types. All extraction rules live in JSON plan files — no hardcoded document logic.

## How It Works

```
PDF / Image
    │
    ▼
normalize_pdf.py / normalize_image.py
    │  (produces tokens.json — word positions + bounding boxes)
    ▼
extract.py
    │  (applies plan.json — anchor rules, column ranges, regex filters)
    ▼
Structured JSON output
    │
    ├─ app.py             (Streamlit UI — explore, sort, export)
    ├─ new_app.py         (FastAPI REST API)
    └─ orchestrator.py    (LLM iterative improvement loop)
```

The extraction engine is purely geometric — it matches words by position relative to anchor keywords. No ML required for basic extraction. LLM integration is optional and used only for plan generation and iterative repair.

## Components

| File | Role |
|------|------|
| `extract.py` | Core extraction engine. Reads `plan.json` + `tokens.json`, extracts fields using anchor/pick rules. |
| `normalize_pdf.py` | Converts a PDF to `tokens.json` (word text + bounding boxes). Uses pdfplumber with OCR fallback. |
| `normalize_image.py` | Converts a single image to `tokens.json` via Tesseract OCR. |
| `app.py` | Streamlit UI for plan-driven extraction. Upload plan + tokens, browse results, export CSV/JSON. |
| `orchestrator.py` | CLI tool that runs iterative LLM-powered improvement: extract → measure coverage → LLM patches → repeat. |
| `orchestrator_app.py` | Streamlit dashboard for the orchestrator. Shows round-by-round coverage metrics and LLM patch diffs. |
| `new_app.py` | FastAPI server with a 5-phase pipeline (classify → extract → LLM blueprint → LLM repair → ground-truth compare). |
| `stat_agent.py` | Generates 3 diverse extraction plans for a new document using an LLM. |
| `tabular.py` | Utility for table extraction by column header + x-position mapping. |
| `template/` | 28 pre-built extraction plans (GP invoice, Grainger, bank statements, generic). |
| `statistics_agent/` | Advanced pipelines, generic algorithms, ground-truth validation, and 71 test invoices. |

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For OCR fallback (image PDFs), also install Tesseract:
```bash
# macOS
brew install tesseract

# Ubuntu/Debian
apt-get install tesseract-ocr
```

### 2. Set LLM credentials (optional — only needed for plan generation and LLM features)

```bash
# .env or shell environment
export GROQ_API_KEY=gsk_...
# or
export OPENAI_API_KEY=sk_...
export OPENAI_BASE_URL=https://api.openai.com/v1
export LLM_MODEL=llama-3.3-70b-versatile   # or gpt-4o, etc.
```

### 3. Tokenize a PDF

```bash
python normalize_pdf.py input.pdf --out_dir normalized_out --dpi 200
# Produces: normalized_out/tokens.json
```

### 4. Extract using a plan

```bash
python extract.py --plan template/gp.json --tokens normalized_out/tokens.json --out result.json
```

### 5. Browse results in the web UI

```bash
streamlit run app.py
# Opens http://localhost:8501
# Upload plan.json + tokens.json (or a PDF directly)
```

## Running the REST API

```bash
uvicorn new_app:app --reload --port 8000
```

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/extract` | Upload PDF, run full 5-phase pipeline, return extracted JSON |
| `POST` | `/extract/named/{name}` | Extract a known document by name (`gp`, `grainger`, `cash`, `invoice_1`…`invoice_60`) |
| `POST` | `/extract/batch` | Batch-run pre-loaded server-side documents (no file upload) |
| `GET` | `/health` | Health check + LLM provider status |

### Sending a PDF and getting extracted JSON

```bash
curl -X POST http://localhost:8000/extract \
  -F "file=@invoice.pdf"
```

The response contains the **extracted data** under the `"extraction"` key, alongside per-phase diagnostic info:

```json
{
  "filename": "invoice.pdf",
  "tokenize": { "pages": 2, "total_words": 430 },
  "phase0_classification": { "doc_type": "invoice" },
  "phase1_algo": {
    "fields": { "po_number": "12345", "vendor": "Acme Corp" },
    "records_count": 5
  },
  "phase2_blueprint": { ... },
  "phase2_audit": { "is_complete": true, "issues_count": 0 },
  "phase3_repair": { "skipped": true },
  "phase4_gt": { "skipped": true, "reason": "no_gt_available" },
  "tokens": { "llm_calls": 2, "total_tokens": 1650 },
  "elapsed_seconds": 3.4,
  "extraction": {
    "fields": { "po_number": "12345", "vendor": "Acme Corp", "invoice_date": "2024-01-15" },
    "records": [
      { "item": "Widget A", "qty": "10", "unit_price": "5.00", "total": "50.00" }
    ]
  }
}
```

**The `extraction` field is the final structured output.** The phase fields are diagnostic — they show what each stage contributed.

> **Note:** Phases 2 and 3 (LLM audit + repair) only run if `GROQ_API_KEY` or `OPENAI_API_KEY` is set. Without an LLM key, you still get the full algorithmic extraction from Phase 1 — just no LLM-powered corrections.
```

### Batch endpoint — pre-loaded documents only

`POST /extract/batch` does **not** accept file uploads. It runs against documents already on the server's disk and returns results for all of them in one response.

```bash
# Run all 60 test invoices + GP, Grainger, Cash
curl -X POST "http://localhost:8000/extract/batch"

# Limit to first 10 invoices, skip special docs
curl -X POST "http://localhost:8000/extract/batch?max_invoices=10&include_special=false"
```

Query parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_invoices` | `60` | How many of the 60 test invoices to process (1–60) |
| `include_special` | `true` | Also run GP, Grainger, and Cash bank statement |

The response groups results into `invoice_results`, `special_results`, and a `summary`:

```json
{
  "invoice_results": [
    {
      "file": "invoice_1.pdf",
      "accuracy_pct": 88.9,
      "fields_matched": 8,
      "fields_total": 9,
      "field_details": { "po_number": { "match": true }, ... },
      "elapsed": 2.1
    },
    ...
  ],
  "special_results": [
    { "file": "GP.xlsx.pdf", "doc_type": "invoice", "phase4": { ... } },
    { "file": "grainger.pdf", "doc_type": "invoice", "phase4": { ... } },
    { "file": "Cash 10.31.25.pdf", "doc_type": "bank_statement", "phase4": { ... } }
  ],
  "summary": {
    "invoices_processed": 60,
    "overall_accuracy": 85.3,
    "perfect_extractions": 12,
    "per_field_accuracy": { "po_number": { "matched": 57, "total": 60, "pct": 95.0 }, ... },
    "aggregate_tokens": { "calls": 120, "total_tokens": 98400 },
    "elapsed_seconds": 310.5
  }
}
```

> If you need to extract your own PDFs in bulk, call `POST /extract` once per file — the batch endpoint is for benchmarking against the built-in test dataset only.

## Generating a Plan for a New Document

If you have a document with no existing plan:

```bash
python stat_agent.py --pdf new_document.pdf --out_dir template
# Produces: template/new_document_plan_a.json
#           template/new_document_plan_b.json
#           template/new_document_plan_c.json
```

Three plans are generated with different anchor strategies (anchor-right, anchor-below, spatial-zone). Use the one with highest field coverage.

## LLM Iterative Improvement

To automatically improve a plan's coverage using LLM-proposed patches:

```bash
python orchestrator.py \
  --plan template/gp.json \
  --tokens normalized_out/tokens.json \
  --max_rounds 3
```

Or run it interactively through the Streamlit dashboard:

```bash
streamlit run orchestrator_app.py
```

The orchestrator will:
1. Extract with the current plan and measure field coverage
2. Send failing fields to the LLM to propose JSON patches
3. Apply patches and re-extract
4. Repeat up to `--max_rounds` times

Round-by-round artifacts (plan, extraction, LLM input/output, coverage metrics, diffs) are saved to the `stages/` directory.

## Plan JSON Format

Plans are JSON files that tell the extractor what to look for and where:

```json
{
  "profile_id": "my_invoice",
  "layouts": [
    {
      "page_scope": [1],
      "fields": {
        "po_number": {
          "anchor": ["P.O. Number", "PO#"],
          "pick": "first_match_right_of_anchor"
        },
        "invoice_date": {
          "anchor": ["Invoice Date"],
          "pick": "first_match_right_of_anchor"
        },
        "line_items": {
          "type": "table",
          "headers": ["Item", "Qty", "Unit Price", "Total"],
          "pick": "column_range"
        }
      }
    }
  ]
}
```

**Picking strategies:**
- `first_match_right_of_anchor` — first word to the right of the anchor keyword
- `first_match_left_of_anchor` — first word to the left
- `collect_same_row_until_word` — all words on the same row until a stop-word
- `column_range` — all words within specified x-coordinate boundaries

## Docker

```bash
docker build -t pdfextractor .
docker run -p 8000:8000 \
  -e GROQ_API_KEY=gsk_... \
  pdfextractor
```

The default `CMD` runs `app.py`. Edit the `dockerfile` to switch to `new_app.py` (FastAPI) or another entry point.

## Project Structure

```
pdfextractor/
├── extract.py              # Core extraction engine
├── normalize_pdf.py        # PDF → tokens.json
├── normalize_image.py      # Image → tokens.json
├── app.py                  # Streamlit UI
├── orchestrator.py         # LLM iterative improvement (CLI)
├── orchestrator_app.py     # LLM iterative improvement (Streamlit)
├── new_app.py              # FastAPI server
├── stat_agent.py           # LLM plan generator
├── tabular.py              # Table extraction utility
├── pdftoimage.py           # PDF → PNG pages
├── requirements.txt
├── dockerfile
├── template/               # Pre-built extraction plans
│   ├── gp.json
│   ├── grainger_plan_a.json
│   ├── doc_plan_a.json
│   └── ...
├── stages/                 # Orchestrator round artifacts
│   ├── round_1/
│   ├── round_2/
│   └── round_3/
└── statistics_agent/       # Advanced pipelines + test data
    ├── combined.py
    ├── full_general_app.py
    ├── checker.py
    └── REALISTIC_SUPPLIER_INVOICE_DATASET/   # 71 test invoices + ground_truth.json
```

## Key Dependencies

| Category | Packages |
|----------|----------|
| PDF processing | pdfplumber, pdf2image, pdfminer.six |
| OCR | pytesseract, Pillow, opencv-python-headless |
| Web | FastAPI, Streamlit, uvicorn |
| Data | pandas, numpy, pydantic |
| ML (optional) | torch, transformers |
| LLM | requests, tenacity (any OpenAI-compatible API) |
