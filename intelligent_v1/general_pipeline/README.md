# general_pipeline — Core Pipeline Stages 1-8

The main extraction pipeline from raw file to review session.

## Stages

| # | File | Stage | LLM? |
|---|------|-------|------|
| 1 | `tokenizer.py` | File ingestion (PDF/CSV/Excel/image/TSV) + OCR fallback | No |
| 2 | `classifier.py` | Document structure: `flat` or `block_repeat` | No |
| 3 | `party_identifier.py` | Sender identification (header/email/filename/content) | No |
| 4 | *(in layout/)* | Profile resolution + schema loading | No |
| 5 | `field_extractor.py` | Header field extraction with confidence + bounding box | No |
| 6 | `layout_extractor.py` | Table/block extraction with column mapping | No |
| 7 | `llm_phases.py` | LLM blueprint → audit → repair (Ollama default) | Yes |
| 8 | `human_review.py` | Async review session for HITL field correction | No |

## Supporting Files

| File | Purpose |
|------|---------|
| `orchestrator.py` | Auto-prerequisite stage runner with 8-stage chain |
| `models.py` | All Pydantic v2 data models (LayoutProfile, ReviewJob, etc.) |
| `store.py` | Singleton in-memory stores (job_store, profile_store) |
| `event_bus.py` | In-process pub/sub for pipeline events |
| `pipeline_context.py` | Typed context dataclass carrying state across stages |

## Usage

```python
from intelligent_v1.general_pipeline import run_pipeline, STAGES

result = run_pipeline("invoice.pdf", doc_info_type="INVOICE", submitter="acme_corp")
```
