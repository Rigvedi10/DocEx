# general_pipeline — Core Pipeline Stages 1-8

The main extraction pipeline from raw file to review session.

## Pipeline

```
tokenize → classify → party_id → [profile] → fields → layout → [llm] → review
    1          2          3           4          5        6        7        8
```

## Files

| File | Stage | Purpose |
|------|-------|---------|
| `tokenizer.py` | 1 | PDF/CSV/Excel/image ingestion, OCR fallback for scanned PDFs |
| `classifier.py` | 2 | Structural analysis: `flat` or `block_repeat` |
| `party_identifier.py` | 3 | Sender ID via header/email/filename/content fingerprint |
| `field_extractor.py` | 5 | 6 extraction strategies with per-strategy confidence |
| `layout_extractor.py` | 6 | Table/block extraction with column mapping |
| `llm_phases.py` | 7 | LLM blueprint → audit → repair (Ollama default) |
| `human_review.py` | 8 | Async review sessions — shows only canonical schema fields |
| `orchestrator.py` | — | Auto-prerequisite stage runner |
| `models.py` | — | All Pydantic models (LayoutProfile, AnchorMapping, AnchorContext, etc.) |
| `store.py` | — | Singleton stores with disk persistence for profiles |
| `event_bus.py` | — | In-process pub/sub for pipeline events |
| `pipeline_context.py` | — | Typed context dataclass |

## Key Models

- **`AnchorMapping`** — Maps a canonical field to its document location with 3 strategies (transform+anchor, anchor-only, bounding box) plus `AnchorContext` for text-based lookup
- **`AnchorContext`** — Label text, position (left/above/same_row), row text, page, region, nearby tokens
- **`LayoutProfile`** — Party + doc type profile with anchor mappings, transforms, validation rules, min confidences

## Review Session Flow

1. `create_session()` — Shows only canonical schema fields (not all raw fields)
2. Human accepts/rejects/edits each field
3. `approve_session()` — Infers bounding boxes + anchor context from source PDF tokens, saves as LayoutProfile to disk
