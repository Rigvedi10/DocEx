# intelligent_v1 — Intelligent Document Extraction Pipeline

Schema-driven extraction with multi-signal confidence scoring, human-in-the-loop correction, and self-learning layout profiles.

---

## How It Works

```
Upload document + select canonical schema + enter party ID
        ↓
Pipeline extracts all raw fields from the document
        ↓
Fields are mapped to the canonical schema (10 fields from 40+ raw)
  → If a saved profile exists: anchor-based lookup (3 strategies)
  → If no profile: algo matching + validation filter + LLM fallback
        ↓
Multi-signal confidence scored (7 weighted signals)
        ↓
Screen 1: reviewer sees ONLY canonical fields, corrects wrong ones
        ↓
On approval: bounding boxes + anchor context inferred from source doc
  → LayoutProfile saved with 3 lookup strategies per field
  → Next time: profile applies automatically (9/9 accuracy)
```

---

## Confidence Scoring (7 signals)

| Signal | Weight | What it measures |
|--------|--------|-----------------|
| Extraction strategy | 25% | How reliable was the extraction method |
| Validation agreement | 20% | Does the value pass type/format/range checks |
| Anchor consistency | 15% | Was this mapping approved in past profiles |
| Value pattern | 15% | Does the value format match the expected type |
| Spatial consistency | 5% | Is the value in the expected page region |
| Cross-field coherence | 10% | Do related numeric fields add up |
| Document completeness | 10% | What fraction of schema fields got matched |

---

## Profile Lookup (3 strategies, tried in order)

| # | Strategy | Example |
|---|----------|---------|
| 1 | **Transform + Anchor** | Find "NET INVOICE AMOUNT $", take next token, strip currency |
| 2 | **Anchor only** | Find "NET INVOICE AMOUNT $", take next token raw |
| 3 | **Bounding box** | Grab token at stored [x, y] coordinates |

---

## Folder Structure

```
intelligent_v1/
├── app.py                     ← Streamlit UI (Pipeline + 3 Screens)
├── main.py                    ← FastAPI entrypoint
├── README.md                  ← This file
│
├── general_pipeline/          ← Core stages 1-8
│   ├── tokenizer.py             Stage 1: PDF/CSV/Excel/image ingestion
│   ├── classifier.py            Stage 2: flat / block_repeat
│   ├── party_identifier.py      Stage 3: sender identification
│   ├── field_extractor.py       Stage 5: fields + confidence
│   ├── layout_extractor.py      Stage 6: tables + blocks
│   ├── llm_phases.py            Stage 7: LLM audit + repair
│   ├── human_review.py          Stage 8: HITL review sessions
│   ├── orchestrator.py          Auto-prerequisite stage runner
│   ├── models.py                All Pydantic data models
│   ├── store.py                 Stores (job, profile — disk-persisted)
│   ├── event_bus.py             In-process pub/sub
│   └── pipeline_context.py      Typed context dataclass
│
├── schema/                    ← Canonical schema definitions
│   ├── schema.py                CanonicalField, CanonicalSchema, SchemaStore
│   └── schema_store/            Persisted schema JSON files
│
├── layout/                    ← Profile system + confidence
│   ├── layout_profiler.py       Stage 4: profile resolution
│   ├── profile_resolver.py      4-level matching priority
│   ├── profile_builder.py       map_to_schema + build_profile_from_review
│   ├── profile_applier.py       Apply saved profile (3 strategies)
│   ├── confidence_scorer.py     7-signal weighted confidence
│   ├── promotion.py             Merge approved mappings
│   └── profile_layouts/         Persisted profile JSON files
│
├── validation/                ← Stage 7.5 validation
│   ├── validation_models.py     Rule types + violations + results
│   ├── validators.py            One function per rule category
│   ├── validation_engine.py     Run rules → pass/review/fail
│   ├── rule_registry.py         Scope-filtered rule + hook registries
│   ├── rule_generator.py        Auto-generate rules from schema types
│   ├── stage7_5_validation.py   Pipeline stage
│   └── seed_validation.py       Example rules
│
├── api/                       ← FastAPI endpoints
│   ├── api.py                   Screen 1: /extract, /review/*
│   ├── queue_api.py             Screen 2: /api/queue/*
│   ├── profile_api.py           Screen 3: /api/profiles/*
│   ├── validation_api.py        /api/validation/*
│   └── main.py                  Mounts all routers
│
├── tests/                     ← pytest tests (113 passing)
├── review_sessions/           ← Persisted review session JSON files
└── logger/                    ← Stage-by-stage JSON logger
```

---

## Run

```bash
# Streamlit app
streamlit run intelligent_v1/app.py

# FastAPI server
uvicorn intelligent_v1.main:app --port 8000

# Tests
python -m pytest intelligent_v1/tests/ -v
```
