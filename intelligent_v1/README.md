# intelligent_v1 — Intelligent Document Extraction Pipeline

Universal extraction with **3-screen human-in-the-loop** review. Supports PDF (native + scanned), images, CSV, TSV, Excel. Zero hardcoded field names or document types.

---

## Architecture: 3 Screens

| Screen | File | Purpose |
|--------|------|---------|
| **Screen 1** — Mapping Review | `api.py` | Per-field accept/reject/edit with AI reasoning |
| **Screen 2** — Review Queue | `queue_api.py` | SLA-sorted job list, badges, quick-approve |
| **Screen 3** — Profile Builder | `profile_api.py` | CRUD for party layout profiles, clone, promote |

All screens share:
- `models.py` — Pydantic v2 models (FieldMapping, PartyProfile, ReviewJob)
- `store.py` — Singleton in-memory stores (job_store, profile_store)
- `promotion.py` — Shared merge logic (never overwrites human mappings)

---

## Pipeline Stages (8 stages)

```
tokenize → classify → party_id → profile → fields → layout → llm → review
    1          2          3          4         5        6       7      8 (async)
```

Stages 1-7 run synchronously. Stage 8 creates a review session (Screen 1) and a queue entry (Screen 2).

---

## API Endpoints

```bash
uvicorn intelligent_v1.main:app --port 8000
# Docs: http://localhost:8000/docs
```

### Extraction

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | LLM status, supported types, stage list |
| `/extract` | POST | Upload file → full pipeline + review session |
| `/extract/up-to/{stage}` | POST | Run up to a specific stage |

### Screen 1 — Mapping Review

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/review` | GET | List all review sessions |
| `/review/{id}` | GET | Get session (mapping screen data) |
| `/review/{id}/field/{key}` | PUT | Accept/reject/edit one field |
| `/review/{id}/bulk-accept` | POST | Auto-accept above confidence threshold |
| `/review/{id}/approve` | POST | Approve → save layout profile |
| `/review/{id}/reject` | POST | Reject session |
| `/review/{id}/final` | GET | Final extraction with corrections |

### Screen 2 — Review Queue

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/queue` | GET | List jobs sorted by SLA (filter by status, party_id) |
| `/api/queue/stats` | GET | Dashboard stats: pending, overdue, avg SLA remaining |
| `/api/queue/{id}/quick-approve` | POST | One-click approve if avg confidence >= 0.85 |

Each queue item includes computed fields:
- `time_remaining_seconds` — seconds until SLA deadline
- `avg_confidence` — mean of all field confidences
- `is_overdue` — whether SLA has passed
- `badges` — server-computed: `new_party`, `layout_changed`, `low_confidence`

### Screen 3 — Profile Builder

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/profiles` | GET | List all profiles (party_id, counts, last_updated) |
| `/api/profiles/{id}` | GET | Full profile with all mappings |
| `/api/profiles/{id}/mappings` | PUT | Replace all mappings (blocks human→AI downgrade) |
| `/api/profiles/{id}/mappings/{key}` | PATCH | Update one mapping (origin not patchable) |
| `/api/profiles/{id}/mappings` | POST | Add manual mapping (always origin=HUMAN) |
| `/api/profiles/{id}/mappings/{key}` | DELETE | Remove one mapping |
| `/api/profiles/{id}/promote` | POST | Merge approved mappings (respects human origin) |
| `/api/profiles/{id}/clone/{new_id}` | POST | Duplicate profile (clones get origin=AI) |

---

## Data Models

```python
class FieldMapping:
    source_key: str           # "inv_num" (what the document says)
    canonical_key: str        # "invoice_number" (what we call it)
    transform: Optional[str]  # optional value transform
    confidence_threshold: float
    origin: "ai" | "human"   # system-managed, never editable via PATCH
    ai_reasoning: Optional[str]

class PartyProfile:
    party_id: str
    mappings: list[FieldMapping]
    document_fingerprints: list[str]  # known doc layouts

class ReviewJob:
    job_id: str
    party_id: Optional[str]
    document_id: str
    extracted_fields: dict
    ai_mappings: list[FieldMapping]
    status: "pending" | "approved" | "rejected"
    sla_deadline: datetime
    badges: list[str]
```

---

## Promotion Logic (`promotion.py`)

Shared by quick-approve (Screen 2), submit (Screen 1), and manual promote (Screen 3):

| Existing mapping | New mapping | Result |
|-----------------|-------------|--------|
| origin=HUMAN | any | **Skip** — never overwrite human work |
| origin=AI | any | **Update** values, keep origin=AI |
| (none) | any | **Insert** with provided origin |

---

## Badge Logic (computed server-side)

| Badge | Condition |
|-------|-----------|
| `new_party` | party_id is None |
| `layout_changed` | party_id known but document fingerprint not in profile |
| `low_confidence` | average field confidence < 0.60 |

---

## Tests

```bash
# Run all 38 tests (in-memory stores, no production state touched)
python -m pytest intelligent_v1/tests/ -v
```

---

## File Structure

```
intelligent_v1/
  # Pipeline stages
  tokenizer.py           # Stage 1
  classifier.py          # Stage 2
  party_identifier.py    # Stage 3
  layout_profiler.py     # Stage 4
  field_extractor.py     # Stage 5
  layout_extractor.py    # Stage 6
  llm_phases.py          # Stage 7
  human_review.py        # Stage 8

  # Orchestration
  orchestrator.py        # Auto-prerequisite stage runner
  models.py              # Pydantic v2 models (shared)
  store.py               # Singleton stores (job_store, profile_store)
  promotion.py           # Shared merge logic

  # API (3 screens)
  api.py                 # Screen 1 — Mapping Review
  queue_api.py           # Screen 2 — Review Queue
  profile_api.py         # Screen 3 — Profile Builder
  main.py                # Mounts all routers

  # Data
  profile_layouts/       # Auto-saved profiles from approved reviews
  review_sessions/       # Persisted review session data

  # Testing
  tests/
    conftest.py          # Fixtures (in-memory stores, sample data)
    test_queue_api.py    # 18 tests for Screen 2
    test_profile_api.py  # 20 tests for Screen 3
```
