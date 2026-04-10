# api — FastAPI Endpoints

HTTP API layer wrapping the pipeline, review, queue, profiles, and validation.

## Files

| File | Routes | Screen |
|------|--------|--------|
| `api.py` | `/extract`, `/review/*` | Screen 1 — Mapping Review |
| `queue_api.py` | `/api/queue/*` | Screen 2 — Review Queue |
| `profile_api.py` | `/api/profiles/*` | Screen 3 — Profile Builder |
| `validation_api.py` | `/api/validation/*` | Validation rules + failed records |
| `main.py` | Mounts all routers | Entrypoint |

## Run

```bash
cd Final_pdf_planer
uvicorn intelligent_v1.api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

## Key Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/extract` | POST | Upload file → full pipeline + review session |
| `/review/{id}` | GET | Mapping screen data |
| `/review/{id}/field/{key}` | PUT | Accept/reject/edit one field |
| `/api/queue` | GET | SLA-sorted pending jobs |
| `/api/queue/{id}/quick-approve` | POST | One-click approve (>= 85% confidence) |
| `/api/profiles/{id}` | GET | Full party profile |
| `/api/profiles/{id}/promote` | POST | Merge approved mappings |
| `/api/validation/rules` | GET/POST | CRUD for validation rules |
| `/api/validation/test` | POST | Test rules against sample data |
| `/api/validation/failed/{id}/override` | POST | Admin override of failed records |
