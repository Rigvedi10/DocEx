# api — FastAPI Endpoints

HTTP API layer with 4 route groups across 3 screens + validation.

## Files

| File | Routes | Purpose |
|------|--------|---------|
| `api.py` | `/extract`, `/review/*` | Screen 1 — Pipeline + Mapping Review |
| `queue_api.py` | `/api/queue/*` | Screen 2 — Review Queue |
| `profile_api.py` | `/api/profiles/*` | Screen 3 — Profile Builder |
| `validation_api.py` | `/api/validation/*` | Validation rules + failed records |
| `main.py` | — | Mounts all routers |

## Run

```bash
cd Final_pdf_planer
uvicorn intelligent_v1.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

## Key Endpoints

### Extraction + Review (Screen 1)
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/extract` | POST | Upload file → full pipeline + review session |
| `/review/{id}` | GET | Get review session (canonical fields only) |
| `/review/{id}/field/{key}` | PUT | Accept/reject/edit one field |
| `/review/{id}/approve` | POST | Approve → save LayoutProfile with anchor context |

### Queue (Screen 2)
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/queue` | GET | SLA-sorted pending jobs with badges |
| `/api/queue/{id}/quick-approve` | POST | One-click approve (>= 85% confidence) |

### Profiles (Screen 3)
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/profiles/{id}` | GET | Full profile with anchor mappings + confidence |
| `/api/profiles/{id}/mappings` | POST | Add manual mapping |
| `/api/profiles/{id}/clone/{new}` | POST | Duplicate profile |

### Validation
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/validation/rules` | GET/POST | CRUD for validation rules |
| `/api/validation/test` | POST | Test rules against sample data |
| `/api/validation/failed/{id}/override` | POST | Admin override of failed records |

## Headers (optional)
```
X-Submitter: acme-corp        (party identification)
X-Sender-Email: ap@acme.com   (email bridge)
```
