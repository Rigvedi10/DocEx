# schema — Canonical Schema Definitions

Defines the expected output fields for each document information type (INVOICE, PO, etc.). Schemas are persisted as JSON files — no seeding needed.

## Files

| File | Purpose |
|------|---------|
| `schema.py` | CanonicalField, CanonicalSchema, SchemaStore (disk-persisted) |
| `schema_store/` | JSON files — each schema saved as `{id}_v{version}.json` |

## Creating Schemas

**Via the Streamlit app**: Pipeline tab → schema selector → "Create a Schema" expander if none exist.

**Via code**:
```python
from intelligent_v1.schema import schema_store, CanonicalSchema, CanonicalField

schema_store.save(CanonicalSchema(
    schema_id="standard_invoice",
    doc_info_type="INVOICE",
    version=1,
    fields=[
        CanonicalField(field_key="invoice_number", type="string",
                       required_for_delivery=True, confidence_threshold=0.85),
        CanonicalField(field_key="total", type="currency",
                       required_for_delivery=True, confidence_threshold=0.80),
    ],
))
```

## Persistence

Schemas are saved to `schema_store/` as JSON on every `save()` call and auto-loaded from disk on import. No data loss on restart. No seed script needed.
