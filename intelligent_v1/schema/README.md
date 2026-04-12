# schema — Canonical Schema Definitions

Defines the expected output fields for each document type. Schemas are persisted as JSON files — auto-loaded on startup, saved on every `schema_store.save()`.

## Files

| File | Purpose |
|------|---------|
| `schema.py` | CanonicalField, CanonicalSchema, SchemaStore (disk-persisted) |
| `schema_store/` | JSON files — each schema as `{id}_v{version}.json` |

## Schema Structure

Each `CanonicalSchema` has a `doc_info_type` (INVOICE, PO, etc.) and a list of `CanonicalField` entries:

```json
{
  "schema_id": "grainger_invoice",
  "doc_info_type": "INVOICE",
  "version": "1",
  "fields": [
    {
      "field_key": "total",
      "type": "currency",
      "required_for_delivery": true,
      "confidence_threshold": 0.85,
      "normalize": "currency-usd",
      "validation_rules": ["presence", "format_numeric", "range_positive", "cross_field_total_check"]
    }
  ]
}
```

## Field Types

Used by the validation filter and confidence scorer:
- `string` — free text (lenient validation)
- `currency` — must look like a dollar amount ($ + digits + decimals)
- `date` — must match a date pattern (MM/DD/YYYY or YYYY-MM-DD)
- `integer` — must be a whole number
- `float` — must be numeric

## How Schemas Are Used

1. **Stage 4**: Profile resolver loads the schema bound to the matched profile
2. **Field mapping**: `map_to_schema()` maps raw fields → canonical fields using type validation as a filter
3. **Confidence scoring**: Schema's `validation_rules` feed into the validation agreement signal
4. **Screen 1**: Only canonical schema fields are shown to the reviewer
5. **Approval**: Corrected values + anchor context saved per schema field in the LayoutProfile

## Create Schemas

Via the **Streamlit app**: Pipeline tab → schema selector → "Create a Schema" expander.

Via code:
```python
from intelligent_v1.schema import schema_store, CanonicalSchema, CanonicalField

schema_store.save(CanonicalSchema(
    schema_id="my_invoice", doc_info_type="INVOICE", version=1,
    fields=[CanonicalField(field_key="total", type="currency", required_for_delivery=True)],
))
```
