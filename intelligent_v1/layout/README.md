# layout — Profile Resolution, Mapping, and Learning

## How Profiles Work

1. **`map_to_schema()`** — Algorithmically maps extracted raw fields to canonical schema fields using key similarity + value-type scoring. No LLM needed.

2. **Human reviews** in Screen 1 — corrects any wrong mappings by editing field values.

3. **`build_profile_from_review()`** — On approval, infers bounding boxes for the corrected values from the source document's token stream and saves a complete LayoutProfile.

4. **Next extraction** — The saved profile is loaded by `layout_profiler.py` and used to map fields directly without re-guessing.

## Files

| File | Purpose |
|------|---------|
| `profile_builder.py` | `map_to_schema()` + `build_profile_from_review()` |
| `layout_profiler.py` | Stage 4: resolve profile + load schema |
| `profile_resolver.py` | 4-level matching priority chain |
| `promotion.py` | Merge approved mappings (protects human origin) |
| `profile_layouts/` | Persisted LayoutProfile JSON files |

## What A Profile Contains

```json
{
  "party_id": "igloo",
  "doc_info_type": "INVOICE",
  "schema_id": "grainger_invoice",
  "anchor_mappings": [
    {
      "source_key": "net_invoice_amount",
      "canonical_key": "subtotal",
      "confidence": 0.95,
      "bounding_box": [594, 289, 740, 305],
      "transform_type": "regex_capture",
      "transform_config": {"pattern": "[\\d,]+\\.?\\d*", "group": 0}
    }
  ],
  "min_confidences": {"subtotal": 0.76, "tax": 0.76}
}
```
