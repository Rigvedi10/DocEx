# layout — Profile System + Confidence Scoring

Manages layout profiles, field mapping, confidence scoring, and profile application.

## Files

| File | Purpose |
|------|---------|
| `layout_profiler.py` | Stage 4: resolve profile using 4-level priority chain |
| `profile_resolver.py` | Match (party_id, doc_info_type, file_type) to a profile |
| `profile_builder.py` | `map_to_schema()` (algo+validation+LLM) + `build_profile_from_review()` |
| `profile_applier.py` | Apply a saved profile using 3-strategy cascade |
| `confidence_scorer.py` | 7-signal weighted confidence (see below) |
| `promotion.py` | Merge approved mappings (protects human-origin) |
| `profile_layouts/` | Persisted profile JSON files |

## Field Mapping (no saved profile)

`map_to_schema()` runs three passes:
1. **Algo + validation filter** — Score by key similarity + value-type, reject candidates that fail type checks (e.g. text value for a currency field)
2. **LLM matching** — Small token-minimal Ollama call for unmatched fields
3. **Fill None** — Remaining unmatched fields shown as "not found"

## Profile Application (saved profile exists)

`apply_profile()` tries three strategies per field, in order:
1. **Transform + anchor** — Find label text, extract adjacent token, apply transform
2. **Anchor only** — Find label text, extract raw adjacent token
3. **Bounding box** — Grab token at stored coordinates

## Confidence Scoring

`compute_confidence()` combines 7 signals into a weighted score (0.0-1.0):

| Signal | Weight | Source |
|--------|--------|--------|
| Extraction strategy | 25% | field_extractor.py strategy type |
| Validation agreement | 20% | rule_generator.py type checks |
| Anchor consistency | 15% | Past approved profiles in store |
| Value pattern | 15% | Regex format matching vs canonical type |
| Spatial consistency | 5% | Page region (header/body/footer) |
| Cross-field coherence | 10% | Numeric fields adding up (total = sub+tax+ship) |
| Document completeness | 10% | Fraction of schema fields matched |

## Profile Lifecycle

```
First extraction → algo mapping → human corrects → approve
  → bounding boxes + anchor context inferred from PDF tokens
  → LayoutProfile saved to profile_layouts/
  → Next extraction uses saved profile (3-strategy cascade)
```
