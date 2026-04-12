# validation — Validation Subsystem

Stage 7.5 validation + auto-generated rules from schema types + candidate filtering for field mapping.

## Files

| File | Purpose |
|------|---------|
| `validation_models.py` | 7 rule subclasses, ValidationViolation, ValidationResult, FailedRecord |
| `validators.py` | One standalone function per rule category (zero FastAPI imports) |
| `validation_engine.py` | Run all rules → compute pass/review/fail outcome |
| `rule_registry.py` | Scope-filtered rule + integration hook registries |
| `rule_generator.py` | Auto-generate rules from schema field types + candidate filter |
| `stage7_5_validation.py` | Pipeline stage: routes to fail/review/pass |
| `seed_validation.py` | Example rules across all 7 categories |

## Two Roles

### 1. Pipeline validation (Stage 7.5)
Runs between LLM repair and human review. Checks extracted values against registered rules:

| Outcome | Condition | Effect |
|---------|-----------|--------|
| `pass` | No violations | Skip review, emit delivery event |
| `review` | Warnings/soft fails | Continue to review queue with badges |
| `fail` | Any HARD_FAIL | Block delivery, store FailedRecord |

### 2. Candidate filtering (during field mapping)
`rule_generator.py` provides `filter_candidates()` and `value_passes_type()` — used by `profile_builder.map_to_schema()` to reject values that fail type checks before scoring. For example, a text string can't be a currency field.

## Rule Categories

| Category | Default Severity | Example |
|----------|-----------------|---------|
| `presence` | HARD_FAIL | invoice_number must exist |
| `format` | HARD_FAIL | issue_date must be ISO 8601 |
| `range` | HARD_FAIL | total_amount > 0 and <= 10M |
| `cross_field` | WARNING | line_item_total == total_amount |
| `referential` | SOFT_FAIL | po_number checked via external hook |
| `confidence_floor` | SOFT_FAIL | field confidence >= schema threshold |
| `business` | HARD_FAIL | currency in [USD, GBP, EUR] |

## Auto-generated rules

`generate_rules_for_schema(schema)` creates rules automatically from each field's `type` and `validation_rules` list — no hardcoding needed. Currency fields get numeric format checks, date fields get date format checks, etc.

## Profile validation rules

`LayoutProfile.validation_rules` stores per-field custom rules (e.g. `{"total": ["range_positive"]}`). Editable in Screen 3.
