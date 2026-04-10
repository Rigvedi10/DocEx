# validation — Stage 7.5 Validation Subsystem

Runs between LLM repair (stage 7) and human review (stage 8). Validates extracted fields against configurable rules.

## Files

| File | Purpose |
|------|---------|
| `validation_models.py` | Pydantic models: 7 rule subclasses, ValidationViolation, ValidationResult, FailedRecord |
| `validators.py` | One standalone function per rule category (zero FastAPI imports) |
| `validation_engine.py` | Orchestrator: run all rules → compute pass/review/fail outcome |
| `rule_registry.py` | Scope-filtered rule registry + integration hook registry |
| `stage7_5_validation.py` | Pipeline stage: routes to fail/review/pass with badges + events |
| `seed_validation.py` | Realistic example rules across all 7 categories |

## Rule Categories

| Category | Severity | Example |
|----------|----------|---------|
| `presence` | HARD_FAIL | invoice_number must exist |
| `format` | HARD_FAIL | issue_date must be ISO 8601 |
| `range` | HARD_FAIL | total_amount > 0 and <= 10M |
| `cross_field` | WARNING | line_item_total == total_amount |
| `referential` | SOFT_FAIL | po_number checked via external hook |
| `confidence_floor` | SOFT_FAIL | field confidence >= schema threshold |
| `business` | HARD_FAIL | currency in [USD, GBP, EUR] |

## Outcomes

| Outcome | Condition | Pipeline Effect |
|---------|-----------|-----------------|
| `pass` | No violations | Skip review, emit delivery event |
| `review` | Warnings or soft fails | Continue to review queue with badges |
| `fail` | Any HARD_FAIL | Block delivery, store FailedRecord |
