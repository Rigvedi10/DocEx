# Unit-testing grid

Measures pipeline accuracy against ground truth across **5 document types** ×
**6 difficulty buckets**. Each cell has at least one test case with a hand-
curated ground-truth JSON so regressions are visible immediately.

## Grid

|              | simple-header | difficult-header | mix-header | simple-body | difficult-body | mix-body |
|--------------|---------------|------------------|------------|-------------|----------------|----------|
| **csv**          | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| **excel**        | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| **native_pdf**   | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| **image**        | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| **scanned_pdf**  | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |

## Difficulty definitions

- **simple-header** — clear, single-token labels (`Invoice #`, `Date`, `Total`).
- **difficult-header** — merged cells, multi-line labels, labels in unusual
  positions (rotated, in footer, reversed-order).
- **mix-header** — combination: some clean, some difficult.
- **simple-body** — clean tabular rows with one value per cell.
- **difficult-body** — merged cells, multi-row line items, line items
  interleaved with subtotal rows, or rotated text in body.
- **mix-body** — combination.

Each test picks one *primary* difficulty to focus its assertion on but scores
all canonical fields, so the output is always (matched / total) per test.

## Running

```bash
# from backend/Final_pdf_planer
python -m intelligent_v1.unit_testing.runner              # whole grid
python -m intelligent_v1.unit_testing.runner csv          # one doc type
python -m intelligent_v1.unit_testing.runner native_pdf:difficult_body  # one cell

# Or via pytest
pytest intelligent_v1/unit_testing/ -v                    # fail fast, verbose
```

The runner writes `_last_results.json` next to itself with per-test breakdowns,
and prints a summary matrix showing per-(type, difficulty) accuracy.
