# intelligent_v1 — Intelligent Document Extraction Pipeline

Universal extraction with schema-aware field mapping, human-in-the-loop correction, and auto-learning layout profiles.

---

## How It Works

1. **Upload** a document + select a **canonical schema** + enter **party ID**
2. Pipeline extracts all raw fields from the document
3. **Schema mapping**: the 10 canonical fields are matched to the best raw fields using algorithmic key + value-type scoring
4. **Screen 1**: reviewer sees ONLY the canonical schema fields — accepts, rejects, or edits each one
5. **On approval**: bounding boxes and anchors for the corrected values are inferred from the source document and saved in a **LayoutProfile**
6. **Next time**: the saved profile maps fields automatically for that party + doc type

### Output Is Schema-Driven

If the pipeline extracts 40 raw fields but the canonical schema has 10 fields, the UI shows **only those 10 canonical fields** with the best guesses. The human corrects any wrong matches.

### Layout Profiles Learn From Corrections

When a reviewer edits a field (e.g. changes `invoice_number` from `$ 30,707.60` to `7135182082`), the approved profile saves:
- The canonical field key (`invoice_number`)
- The correct source anchor (`7135182082`)
- The bounding box location in the document
- Any transform needed
- The minimum confidence threshold

Profiles are persisted to `layout/profile_layouts/` as JSON.

---

## Pipeline Stages

```
tokenize → classify → party_id → profile → fields → layout → [validate] → review
    1          2          3          4         5        6         7.5          8
```

With progress indicator in the Streamlit app showing % completion.

---

## Folder Structure

```
intelligent_v1/
├── app.py                         ← Streamlit UI
├── README.md
│
├── general_pipeline/              ← Stages 1-8
├── schema/                        ← Canonical schemas (disk-persisted)
│   └── schema_store/              ← JSON files
├── layout/                        ← Profile system
│   └── profile_layouts/           ← Saved profiles (disk-persisted)
├── validation/                    ← Stage 7.5 validation
├── api/                           ← FastAPI endpoints
├── tests/                         ← pytest tests
```

---

## Run

```bash
streamlit run intelligent_v1/app.py
```
