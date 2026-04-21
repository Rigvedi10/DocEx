"""
schema.py — Canonical schema definitions with disk persistence.

Schemas are stored as JSON files in intelligent_v1/schema_store/.
The SchemaStore loads from disk on init and writes to disk on save.
"""

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

SCHEMA_DIR = Path(__file__).parent / "schema_store"


class CanonicalField(BaseModel):
    """One field in a canonical schema."""
    field_key: str
    type: str                          # "string" | "date" | "currency" | "integer" | "float"
    required_for_delivery: bool = False
    confidence_threshold: float = 0.75
    normalize: Optional[str] = None    # "uppercase" | "strip_currency" | "iso_date"
    validation_rules: list[str] = Field(default_factory=list)


class CanonicalSchema(BaseModel):
    """A versioned set of expected output fields for a document information type."""
    schema_id: str             # e.g. "standard_invoice"
    doc_info_type: str = ""    # "INVOICE" | "PO" | "PACKING_LIST" | etc.
    version: int = 1
    fields: list[CanonicalField] = Field(default_factory=list)

    def field_map(self) -> dict[str, CanonicalField]:
        return {f.field_key: f for f in self.fields}


class SchemaStore:
    """Schema store backed by JSON files in schema_store/.

    Each schema is saved as {schema_id}_v{version}.json.
    On init, loads all existing JSON files from disk."""

    def __init__(self):
        self._schemas: dict[tuple[str, int], CanonicalSchema] = {}
        self._load_from_disk()

    def _load_from_disk(self):
        """Load all .json files from the schema_store/ directory."""
        SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
        for f in SCHEMA_DIR.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                schema = CanonicalSchema(**data)
                self._schemas[(schema.schema_id, schema.version)] = schema
            except Exception:
                continue

    def save(self, schema: CanonicalSchema):
        """Save to memory and persist to disk.

        Cleans up any other .json files in schema_store/ that contain the
        same schema_id — this prevents stale duplicates when the original
        file was named differently (e.g. `standard_grainger.json` vs the
        canonical `grainger_invoice_v1.json` we write here). Without this,
        _load_from_disk would load both on restart and the glob order
        would decide which one wins — making schema edits appear to vanish.
        """
        self._schemas[(schema.schema_id, schema.version)] = schema
        SCHEMA_DIR.mkdir(parents=True, exist_ok=True)

        canonical_name = f"{schema.schema_id}_v{schema.version}.json"
        # Remove any OTHER file that carries the same schema_id
        for f in SCHEMA_DIR.glob("*.json"):
            if f.name == canonical_name:
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if data.get("schema_id") == schema.schema_id:
                    f.unlink()
            except Exception:
                continue

        path = SCHEMA_DIR / canonical_name
        path.write_text(schema.model_dump_json(indent=2), encoding="utf-8")

    def get(self, schema_id: str, version: int | None = None) -> CanonicalSchema | None:
        if version is not None:
            return self._schemas.get((schema_id, version))
        matches = [(k, s) for k, s in self._schemas.items() if k[0] == schema_id]
        if not matches:
            return None
        return max(matches, key=lambda x: x[0][1])[1]

    def list_all(self) -> list[CanonicalSchema]:
        return list(self._schemas.values())

    def clear(self):
        self._schemas.clear()


# Singleton — loads from disk on import
schema_store = SchemaStore()
