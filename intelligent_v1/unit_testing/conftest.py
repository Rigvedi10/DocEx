"""Shared pytest fixtures and sys.path setup for unit_testing/."""
from __future__ import annotations

import sys
from pathlib import Path

# Put backend/Final_pdf_planer on sys.path so `import intelligent_v1.*` works
# when pytest is invoked from the repo root or from tests/.
_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
