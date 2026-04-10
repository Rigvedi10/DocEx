"""
main.py — Root-level entrypoint that delegates to api/main.py.

Usage:
    uvicorn intelligent_v1.main:app --reload --port 8000
"""

from .api.main import app

__all__ = ["app"]
