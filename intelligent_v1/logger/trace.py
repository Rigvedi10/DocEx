"""trace.py — function-entry / function-exit print decorator.

Pipeline files are instrumented by placing `@trace` on every function
definition. The decorator prints two lines per call — one at entry,
one at exit (via ``finally`` so early returns AND exceptions still
print). Output format is intentionally short and greppable::

    [<module>] <qualname> called
    [<module>] <qualname> completed

Set the environment variable ``PIPELINE_TRACE=0`` to silence the prints
without removing the decorators — useful in production where per-call
stdout noise is undesirable.
"""
from __future__ import annotations

import asyncio
import os
from functools import wraps
from typing import Any, Callable


_ENABLED = os.environ.get("PIPELINE_TRACE", "1") != "0"


def trace(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap `fn` so each call prints an entry + exit line.

    Async functions are detected via ``asyncio.iscoroutinefunction`` and
    wrapped with an async wrapper — otherwise a sync wrapper would
    return the coroutine object immediately and print "completed"
    before the body runs.
    """
    mod = (fn.__module__ or "?").split(".")[-1]
    name = fn.__qualname__

    if asyncio.iscoroutinefunction(fn):
        @wraps(fn)
        async def async_wrapper(*args, **kwargs):
            if _ENABLED:
                print(f"[{mod}] {name} called")
            try:
                return await fn(*args, **kwargs)
            finally:
                if _ENABLED:
                    print(f"[{mod}] {name} completed")

        return async_wrapper

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if _ENABLED:
            print(f"[{mod}] {name} called")
        try:
            return fn(*args, **kwargs)
        finally:
            if _ENABLED:
                print(f"[{mod}] {name} completed")

    return wrapper
