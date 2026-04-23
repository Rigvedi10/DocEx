"""
event_bus.py — Simple in-process publish/subscribe event bus.

Provides a singleton EventBus with topic-based subscription.
Used by the validation subsystem to decouple pipeline stages
from side-effects (e.g. logging failed records, triggering delivery).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Callable
from ..logger.trace import trace

logger = logging.getLogger(__name__)


class EventBus:
    """In-process pub/sub event bus.

    Topics are arbitrary strings (e.g. "validation.failed").
    Subscribers are callables that receive **kwargs from the publisher.
    """

    @trace
    def __init__(self) -> None:
        self._subscribers: dict[str, list[Callable[..., Any]]] = defaultdict(list)

    @trace
    def subscribe(self, topic: str, fn: Callable[..., Any]) -> None:
        """Register *fn* to be called whenever *topic* is published."""
        if fn not in self._subscribers[topic]:
            self._subscribers[topic].append(fn)

    @trace
    def publish(self, topic: str, **kwargs: Any) -> None:
        """Invoke every subscriber registered for *topic*.

        Each subscriber receives the same **kwargs.  Exceptions in one
        subscriber are logged but do **not** prevent the remaining
        subscribers from running.
        """
        for fn in self._subscribers.get(topic, []):
            try:
                fn(**kwargs)
            except Exception:
                logger.exception(
                    "EventBus: subscriber %r failed for topic %r", fn, topic
                )

    @trace
    def clear(self) -> None:
        """Remove all subscriptions (useful in tests)."""
        self._subscribers.clear()


# Singleton instance used throughout the application.
event_bus = EventBus()
