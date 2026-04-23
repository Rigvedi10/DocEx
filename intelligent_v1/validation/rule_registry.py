"""
rule_registry.py — Registries for validation rules and integration hooks.

RuleRegistry holds all active ValidationRule instances and supports
scope-based filtering (document type, party, customer).

IntegrationHookRegistry holds named callables used by ReferentialRule
validators to perform external lookups (e.g. PO existence checks).

Both expose singleton instances for use across the application.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from .validation_models import ValidationRule
from ..logger.trace import trace

logger = logging.getLogger(__name__)


class RuleRegistry:
    """In-memory store of ValidationRule objects, keyed by rule_id."""

    @trace
    def __init__(self) -> None:
        self._rules: dict[str, ValidationRule] = {}

    @trace
    def register(self, rule: ValidationRule) -> None:
        """Add or replace a rule."""
        self._rules[rule.rule_id] = rule

    @trace
    def remove(self, rule_id: str) -> bool:
        """Remove a rule by id. Returns True if it existed."""
        return self._rules.pop(rule_id, None) is not None

    @trace
    def get_applicable_rules(
        self,
        document_type: Optional[str] = None,
        party_id: Optional[str] = None,
        customer_id: Optional[str] = None,
    ) -> list[ValidationRule]:
        """Return rules whose scope matches the given context.

        An empty scope list for a dimension means "matches everything".
        """
        result: list[ValidationRule] = []
        for rule in self._rules.values():
            scope = rule.scope
            if (
                scope.document_types
                and document_type
                and document_type not in scope.document_types
            ):
                continue
            if scope.party_ids and party_id and party_id not in scope.party_ids:
                continue
            if (
                scope.customer_ids
                and customer_id
                and customer_id not in scope.customer_ids
            ):
                continue
            result.append(rule)
        return result

    @trace
    def list_all(self) -> list[ValidationRule]:
        """Return every registered rule."""
        return list(self._rules.values())

    @trace
    def clear(self) -> None:
        """Remove all rules."""
        self._rules.clear()


class IntegrationHookRegistry:
    """Named callables for referential validation (e.g. PO lookups)."""

    @trace
    def __init__(self) -> None:
        self._hooks: dict[str, Callable[..., bool]] = {}

    @trace
    def register_hook(self, name: str, fn: Callable[..., bool]) -> None:
        """Register a hook function under *name*."""
        self._hooks[name] = fn

    @trace
    def call_hook(self, name: str, value: Any) -> bool:
        """Invoke the named hook.  Returns True if the hook is missing."""
        fn = self._hooks.get(name)
        if fn is None:
            return True  # unknown hook = pass
        try:
            return fn(value)
        except Exception:
            logger.exception("IntegrationHook %r raised for value %r", name, value)
            return False


# Singleton instances
rule_registry = RuleRegistry()
hook_registry = IntegrationHookRegistry()
