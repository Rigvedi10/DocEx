"""
seed_validation.py — Populate the rule registry with realistic default rules.

Covers all seven rule categories with rules typical for invoice processing.
Also registers a stub PO-lookup integration hook.

Call ``seed()`` at application startup (e.g. from __init__.py or main.py).
"""

from __future__ import annotations

from .rule_registry import hook_registry, rule_registry
from .validation_models import (
    BusinessRule,
    ConfidenceFloorRule,
    CrossFieldRule,
    FormatRule,
    PresenceRule,
    RangeRule,
    ReferentialRule,
    RuleScope,
    RuleSeverity,
)
from ..logger.trace import trace


@trace
def _stub_po_lookup(value: str) -> bool:
    """Stub integration hook: accepts any PO that starts with 'PO-'."""
    if not value or not isinstance(value, str):
        return False
    return value.strip().upper().startswith("PO-")


@trace
def seed() -> None:
    """Register default validation rules and integration hooks."""

    # ── 1. Presence rules ────────────────────────────────────────────────
    rule_registry.register(
        PresenceRule(
            rule_id="pres-invoice-number",
            field_key="invoice_number",
            message_template="Required field '{field_key}' is missing or empty.",
        )
    )
    rule_registry.register(
        PresenceRule(
            rule_id="pres-issue-date",
            field_key="issue_date",
            message_template="Required field '{field_key}' is missing or empty.",
        )
    )
    rule_registry.register(
        PresenceRule(
            rule_id="pres-total-amount",
            field_key="total_amount",
            message_template="Required field '{field_key}' is missing or empty.",
        )
    )

    # ── 2. Format rules ─────────────────────────────────────────────────
    rule_registry.register(
        FormatRule(
            rule_id="fmt-issue-date-iso",
            field_key="issue_date",
            format_type="iso8601",
            message_template="Field '{field_key}' value '{value}' is not a valid ISO-8601 date.",
        )
    )
    rule_registry.register(
        FormatRule(
            rule_id="fmt-total-numeric",
            field_key="total_amount",
            format_type="numeric",
            message_template="Field '{field_key}' value '{value}' must be numeric.",
        )
    )
    rule_registry.register(
        FormatRule(
            rule_id="fmt-invoice-number-pattern",
            field_key="invoice_number",
            format_type="regex",
            regex_pattern=r"^[A-Za-z0-9\-\/]+$",
            severity=RuleSeverity.WARNING,
            message_template="Field '{field_key}' value '{value}' does not match expected pattern.",
        )
    )

    # ── 3. Range rules ──────────────────────────────────────────────────
    rule_registry.register(
        RangeRule(
            rule_id="range-total-positive",
            field_key="total_amount",
            min_value=0.0,
            max_value=10_000_000.0,
            message_template="Field '{field_key}' value '{value}' is out of acceptable range (0 - 10M).",
        )
    )
    rule_registry.register(
        RangeRule(
            rule_id="range-issue-date-no-future",
            field_key="issue_date",
            allow_future_dates=False,
            severity=RuleSeverity.WARNING,
            message_template="Field '{field_key}' value '{value}' appears to be a future date.",
        )
    )

    # ── 4. Cross-field rules ─────────────────────────────────────────────
    rule_registry.register(
        CrossFieldRule(
            rule_id="xfield-total-eq-linesum",
            expression="abs(total_amount - line_item_total) <= 0.01",
            tolerance=0.0,
            message_template="Total amount does not match sum of line items (diff: {value}).",
        )
    )

    # ── 5. Referential rules ─────────────────────────────────────────────
    rule_registry.register(
        ReferentialRule(
            rule_id="ref-po-lookup",
            field_key="po_number",
            integration_hook="po_lookup",
            message_template="PO number '{value}' not found in external system.",
        )
    )

    # ── 6. Confidence floor rules ────────────────────────────────────────
    rule_registry.register(
        ConfidenceFloorRule(
            rule_id="conf-invoice-number",
            field_key="invoice_number",
            message_template=(
                "Field '{field_key}' confidence {value} is below threshold {threshold}."
            ),
        )
    )
    rule_registry.register(
        ConfidenceFloorRule(
            rule_id="conf-total-amount",
            field_key="total_amount",
            message_template=(
                "Field '{field_key}' confidence {value} is below threshold {threshold}."
            ),
        )
    )

    # ── 7. Business rules ────────────────────────────────────────────────
    rule_registry.register(
        BusinessRule(
            rule_id="biz-currency-allowed",
            field_key="currency",
            allowed_values=["USD", "EUR", "GBP", "CAD", "JPY", "AUD", "CHF"],
            message_template="Currency '{value}' is not in the allowed list.",
        )
    )
    rule_registry.register(
        BusinessRule(
            rule_id="biz-positive-line-total",
            field_key="line_item_total",
            custom_expression="line_item_total >= 0",
            allowed_values=[],
            severity=RuleSeverity.WARNING,
            message_template="Line item total for '{field_key}' must be non-negative.",
        )
    )

    # ── Integration hooks ────────────────────────────────────────────────
    hook_registry.register_hook("po_lookup", _stub_po_lookup)
