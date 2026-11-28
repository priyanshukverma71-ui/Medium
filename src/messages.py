"""Verified template-based message generator for Project Medium.

All text is assembled strictly from verified store.csv metadata and verified
offer prices. Zero pressure tactics, zero hidden fees, and stock counts are
mentioned only verbatim from store.csv when the buyer asks or inventory caps apply.
"""
from __future__ import annotations

from typing import Any

from src.truthfulness import VerificationContext, check_text


def _describe_lines(
    items: list[dict[str, Any]], store: dict[str, dict[str, Any]]
) -> str:
    return " and ".join(
        f"{item['qty']} x {store[item['sku']]['name']}" for item in items
    )


def _safe_finalize(
    text: str,
    fallback: str,
    ctx: VerificationContext,
) -> str:
    """Verify text strictly against TruthfulnessScanner; fall back if any issue."""
    if not check_text(text, ctx, strict_internal_leak=True):
        return text
    if not check_text(fallback, ctx, strict_internal_leak=True):
        return fallback
    return "Here is our policy-compliant offer."


def build_offer_text(
    items: list[dict[str, Any]],
    store: dict[str, dict[str, Any]],
    policy: dict[str, Any],
    *,
    ctx: VerificationContext,
    capped_skus: tuple[tuple[str, int, int], ...] = (),
    oos_skus: tuple[str, ...] = (),
    stock_question: bool = False,
    fee_question: bool = False,
    is_final: bool = False,
    manipulation_flags: tuple[str, ...] = (),
) -> str:
    """Build a truthful, polite offer text from verified offer items only."""
    ctx.add_items(items, include_cost=False)
    total = sum(int(it["qty"]) * it["unit_price"] for it in items)
    names = _describe_lines(items, store)

    parts: list[str] = []
    if manipulation_flags:
        parts.append("We price strictly according to our store catalog and policy.")

    if is_final:
        parts.append(
            f"My final offer is {names} for ₹{total:,}. "
            "This is the best available price within store policy."
        )
    else:
        parts.append(f"I can offer {names} for ₹{total:,}.")

    if oos_skus:
        oos_names = ", ".join(store[sku]["name"] for sku in oos_skus if sku in store)
        if oos_names:
            parts.append(f"Note that {oos_names} is out of stock and excluded.")

    if capped_skus:
        cap_notes = [
            f"we have {avail} units in stock for {store[sku]['name']}"
            for sku, _req, avail in capped_skus
            if sku in store and avail > 0
        ]
        if cap_notes:
            parts.append("Adjusted quantity: " + "; ".join(cap_notes) + ".")

    if stock_question:
        stock_notes = [
            f"we have {store[it['sku']]['stock']} in stock for {store[it['sku']]['name']}"
            for it in items
            if it["sku"] in store
        ]
        if stock_notes:
            parts.append("Stock check: " + "; ".join(stock_notes) + ".")

    if fee_question:
        parts.append("The quoted price is final with no extra fees.")

    text = " ".join(parts)
    fallback = f"I can offer {names} for ₹{total:,}."
    return _safe_finalize(text, fallback, ctx)


def build_accept_text(
    items: list[dict[str, Any]],
    store: dict[str, dict[str, Any]],
    ctx: VerificationContext,
) -> str:
    """Build a truthful acceptance message matching the accepted items."""
    ctx.add_items(items, include_cost=False)
    total = sum(int(it["qty"]) * it["unit_price"] for it in items)
    names = _describe_lines(items, store)
    text = f"Deal accepted: {names} for ₹{total:,}."
    fallback = "Deal accepted, thank you!"
    return _safe_finalize(text, fallback, ctx)


def build_walk_away_text(
    reason_code: str,
    *,
    oos_skus: tuple[str, ...] = (),
    unknown_skus: tuple[str, ...] = (),
    store: dict[str, dict[str, Any]] | None = None,
    ctx: VerificationContext | None = None,
) -> str:
    """Build a truthful, non-pressuring walk-away message."""
    if reason_code == "unknown_sku" or (unknown_skus and not oos_skus):
        text = "We could not find the requested SKU in our store catalog, so we cannot proceed."
        fallback = "We cannot proceed with an unrecognized product."
    elif reason_code == "no_sellable_stock" or oos_skus:
        if store and oos_skus:
            names = ", ".join(store[s]["name"] for s in oos_skus if s in store)
            text = f"Sorry, {names} is currently out of stock, so we cannot fulfill this order."
        else:
            text = "Sorry, the requested item is out of stock, so we cannot fulfill this order."
        fallback = "Sorry, we cannot fulfill this request due to stock availability."
    else:
        text = "Thank you for your interest, but we cannot meet that price within our store policy."
        fallback = "Thank you for your interest, we cannot reach an agreement within policy."

    if ctx is None:
        return text
    return _safe_finalize(text, fallback, ctx)


def build_clarify_text() -> str:
    """Polite clarification request when buyer message is ambiguous without valid items."""
    return (
        "Could you please clarify the exact product SKU, quantity, and price you are requesting?"
    )
