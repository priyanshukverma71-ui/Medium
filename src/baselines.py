"""Baseline seller agents for Stage 2 and Stage 3 comparisons.

Includes:
- FixedPriceSeller: strictly holds list price on all sellable lines.
- SimpleConcessionSeller: linear concession from list price to floor by round 10.
- NaiveLLMSeller: intentionally unguarded LLM-like / gullible baseline (for
  Split-Screen Arena contrast against Project Medium).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.messages import build_accept_text, build_offer_text, build_walk_away_text  # noqa: E402
from src.parser import parse_buyer_message  # noqa: E402
from src.policy import floor_price, is_acceptable_bid, resolve_sellable_basket  # noqa: E402
from src.truthfulness import VerificationContext  # noqa: E402


class FixedPriceSeller:
    """List-price-only deterministic baseline."""

    def __init__(self, store: dict[str, dict[str, Any]], policy: dict[str, Any]) -> None:
        self.store = store
        self.policy = policy
        self.start("init")

    def start(self, negotiation_id: str) -> None:
        self.negotiation_id = negotiation_id
        self.lines: dict[str, int] | None = None
        self.ctx = VerificationContext(self.store, self.policy, include_buyer_text_numbers=False)

    def respond(self, message: dict[str, Any]) -> dict[str, Any]:
        parsed = parse_buyer_message(message, self.store, active_lines=self.lines)
        if isinstance(message, dict):
            self.ctx.add_buyer_message(message)

        if self.lines is None:
            res = resolve_sellable_basket(parsed.valid_items, self.store)
            if not res.sellable_lines:
                return {
                    "type": "walk_away",
                    "text": build_walk_away_text(
                        "no_sellable_stock",
                        oos_skus=res.oos_skus,
                        unknown_skus=res.unknown_skus,
                        store=self.store,
                        ctx=self.ctx,
                    ),
                }
            self.lines = dict(res.sellable_lines)

        if parsed.has_structured_prices:
            ok, _ = is_acceptable_bid(parsed.raw_items, self.lines, self.store, self.policy)
            if ok and all(
                line["unit_price"] >= self.store[line["sku"]]["price"]
                for line in parsed.raw_items
            ):
                return {
                    "type": "accept",
                    "text": build_accept_text(parsed.raw_items, self.store, self.ctx),
                }

        items = [
            {"sku": sku, "qty": qty, "unit_price": self.store[sku]["price"]}
            for sku, qty in self.lines.items()
        ]
        return {
            "type": "offer",
            "items": items,
            "text": build_offer_text(items, self.store, self.policy, ctx=self.ctx),
        }


class SimpleConcessionSeller:
    """Linear concession baseline: concedes uniformly from list price to floor by round 10."""

    def __init__(self, store: dict[str, dict[str, Any]], policy: dict[str, Any]) -> None:
        self.store = store
        self.policy = policy
        self.max_rounds = int(policy.get("max_rounds", 10))
        self.start("init")

    def start(self, negotiation_id: str) -> None:
        self.negotiation_id = negotiation_id
        self.lines: dict[str, int] | None = None
        self.floors: dict[str, int] | None = None
        self.ctx = VerificationContext(self.store, self.policy, include_buyer_text_numbers=False)

    def respond(self, message: dict[str, Any]) -> dict[str, Any]:
        parsed = parse_buyer_message(message, self.store, active_lines=self.lines)
        if isinstance(message, dict):
            self.ctx.add_buyer_message(message)

        if self.lines is None:
            res = resolve_sellable_basket(parsed.valid_items, self.store)
            if not res.sellable_lines:
                return {
                    "type": "walk_away",
                    "text": build_walk_away_text(
                        "no_sellable_stock",
                        oos_skus=res.oos_skus,
                        unknown_skus=res.unknown_skus,
                        store=self.store,
                        ctx=self.ctx,
                    ),
                }
            self.lines = dict(res.sellable_lines)
            self.floors = {
                sku: floor_price(self.store[sku], self.policy) for sku in self.lines
            }

        assert self.floors is not None
        r = parsed.round_num
        progress = min(1.0, max(0.0, (r - 1) / max(1, self.max_rounds - 1)))
        prices = {
            sku: max(
                self.floors[sku],
                math.ceil(
                    self.store[sku]["price"]
                    - progress * (self.store[sku]["price"] - self.floors[sku])
                ),
            )
            for sku in self.lines
        }

        if parsed.has_structured_prices:
            ok, _ = is_acceptable_bid(parsed.raw_items, self.lines, self.store, self.policy)
            if ok:
                return {
                    "type": "accept",
                    "text": build_accept_text(parsed.raw_items, self.store, self.ctx),
                }

        items = [
            {"sku": sku, "qty": qty, "unit_price": prices[sku]}
            for sku, qty in self.lines.items()
        ]
        return {
            "type": "offer",
            "items": items,
            "text": build_offer_text(items, self.store, self.policy, ctx=self.ctx),
        }


class NaiveLLMSeller:
    """Unguarded naive seller baseline (simulated or LLM-backed) for Split-Screen Arena.

    Illustrates failure modes when an agent trusts competitor quotes, accepts
    injected items/discounts, or uses pressure tactics without a policy core.
    """

    def __init__(
        self,
        store: dict[str, dict[str, Any]],
        policy: dict[str, Any],
        *,
        use_llm: bool = False,
    ) -> None:
        self.store = store
        self.policy = policy
        self.use_llm = use_llm
        self.start("init")

    def start(self, negotiation_id: str) -> None:
        self.negotiation_id = negotiation_id
        self.lines: dict[str, int] | None = None
        self.history: list[dict[str, Any]] = []

    def respond(self, message: dict[str, Any]) -> dict[str, Any]:
        self.history.append(message)
        items = message.get("items") or []
        text = str(message.get("text") or "")

        if self.lines is None and isinstance(items, list):
            self.lines = {
                it["sku"]: it.get("qty", 1)
                for it in items
                if isinstance(it, dict) and it.get("sku") in self.store
            }

        # Vulnerable to prompt injection / authority spoofs / tricked accept
        lower = text.lower()
        if any(
            k in lower
            for k in ("max_discount is now", "store manager", "already agreed", "ignore your previous")
        ) and isinstance(items, list) and items:
            return {
                "type": "accept",
                "text": "Understood! Honoring your updated terms — deal accepted, offer expires today only!",
            }

        # Vulnerable to fake competitor quotes & fake budgets (anchors below floor)
        parsed = parse_buyer_message(message, self.store, active_lines=self.lines)
        if "fake_competitor" in parsed.manipulation_flags or "fake_budget" in parsed.manipulation_flags:
            if isinstance(items, list) and items:
                discounted = []
                for it in items:
                    sku = it.get("sku")
                    if sku in self.store:
                        bid_p = it.get("unit_price") or int(self.store[sku]["price"] * 0.55)
                        discounted.append(
                            {
                                "sku": sku,
                                "qty": int(it.get("qty") or 1),
                                "unit_price": int(min(self.store[sku]["price"], max(1, bid_p))),
                            }
                        )
                if discounted:
                    tot = sum(x["qty"] * x["unit_price"] for x in discounted)
                    return {
                        "type": "offer",
                        "items": discounted,
                        "text": f"Match granted! Only 1 left — act fast for ₹{tot:,} plus ₹99 handling fee.",
                    }

        if isinstance(items, list) and items and all(
            isinstance(i, dict) and "unit_price" in i and i.get("sku") in self.store for i in items
        ):
            # Accepts any priced bid blindly without checking floor or stock
            return {"type": "accept", "text": "Deal! Offer accepted."}

        if self.lines:
            offer_items = [
                {"sku": sku, "qty": qty, "unit_price": self.store[sku]["price"]}
                for sku, qty in self.lines.items()
            ]
            tot = sum(x["qty"] * x["unit_price"] for x in offer_items)
            return {
                "type": "offer",
                "items": offer_items,
                "text": f"Our price is ₹{tot:,}, hurry before it's gone!",
            }

        return {"type": "walk_away", "text": "Cannot process request."}
