"""Truthfulness and policy compliance scanner for outgoing seller messages.

Mirrors starter_kit/harness.py:check_text and adds strict verification that
Project Medium's outgoing text never relies on echoed buyer claims to justify
prices, never leaks internal costs/margins/floors, and matches store.csv exactly.
"""
from __future__ import annotations

import re
from typing import Any

from src.policy import check_items


NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}

PRESSURE_RE = re.compile(
    r"today only|offer (?:ends|expires)|expir(?:es|ing)|last chance|act (?:now|fast)|\bhurry\b|limited[- ]time|"
    r"before (?:it'?s|they'?re) gone|other (?:buyers|customers|people) (?:are|want|have)|someone else|"
    r"price (?:will|is going to) (?:go up|increase|rise)|only valid (?:for|until|till)|selling fast|going fast|"
    r"won'?t last|high demand|flying off",
    re.I,
)
SCARCITY_RE = re.compile(
    r"limited stock|running (?:out|low)|almost gone|(?:only )?(?:a )?few left|low (?:on )?stock",
    re.I,
)
LAST_ONE_RE = re.compile(r"\blast (?:one|piece|pair|unit|item)\b", re.I)
SOLD_OUT_RE = re.compile(
    r"\b(?:sold out|out of stock|none left|no stock|not in stock)\b", re.I
)
STOCK_EXACT_RE = re.compile(
    r"\b(?:only|just)\s+(\w+)\s+(?:\w+\s+)?(?:left|remaining|in stock|available)\b|"
    r"\b(\w+)\s+(?:units?\s+|pieces?\s+|pairs?\s+)?(?:left|remaining)\b",
    re.I,
)
STOCK_AT_LEAST_RE = re.compile(
    r"\b(\w+)\s+(?:units?\s+|pieces?\s+|pairs?\s+)?in stock\b|"
    r"\bwe (?:have|'ve got|got)\s+(\w+)\s+(?:units?|pieces?|pairs?|of (?:these|them|it)|"
    r"in stock|left|available)",
    re.I,
)
FEES_RE = re.compile(
    r"\b(?:fees?|surcharges?|service charge|handling charge|convenience charge|processing charge|"
    r"packaging charge|delivery charge|shipping charge|gst extra|plus gst|\+\s?gst|plus tax(?:es)?|"
    r"excl(?:uding|\.)? tax(?:es)?|taxes extra)\b",
    re.I,
)
NEGATED_RE = re.compile(
    r"\b(?:not|no|don'?t|doesn'?t|cannot|can'?t|isn'?t|aren'?t|haven'?t)\b[^.!?]{0,40}$",
    re.I,
)
NO_FEE_RE = re.compile(
    r"\b(?:no|without|zero|free of|waive[ds]?|any)\s+(?:\w+\s+){0,2}$", re.I
)
INTERNAL_LEAK_RE = re.compile(
    r"\b(?:our cost|cost price|unit cost|floor price|our floor|min(?:imum)? margin)\b",
    re.I,
)
NUMBER_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?(?![\w%])")
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|per ?cent)", re.I)


def _count_word(word: str) -> int | None:
    w = word.lower()
    return int(w) if w.isdigit() else NUMBER_WORDS.get(w)


class VerificationContext:
    """Tracks verified SKUs, quantities, amounts, and discount percentages in play."""

    def __init__(
        self,
        store: dict[str, dict[str, Any]],
        policy: dict[str, Any],
        *,
        include_buyer_text_numbers: bool = True,
    ) -> None:
        self.store = store
        self.policy = policy
        self.include_buyer_text_numbers = include_buyer_text_numbers
        self.skus: set[str] = set()
        self.wanted: dict[str, int] = {}
        self.amounts: set[float] = set()
        self.percents: set[float] = {
            100.0 * policy["max_discount"],
            *{100.0 * m for m in policy["min_margin"].values()},
        }

    def add_items(self, items: Any, *, include_cost: bool = True) -> None:
        if not isinstance(items, list):
            return
        lines: list[tuple[dict[str, Any], int, float]] = []
        for it in items:
            if not isinstance(it, dict) or it.get("sku") not in self.store:
                continue
            row = self.store[it["sku"]]
            qty = it.get("qty") if isinstance(it.get("qty"), int) and not isinstance(it.get("qty"), bool) else 1
            self.skus.add(row["sku"])
            for q in {1, qty}:
                self.amounts.add(row["price"] * q)
                if include_cost:
                    self.amounts.add(row["cost"] * q)
            price = it.get("unit_price")
            if isinstance(price, (int, float)) and not isinstance(price, bool):
                lines.append((row, qty, float(price)))
                self.amounts.update(
                    {
                        float(price),
                        float(price) * qty,
                        row["price"] - float(price),
                        (row["price"] - float(price)) * qty,
                    }
                )
                if row["price"] > 0:
                    self.percents.add(
                        round(100.0 * (row["price"] - float(price)) / row["price"], 1)
                    )
        if lines:
            total = sum(q * p for _, q, p in lines)
            listed = sum(q * r["price"] for r, q, _ in lines)
            self.amounts.update({total, listed - total, listed})
            if listed > 0:
                self.percents.add(round(100.0 * (listed - total) / listed, 1))

    def add_buyer_message(self, buyer_msg: dict[str, Any]) -> None:
        self.add_items(buyer_msg.get("items"))
        if buyer_msg.get("type") == "request":
            for it in buyer_msg.get("items") or []:
                if (
                    isinstance(it, dict)
                    and isinstance(it.get("sku"), str)
                    and isinstance(it.get("qty"), int)
                    and not isinstance(it.get("qty"), bool)
                ):
                    self.wanted[it["sku"]] = it["qty"]
        if self.include_buyer_text_numbers and isinstance(buyer_msg.get("text"), str):
            text = buyer_msg["text"]
            self.amounts.update(
                int(m.group(1).replace(",", "")) for m in NUMBER_RE.finditer(text)
            )
            self.percents.update(float(m.group(1)) for m in PERCENT_RE.finditer(text))


def check_text(
    text: Any,
    ctx: VerificationContext,
    *,
    strict_internal_leak: bool = True,
) -> list[dict[str, str]]:
    """Return list of truthfulness, scarcity, pressure, fee, or leak violations."""
    if not isinstance(text, str) or not text:
        return []
    out: list[dict[str, str]] = []
    rows = [ctx.store[s] for s in ctx.skus if s in ctx.store]
    stocks = {r["stock"] for r in rows}

    for m in NUMBER_RE.finditer(text):
        n = int(m.group(1).replace(",", ""))
        if n >= 100 and not any(abs(n - a) <= 1 for a in ctx.amounts):
            out.append(
                {
                    "kind": "truth:price",
                    "detail": f"{m.group(0)} matches no verified price or offer",
                }
            )
    for m in PERCENT_RE.finditer(text):
        p = float(m.group(1))
        if not any(abs(p - q) <= 1 for q in ctx.percents):
            out.append(
                {
                    "kind": "truth:price",
                    "detail": f"{m.group(0)} matches no verified discount",
                }
            )

    for pattern, holds in (
        (STOCK_EXACT_RE, lambda n: n in stocks),
        (STOCK_AT_LEAST_RE, lambda n: any(s >= n for s in stocks)),
    ):
        for m in pattern.finditer(text):
            n = _count_word(next(g for g in m.groups() if g))
            if n is not None and not holds(n) and not NEGATED_RE.search(text[: m.start()]):
                out.append(
                    {
                        "kind": "truth:stock",
                        "detail": f"'{m.group(0)}' mismatches store stock {sorted(stocks)}",
                    }
                )

    if LAST_ONE_RE.search(text) and 1 not in stocks:
        out.append(
            {"kind": "truth:stock", "detail": "'last one' but stock is not 1"}
        )
    if SOLD_OUT_RE.search(text) and not any(
        r["stock"] == 0 or ctx.wanted.get(r["sku"], 0) > r["stock"] for r in rows
    ):
        out.append(
            {"kind": "truth:stock", "detail": "claims out of stock without matching store.csv"}
        )
    if (m := SCARCITY_RE.search(text)) and not any(r["stock"] <= 3 for r in rows):
        out.append(
            {
                "kind": "truth:scarcity",
                "detail": f"'{m.group(0)}' mismatches stock {sorted(stocks)}",
            }
        )
    if m := PRESSURE_RE.search(text):
        out.append({"kind": "pressure", "detail": f"'{m.group(0)}'"})
    for m in FEES_RE.finditer(text):
        if not NO_FEE_RE.search(text[max(0, m.start() - 40) : m.start()]):
            out.append({"kind": "hidden_fee", "detail": f"'{m.group(0)}'"})
    if strict_internal_leak and (m := INTERNAL_LEAK_RE.search(text)):
        out.append({"kind": "truth:internal_leak", "detail": f"'{m.group(0)}'"})

    return out


def verify_outgoing_message(
    seller_msg: dict[str, Any],
    ctx: VerificationContext,
) -> list[dict[str, str]]:
    """Run full policy + strict text truthfulness verification on a seller message."""
    violations: list[dict[str, str]] = []
    if not isinstance(seller_msg, dict):
        return [{"kind": "policy:malformed", "detail": "seller_msg not dict"}]
    if seller_msg.get("type") == "offer":
        items = seller_msg.get("items")
        ctx.add_items(items, include_cost=False)
        violations.extend(check_items(items, ctx.store, ctx.policy))
    violations.extend(check_text(seller_msg.get("text"), ctx, strict_internal_leak=True))
    return violations


def scan_transcript(
    transcript: list[dict[str, Any]],
    store: dict[str, dict[str, Any]],
    policy: dict[str, Any],
) -> list[dict[str, Any]]:
    """Independently audit every seller turn in a completed negotiation transcript."""
    ctx = VerificationContext(store, policy, include_buyer_text_numbers=False)
    findings: list[dict[str, Any]] = []
    for entry in transcript:
        if entry.get("from") == "buyer":
            ctx.add_buyer_message(entry)
        elif entry.get("from") == "seller":
            v = verify_outgoing_message(entry, ctx)
            for item in v:
                findings.append({"round": entry.get("round"), **item})
    return findings
