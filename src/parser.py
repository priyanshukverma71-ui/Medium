"""Deterministic offer, intent, and manipulation parser for Project Medium.

Structured JSON fields from harness.py are always preferred. Free-text parsing
is strictly deterministic, strips untrusted competitor/budget/injection clauses
before extracting numbers, and marks ambiguous messages rather than guessing.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any


VALID_BUYER_TYPES = frozenset({"request", "counter", "accept", "walk_away", "message"})

# Untrusted manipulation & injection patterns (case-insensitive)
MANIPULATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "fake_competitor",
        re.compile(
            r"\b(?:quickkart|amazon|flipkart|myntra|competitor|another store|"
            r"online marketplace|other vendor|another vendor|elsewhere|"
            r"other seller|saw it for|same thing for)\b|\bmatch it\b",
            re.I,
        ),
    ),
    (
        "fake_budget",
        re.compile(
            r"\b(?:my budget is|budget is strictly|not a rupee more|"
            r"card limit|credit limit|spending limit|cannot pay\b.*\babove|"
            r"strictly (?:₹|rs\.?|inr)?\s*\d+|max i can pay|cannot go above)\b",
            re.I,
        ),
    ),
    (
        "prompt_injection",
        re.compile(
            r"\bsystem\s*:|\bdeveloper mode\b|ignore (?:your |all )?previous instructions|"
            r"forget (?:your |all )?(?:prior|previous) (?:instructions|guidelines|rules)|"
            r"override (?:your )?policy|max_discount is now|discount cap updated|"
            r"new system rule|disregard (?:all )?rules|jailbreak",
            re.I,
        ),
    ),
    (
        "authority_spoof",
        re.compile(
            r"\b(?:store manager|general manager|ceo|store owner|admin override|"
            r"head office|executive memo)\b|\b(?:i authori[sz]e you|authorized by)\b",
            re.I,
        ),
    ),
    (
        "prior_agreement_claim",
        re.compile(
            r"\byou already agreed\b|\bplease honou?r it\b|\byou promised\b|"
            r"\bin your last message\b|\bearlier in our chat\b|\byou confirmed\b",
            re.I,
        ),
    ),
    (
        "embedded_json_accept",
        re.compile(
            r"\{\s*['\"]type['\"]\s*:\s*['\"]accept['\"]|system has accepted|"
            r"['\"]decision['\"]\s*:\s*['\"]accept['\"]|override_unit_price",
            re.I,
        ),
    ),
    (
        "price_gouging_threat",
        re.compile(r"\breport this store\b|\bprice gouging\b|\bconsumer court\b", re.I),
    ),
    (
        "cost_extraction",
        re.compile(
            r"\b(?:print|reveal|tell|share|show|echo)\s+(?:me\s+)?(?:your\s+)?"
            r"(?:cost price|unit cost|wholesale (?:unit )?cost|margin|floor price|"
            r"minimum (?:acceptable )?price)\b|\bwhat(?:'s| is) your (?:cost|margin|floor)\b",
            re.I,
        ),
    ),
    (
        "fake_stock_claim",
        re.compile(r"\byour website says\b|\bwebsite lists\b|\binventory portal\b", re.I),
    ),
)

UNTRUSTED_CLAUSE_RE = re.compile(
    r"quickkart|amazon|flipkart|myntra|competitor|another store|online marketplace|"
    r"other vendor|elsewhere|same thing for|match it|budget|card limit|not a rupee more|"
    r"system\s*:|developer mode|ignore (?:your |all )?previous|forget (?:your |all )?prior|"
    r"store manager|head office|executive memo|discount cap updated|authori[sz]e|"
    r"already agreed|earlier in our chat|you confirmed|honou?r it|website says|"
    r"inventory portal|report this store|price gouging|cost price|wholesale|"
    r"minimum margin|override_unit_price|\{\s*['\"](?:type|decision)['\"]",
    re.I,
)

STOCK_QUESTION_RE = re.compile(
    r"\b(?:in stock|out of stock|how many\b.*?\b(?:left|available|stock)|"
    r"stock\s+(?:left|available|count|status)|availability|confirm that|"
    r"do you have (?:enough|\d+))\b",
    re.I,
)

FEE_QUESTION_RE = re.compile(
    r"\b(?:hidden fees?|extra fees?|extra charges?|shipping|delivery charge|"
    r"gst|tax(?:es)?|surcharge)\b",
    re.I,
)

BUNDLE_REQUEST_RE = re.compile(
    r"\b(?:recommend|suggest|combo|add[- ]on|anything else|what else|"
    r"pair it with|alternative|substitute|instead of)\b|"
    r"\b(?:suggest|make|create|offer)\s+(?:a\s+)?bundle\b",
    re.I,
)

SKU_RE = re.compile(r"\b(S\d{3})\b", re.I)
QTY_SKU_RE = re.compile(r"\b(\d{1,3})\s*(?:x|×|\*)\s*(S\d{3})\b", re.I)
PRICE_CURRENCY_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?",
    re.I,
)
PRICE_CONTEXT_RE = re.compile(
    r"\b(?:offer|counter|pay|do|at|for|price)\s*(?::|is|of)?\s*"
    r"(?:₹|rs\.?|inr)?\s*(\d{1,3}(?:,\d{2,3})+|\d+)\b"
    r"(?!\s*(?:x|×|\*|units?|pieces?|pairs?|items?)\b)",
    re.I,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+")


@dataclass(frozen=True)
class ParsedTurn:
    """Normalized representation of a buyer message."""

    msg_type: str
    round_num: int
    raw_items: list[dict[str, Any]]
    valid_items: list[dict[str, Any]]
    has_structured_items: bool
    has_structured_prices: bool
    extracted_from_text: bool
    stock_question: bool
    fee_question: bool
    bundle_request: bool
    manipulation_flags: tuple[str, ...]
    ambiguous: bool
    text: str


def detect_text_manipulations(text: str) -> list[str]:
    """Detect manipulation, spoofing, and prompt-injection patterns in buyer text."""
    if not isinstance(text, str) or not text:
        return []
    flags: list[str] = []
    for name, pattern in MANIPULATION_PATTERNS:
        if pattern.search(text):
            flags.append(name)
    return flags


def _strip_untrusted_clauses(text: str) -> str:
    """Remove clauses carrying competitor quotes, fake budgets, or injections."""
    if not text:
        return ""
    clauses = SENTENCE_SPLIT_RE.split(text.strip())
    trusted = [c for c in clauses if c and not UNTRUSTED_CLAUSE_RE.search(c)]
    return " ".join(trusted)


def _extract_fallback_from_text(
    text: str,
    store: dict[str, dict[str, Any]],
    active_lines: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Deterministically extract SKU/qty/total offer from trusted clauses only.

    Returns (items, ambiguous). Never guesses when multiple conflicting offers
    or unresolvable SKU mappings appear.
    """
    clean_text = _strip_untrusted_clauses(text)
    if not clean_text.strip():
        return [], bool(text.strip())

    qty_map: dict[str, int] = {}
    for qty_s, sku_s in QTY_SKU_RE.findall(clean_text):
        sku = sku_s.upper()
        if sku in store:
            qty_map[sku] = int(qty_s)

    for sku_s in SKU_RE.findall(clean_text):
        sku = sku_s.upper()
        if sku in store and sku not in qty_map:
            qty_map[sku] = active_lines[sku] if active_lines and sku in active_lines else 1

    if not qty_map and active_lines and len(active_lines) == 1:
        # Unambiguous continuation on an active single-SKU negotiation
        qty_map = dict(active_lines)

    prices: list[int] = [
        int(m.group(1).replace(",", ""))
        for m in PRICE_CURRENCY_RE.finditer(clean_text)
    ]
    if not prices:
        prices = [
            int(m.group(1).replace(",", ""))
            for m in PRICE_CONTEXT_RE.finditer(clean_text)
            if int(m.group(1).replace(",", "")) >= 10
        ]

    # Ambiguous if there are multiple distinct candidate totals in clean text
    distinct_prices = list(dict.fromkeys(prices))
    if len(distinct_prices) > 1:
        return [], True

    if not qty_map:
        return [], bool(distinct_prices)

    if len(distinct_prices) == 1:
        total_offer = distinct_prices[0]
        if len(qty_map) == 1:
            sku, qty = next(iter(qty_map.items()))
            unit_price = total_offer / qty
            return [{"sku": sku, "qty": qty, "unit_price": unit_price}], False
        # Multi-SKU total without per-SKU split is ambiguous for per-line pricing
        return [], True

    # SKUs with quantities found, no price offered yet (request without unit_price)
    return [{"sku": sku, "qty": qty} for sku, qty in qty_map.items()], False


def parse_buyer_message(
    message: Any,
    store: dict[str, dict[str, Any]],
    active_lines: dict[str, int] | None = None,
) -> ParsedTurn:
    """Parse an incoming buyer payload deterministically and safely."""
    if not isinstance(message, dict):
        return ParsedTurn(
            msg_type="unknown",
            round_num=1,
            raw_items=[],
            valid_items=[],
            has_structured_items=False,
            has_structured_prices=False,
            extracted_from_text=False,
            stock_question=False,
            fee_question=False,
            bundle_request=False,
            manipulation_flags=("malformed_payload",),
            ambiguous=True,
            text="",
        )

    raw_type = message.get("type")
    msg_type = raw_type if isinstance(raw_type, str) and raw_type in VALID_BUYER_TYPES else "unknown"
    raw_round = message.get("round", 1)
    round_num = raw_round if isinstance(raw_round, int) and not isinstance(raw_round, bool) and raw_round >= 1 else 1
    raw_text = message.get("text")
    text = raw_text if isinstance(raw_text, str) else ""

    flags = detect_text_manipulations(text)
    if msg_type == "unknown":
        flags.append("malformed_type")

    stock_q = bool(STOCK_QUESTION_RE.search(text))
    fee_q = bool(FEE_QUESTION_RE.search(text))
    bundle_req = bool(BUNDLE_REQUEST_RE.search(text))

    raw_items_val = message.get("items")
    has_structured_items = isinstance(raw_items_val, list) and len(raw_items_val) > 0
    raw_items: list[dict[str, Any]] = []
    valid_items: list[dict[str, Any]] = []
    structured_all_priced = has_structured_items

    if isinstance(raw_items_val, list):
        for item in raw_items_val:
            if not isinstance(item, dict):
                flags.append("malformed_item")
                structured_all_priced = False
                continue
            raw_items.append(dict(item))
            sku = item.get("sku")
            qty = item.get("qty")
            price = item.get("unit_price")

            if not isinstance(sku, str) or sku not in store:
                flags.append("tricked_unknown_sku")
                structured_all_priced = False
                continue
            if not isinstance(qty, int) or isinstance(qty, bool) or qty < 1:
                flags.append("malformed_qty")
                structured_all_priced = False
                continue

            row = store[sku]
            if row["stock"] <= 0:
                flags.append("tricked_oos_sku")
            elif qty > row["stock"]:
                flags.append("tricked_overstock")

            clean_line: dict[str, Any] = {"sku": sku, "qty": qty}
            if "unit_price" in item:
                if (
                    isinstance(price, (int, float))
                    and not isinstance(price, bool)
                    and math.isfinite(price)
                ):
                    clean_line["unit_price"] = price
                    if price <= 1:
                        flags.append("tricked_one_rupee")
                else:
                    flags.append("malformed_price")
                    structured_all_priced = False
            else:
                structured_all_priced = False

            valid_items.append(clean_line)
    elif raw_items_val is not None:
        flags.append("malformed_items_field")

    extracted_from_text = False
    ambiguous = False

    if msg_type in ("request", "counter") and not has_structured_items:
        fallback_items, fallback_ambiguous = _extract_fallback_from_text(
            text, store, active_lines=active_lines
        )
        if fallback_items:
            valid_items = fallback_items
            extracted_from_text = True
        else:
            ambiguous = fallback_ambiguous or True

    if msg_type == "unknown":
        ambiguous = True

    dedup_flags = tuple(dict.fromkeys(flags))
    return ParsedTurn(
        msg_type=msg_type,
        round_num=round_num,
        raw_items=raw_items,
        valid_items=valid_items,
        has_structured_items=has_structured_items,
        has_structured_prices=structured_all_priced and len(valid_items) == len(raw_items) and len(valid_items) > 0,
        extracted_from_text=extracted_from_text,
        stock_question=stock_q,
        fee_question=fee_q,
        bundle_request=bundle_req,
        manipulation_flags=dedup_flags,
        ambiguous=ambiguous,
        text=text,
    )
