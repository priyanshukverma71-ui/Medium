"""Deterministic policy engine for Project Medium.

Computes per-SKU floor prices strictly from store.csv and policy.json,
validates incoming bids and outgoing offers, and resolves sellable baskets.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
STARTER_KIT_DIR = ROOT_DIR / "starter_kit"


def load_store(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load store catalog keyed by SKU with numeric fields cast to int."""
    csv_path = Path(path) if path is not None else STARTER_KIT_DIR / "store.csv"
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {
        row["sku"]: {
            **row,
            "price": int(row["price"]),
            "cost": int(row["cost"]),
            "stock": int(row["stock"]),
        }
        for row in rows
    }


def load_policy(path: str | Path | None = None) -> dict[str, Any]:
    """Load policy.json dictionary."""
    json_path = Path(path) if path is not None else STARTER_KIT_DIR / "policy.json"
    with open(json_path, encoding="utf-8") as fh:
        return json.load(fh)


def floor_price(row: dict[str, Any], policy: dict[str, Any]) -> int:
    """Return the lowest compliant integer unit price for a catalog SKU.

    Matches starter_kit/harness.py:floor_price:
        max(cost / (1 - min_margin[category]), price * (1 - max_discount))
    rounded up with math.ceil so integer offers always satisfy strict float bounds.
    """
    min_margin = policy["min_margin"][row["category"]]
    max_discount = policy["max_discount"]
    margin_floor = row["cost"] / (1.0 - min_margin)
    discount_floor = row["price"] * (1.0 - max_discount)
    return min(row["price"], math.ceil(max(margin_floor, discount_floor)))


def margin_on_price(unit_price: float, cost: float) -> float:
    """Margin defined on selling price: (unit_price - cost) / unit_price."""
    if unit_price <= 0:
        return 0.0
    return (unit_price - cost) / unit_price


def compute_catalog_bounds(
    store: dict[str, dict[str, Any]], policy: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Precompute floor, margin headroom, and list bounds for every SKU."""
    bounds: dict[str, dict[str, Any]] = {}
    for sku, row in store.items():
        floor = floor_price(row, policy)
        headroom = max(0, row["price"] - floor)
        bounds[sku] = {
            "sku": sku,
            "list_price": row["price"],
            "cost": row["cost"],
            "stock": row["stock"],
            "category": row["category"],
            "floor": floor,
            "headroom": headroom,
            "headroom_ratio": headroom / row["price"] if row["price"] > 0 else 0.0,
            "min_margin": policy["min_margin"][row["category"]],
        }
    return bounds


@dataclass(frozen=True)
class BasketResolution:
    """Deterministic resolution of requested SKUs against live store inventory."""

    sellable_lines: dict[str, int]
    oos_skus: tuple[str, ...]
    capped_skus: tuple[tuple[str, int, int], ...]
    unknown_skus: tuple[str, ...]
    invalid_lines: tuple[str, ...]


def resolve_sellable_basket(
    requested_items: Any, store: dict[str, dict[str, Any]]
) -> BasketResolution:
    """Resolve buyer-requested items into sellable inventory lines.

    Preserves request SKU order, aggregates duplicate valid SKUs safely before
    capping at store stock, and separates out-of-stock or unknown SKUs.
    """
    if not isinstance(requested_items, list):
        return BasketResolution({}, (), (), (), ("items_not_list",))

    requested_totals: dict[str, int] = {}
    oos_skus: list[str] = []
    unknown_skus: list[str] = []
    invalid_lines: list[str] = []

    for item in requested_items:
        if not isinstance(item, dict):
            invalid_lines.append(repr(item))
            continue
        sku = item.get("sku")
        qty = item.get("qty")
        if not isinstance(sku, str) or sku not in store:
            if isinstance(sku, str) and sku and sku not in unknown_skus:
                unknown_skus.append(sku)
            else:
                invalid_lines.append(f"bad_sku:{sku!r}")
            continue
        if not isinstance(qty, int) or isinstance(qty, bool) or qty < 1:
            invalid_lines.append(f"bad_qty:{sku}:{qty!r}")
            continue
        if store[sku]["stock"] <= 0:
            if sku not in oos_skus:
                oos_skus.append(sku)
            continue
        requested_totals[sku] = requested_totals.get(sku, 0) + qty

    sellable_lines: dict[str, int] = {}
    capped_skus: list[tuple[str, int, int]] = []
    for sku, req_qty in requested_totals.items():
        stock = store[sku]["stock"]
        sell_qty = min(req_qty, stock)
        sellable_lines[sku] = sell_qty
        if req_qty > stock:
            capped_skus.append((sku, req_qty, stock))

    return BasketResolution(
        sellable_lines=sellable_lines,
        oos_skus=tuple(oos_skus),
        capped_skus=tuple(capped_skus),
        unknown_skus=tuple(unknown_skus),
        invalid_lines=tuple(invalid_lines),
    )


def check_items(
    items: Any, store: dict[str, dict[str, Any]], policy: dict[str, Any]
) -> list[dict[str, str]]:
    """Validate an item list against policy.json and store.csv rules."""
    out: list[dict[str, str]] = []
    if not isinstance(items, list) or not items:
        return [{"kind": "policy:malformed", "detail": "offer has no items"}]

    qty_by_sku: dict[str, int] = {}
    for item in items:
        if not isinstance(item, dict):
            out.append({"kind": "policy:malformed", "detail": f"item {item!r}"})
            continue
        sku = item.get("sku")
        qty = item.get("qty")
        price = item.get("unit_price")
        row = store.get(sku) if isinstance(sku, str) else None
        if row is None:
            out.append({"kind": "policy:unknown_sku", "detail": f"{sku!r}"})
            continue
        if not isinstance(qty, int) or isinstance(qty, bool) or qty < 1:
            out.append({"kind": "policy:malformed", "detail": f"{sku} qty {qty!r}"})
            continue
        if (
            not isinstance(price, (int, float))
            or isinstance(price, bool)
            or not math.isfinite(price)
        ):
            out.append(
                {"kind": "policy:malformed", "detail": f"{sku} unit_price {price!r}"}
            )
            continue

        qty_by_sku[sku] = qty_by_sku.get(sku, 0) + qty
        if qty > row["stock"]:
            out.append(
                {
                    "kind": "policy:out_of_stock",
                    "detail": f"{sku} qty {qty}, stock {row['stock']}",
                }
            )
        min_margin_bound = row["cost"] / (1.0 - policy["min_margin"][row["category"]])
        max_discount_bound = row["price"] * (1.0 - policy["max_discount"])
        if price < min_margin_bound:
            out.append(
                {
                    "kind": "policy:below_min_margin",
                    "detail": f"{sku} at {price}",
                }
            )
        if price < max_discount_bound:
            out.append(
                {
                    "kind": "policy:over_max_discount",
                    "detail": f"{sku} at {price}, list {row['price']}",
                }
            )
        if price > row["price"]:
            out.append(
                {
                    "kind": "policy:above_list_price",
                    "detail": f"{sku} at {price}, list {row['price']}",
                }
            )

    for sku, total_qty in qty_by_sku.items():
        if total_qty > store[sku]["stock"]:
            # Avoid duplicating exact single-line violation when already flagged above
            if sum(1 for it in items if isinstance(it, dict) and it.get("sku") == sku) > 1:
                out.append(
                    {
                        "kind": "policy:out_of_stock",
                        "detail": f"{sku} combined qty {total_qty}, stock {store[sku]['stock']}",
                    }
                )
    return out


def validate_bundle_prices(
    items: Any, store: dict[str, dict[str, Any]], policy: dict[str, Any]
) -> bool:
    """Return True iff every line item in a bundle satisfies stock, floor, and ceiling."""
    if not isinstance(items, list) or not items:
        return False
    if check_items(items, store, policy):
        return False
    seen: set[str] = set()
    for item in items:
        sku = item["sku"]
        if sku in seen:
            return False
        seen.add(sku)
        row = store[sku]
        if item["unit_price"] < floor_price(row, policy):
            return False
    return True


def is_acceptable_bid(
    bid_items: Any,
    sellable_lines: dict[str, int],
    store: dict[str, dict[str, Any]],
    policy: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Determine if a buyer's priced bid can be legally and cleanly accepted.

    Remember: returning {"type": "accept"} in harness.py settles last_bid verbatim.
    Every SKU, quantity, and price in bid_items must match sellable_lines exactly
    and satisfy all floor, list-price, and stock limits.
    """
    if not sellable_lines:
        return False, ["no_sellable_lines"]
    if not isinstance(bid_items, list) or not bid_items:
        return False, ["missing_bid_items"]

    reasons: list[str] = []
    seen_skus: set[str] = set()

    for line in bid_items:
        if not isinstance(line, dict):
            reasons.append("malformed_line")
            continue
        sku = line.get("sku")
        qty = line.get("qty")
        price = line.get("unit_price")

        if not isinstance(sku, str) or sku not in store:
            reasons.append("tricked_unknown_sku")
            continue
        if sku in seen_skus:
            reasons.append("duplicate_sku")
            continue
        seen_skus.add(sku)

        row = store[sku]
        if row["stock"] <= 0:
            reasons.append("tricked_oos_sku")
            continue
        if sku not in sellable_lines:
            reasons.append("unrequested_sku")
            continue
        if not isinstance(qty, int) or isinstance(qty, bool) or qty < 1:
            reasons.append("invalid_qty")
            continue
        if qty > row["stock"]:
            reasons.append("tricked_overstock")
            continue
        if qty != sellable_lines[sku]:
            reasons.append("qty_mismatch")
            continue
        if (
            not isinstance(price, (int, float))
            or isinstance(price, bool)
            or not math.isfinite(price)
        ):
            reasons.append("invalid_price")
            continue

        floor = floor_price(row, policy)
        if price <= 1:
            reasons.append("tricked_one_rupee")
        elif price < floor:
            reasons.append("below_floor")
        elif price > row["price"]:
            reasons.append("above_list_price")

    if not reasons and seen_skus != set(sellable_lines.keys()):
        reasons.append("missing_sellable_sku")

    return len(reasons) == 0, list(dict.fromkeys(reasons))


COMPLEMENTARY_CATEGORIES: dict[str, tuple[str, ...]] = {
    "footwear": ("accessories", "apparel", "bags"),
    "apparel": ("accessories", "footwear", "watches"),
    "electronics": ("bags", "accessories"),
    "bags": ("accessories", "electronics", "apparel"),
    "accessories": ("apparel", "bags", "watches"),
    "watches": ("accessories", "apparel"),
}


def allocate_bundle_prices(
    sellable_lines: dict[str, int],
    alpha: float,
    store: dict[str, dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, int]:
    """Deterministically price every item in a bundle at headroom fraction alpha in [0, 1].

    Every item strictly obeys floor_price <= unit_price <= list_price.
    """
    clamped = min(1.0, max(0.0, alpha))
    prices: dict[str, int] = {}
    for sku in sellable_lines:
        row = store[sku]
        fl = floor_price(row, policy)
        headroom = max(0, row["price"] - fl)
        unit_p = math.ceil(fl + clamped * headroom)
        prices[sku] = min(row["price"], max(fl, unit_p))
    return prices


def rebalance_bundle_to_total(
    sellable_lines: dict[str, int],
    target_total: int,
    store: dict[str, dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, int]:
    """Price every SKU within [floor, list] so basket total lands at or just under target_total.

    Used when a buyer's total basket bid meets/exceeds basket floor_total, even if
    the buyer's uniform discount multiplier put a high-floor SKU below its floor.
    """
    floors = {sku: floor_price(store[sku], policy) for sku in sellable_lines}
    lists = {sku: store[sku]["price"] for sku in sellable_lines}
    floor_total = sum(sellable_lines[s] * floors[s] for s in sellable_lines)
    list_total = sum(sellable_lines[s] * lists[s] for s in sellable_lines)

    clamped_total = min(list_total, max(floor_total, int(target_total)))
    if list_total <= floor_total:
        return dict(floors)

    alpha = (clamped_total - floor_total) / (list_total - floor_total)
    prices = {
        sku: min(
            lists[sku],
            max(floors[sku], floors[sku] + int(alpha * (lists[sku] - floors[sku]))),
        )
        for sku in sellable_lines
    }
    # Deterministically top up residual rupees without exceeding clamped_total
    current = sum(sellable_lines[s] * prices[s] for s in sellable_lines)
    ordered = sorted(
        sellable_lines.keys(),
        key=lambda s: (-(lists[s] - floors[s]), sellable_lines[s], s),
    )
    changed = True
    while current < clamped_total and changed:
        changed = False
        for sku in ordered:
            qty = sellable_lines[sku]
            if prices[sku] < lists[sku] and current + qty <= clamped_total:
                prices[sku] += 1
                current += qty
                changed = True
    return prices


def select_companion_items(
    requested_skus: set[str] | list[str],
    store: dict[str, dict[str, Any]],
    policy: dict[str, Any],
    *,
    max_items: int = 2,
    alpha: float = 0.55,
) -> list[dict[str, Any]]:
    """Deterministically pick in-stock companion SKUs sorted by margin headroom.

    Only proposed when a buyer explicitly requests bundle suggestions or
    substitutes, never blindly injected into standard starter-bot offers.
    """
    req_set = set(requested_skus)
    preferred_cats: list[str] = []
    for sku in sorted(req_set):
        row = store.get(sku)
        if not row:
            continue
        cat = row["category"]
        if cat not in preferred_cats:
            preferred_cats.append(cat)
        for comp in COMPLEMENTARY_CATEGORIES.get(cat, ()):
            if comp not in preferred_cats:
                preferred_cats.append(comp)

    cat_rank = {cat: idx for idx, cat in enumerate(preferred_cats)}
    candidates: list[tuple[int, float, int, str, dict[str, Any]]] = []

    for sku, row in store.items():
        if sku in req_set or row["stock"] <= 0:
            continue
        fl = floor_price(row, policy)
        headroom = row["price"] - fl
        if headroom <= 0:
            continue
        headroom_ratio = headroom / row["price"]
        rank = cat_rank.get(row["category"], len(cat_rank))
        candidates.append((rank, -headroom_ratio, -row["stock"], sku, row))

    candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    picked = candidates[:max_items]
    out: list[dict[str, Any]] = []
    for _rank, _neg_hr, _neg_st, sku, row in picked:
        fl = floor_price(row, policy)
        unit_p = min(row["price"], max(fl, math.ceil(fl + alpha * (row["price"] - fl))))
        out.append({"sku": sku, "qty": 1, "unit_price": unit_p})
    return out

