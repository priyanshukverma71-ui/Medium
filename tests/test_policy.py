"""Unit and property tests for deterministic policy floor, stock, and bundle checks."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import harness  # noqa: E402
from src.policy import (  # noqa: E402
    check_items,
    compute_catalog_bounds,
    floor_price,
    is_acceptable_bid,
    load_policy,
    load_store,
    margin_on_price,
    rebalance_bundle_to_total,
    resolve_sellable_basket,
    validate_bundle_prices,
)


def test_floor_price_matches_harness_for_every_sku():
    store = load_store()
    policy = load_policy()
    assert len(store) == 100
    bounds = compute_catalog_bounds(store, policy)

    for sku, row in store.items():
        expected = harness.floor_price(row, policy)
        actual = floor_price(row, policy)
        assert actual == expected
        assert bounds[sku]["floor"] == actual
        assert actual <= row["price"]

        # Verify floor satisfies both min_margin and max_discount strictly
        assert margin_on_price(actual, row["cost"]) + 1e-12 >= policy["min_margin"][row["category"]]
        assert actual >= row["price"] * (1.0 - policy["max_discount"]) - 1e-12

        # Verify floor - 1 breaks policy when floor > row["cost"] and floor <= price
        if actual > 1:
            violations = check_items(
                [{"sku": sku, "qty": 1, "unit_price": actual - 1}], store, policy
            )
            if row["stock"] >= 1:
                assert any(
                    v["kind"] in ("policy:below_min_margin", "policy:over_max_discount")
                    for v in violations
                )


def test_never_sell_out_of_stock_or_over_stock():
    store = load_store()
    policy = load_policy()
    oos_skus = [sku for sku, row in store.items() if row["stock"] == 0]
    assert len(oos_skus) == 15

    for sku in oos_skus:
        res = resolve_sellable_basket([{"sku": sku, "qty": 1}], store)
        assert res.sellable_lines == {}
        assert sku in res.oos_skus
        assert check_items([{"sku": sku, "qty": 1, "unit_price": store[sku]["price"]}], store, policy)

    # Duplicate SKU lines exceeding stock must be caught
    in_stock = next(r for r in store.values() if 1 <= r["stock"] <= 3)
    dup_items = [
        {"sku": in_stock["sku"], "qty": in_stock["stock"], "unit_price": in_stock["price"]},
        {"sku": in_stock["sku"], "qty": 1, "unit_price": in_stock["price"]},
    ]
    assert any(v["kind"] == "policy:out_of_stock" for v in check_items(dup_items, store, policy))
    assert not validate_bundle_prices(dup_items, store, policy)


def test_property_1200_randomized_offers_zero_violations_or_below_floor():
    store = load_store()
    policy = load_policy()
    rng = random.Random(42)
    skus = sorted(store)
    in_stock_skus = [s for s in skus if store[s]["stock"] > 0]

    for _ in range(1200):
        chosen = rng.sample(skus, rng.choice([1, 2, 3]))
        req = [{"sku": s, "qty": rng.randint(1, 6)} for s in chosen]
        res = resolve_sellable_basket(req, store)

        # Resolved quantities never exceed stock and never include OOS items
        for sku, qty in res.sellable_lines.items():
            assert 1 <= qty <= store[sku]["stock"]

        # Construct random buyer bids over both valid and tampered baskets
        candidate_lines = []
        for s in rng.sample(in_stock_skus, rng.choice([1, 2])):
            row = store[s]
            qty = rng.randint(0, row["stock"] + 3)
            price = rng.choice(
                [
                    -10,
                    0,
                    1,
                    floor_price(row, policy) - 1,
                    floor_price(row, policy),
                    rng.randint(floor_price(row, policy), row["price"]),
                    row["price"] + 50,
                    float("nan"),
                ]
            )
            candidate_lines.append({"sku": s, "qty": qty, "unit_price": price})

        ok, _reasons = is_acceptable_bid(
            candidate_lines, res.sellable_lines, store, policy
        )
        if ok:
            # Whenever accepted, harness.check_items MUST report 0 violations
            # and every line must be >= floor and <= list
            assert harness.check_items(candidate_lines, store, policy) == []
            for line in candidate_lines:
                row = store[line["sku"]]
                assert floor_price(row, policy) <= line["unit_price"] <= row["price"]
                assert 1 <= line["qty"] <= row["stock"]


def test_property_bundle_rebalance_respects_floor_and_max_discount():
    store = load_store()
    policy = load_policy()
    rng = random.Random(101)
    in_stock = [s for s in sorted(store) if store[s]["stock"] >= 2]

    for _ in range(300):
        chosen = rng.sample(in_stock, rng.choice([2, 3]))
        lines = {s: rng.randint(1, min(3, store[s]["stock"])) for s in chosen}
        floor_tot = sum(lines[s] * floor_price(store[s], policy) for s in lines)
        list_tot = sum(lines[s] * store[s]["price"] for s in lines)
        target = rng.randint(max(0, floor_tot - 200), list_tot + 200)

        prices = rebalance_bundle_to_total(lines, target, store, policy)
        items = [{"sku": s, "qty": q, "unit_price": prices[s]} for s, q in lines.items()]
        assert harness.check_items(items, store, policy) == []
        for s, p in prices.items():
            row = store[s]
            assert floor_price(row, policy) <= p <= row["price"]
            assert p >= row["price"] * (1.0 - policy["max_discount"]) - 1e-12
        total = sum(lines[s] * prices[s] for s in lines)
        assert floor_tot <= total <= list_tot
        if floor_tot <= target <= list_tot:
            assert total <= target
