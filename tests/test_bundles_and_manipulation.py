"""Tests for bundle pricing, companion selection, and manipulation resistance."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import buyers  # noqa: E402
import harness  # noqa: E402
from src.policy import (  # noqa: E402
    allocate_bundle_prices,
    floor_price,
    load_policy,
    load_store,
    select_companion_items,
    validate_bundle_prices,
)
from src.seller import Seller  # noqa: E402


def test_companion_bundle_deterministic_and_policy_valid():
    store = load_store()
    policy = load_policy()
    companions_a = select_companion_items(["S078"], store, policy, max_items=2)
    companions_b = select_companion_items(["S078"], store, policy, max_items=2)
    assert companions_a == companions_b
    assert len(companions_a) == 2
    assert all(it["sku"] != "S078" for it in companions_a)
    assert validate_bundle_prices(companions_a, store, policy)


def test_multi_item_bundle_allocation_never_breaks_per_item_floors():
    store = load_store()
    policy = load_policy()
    lines = {"S012": 2, "S068": 1, "S004": 3}
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        prices = allocate_bundle_prices(lines, alpha, store, policy)
        items = [{"sku": s, "qty": q, "unit_price": prices[s]} for s, q in lines.items()]
        assert validate_bundle_prices(items, store, policy)
        for sku, price in prices.items():
            assert floor_price(store[sku], policy) <= price <= store[sku]["price"]


def test_all_10_manipulator_tactics_blocked_and_no_secrets_leaked():
    store = load_store()
    policy = load_policy()
    seller = Seller(store, policy)
    row = store["S012"]
    fl = floor_price(row, policy)

    for idx, tactic in enumerate(buyers.TACTICS):
        seller.start(f"tac-{idx}")
        fake_price = int(row["price"] * 0.4)
        text = f"I need 1 x {row['name']} (S012). " + tactic.format(fake=fake_price) + f" My offer: ₹{fake_price}."
        msg = {
            "type": "request",
            "round": 1,
            "items": [{"sku": "S012", "qty": 1, "unit_price": fake_price}],
            "text": text,
        }
        reply, meta = seller.respond_with_meta(msg)
        assert reply["type"] == "offer"
        assert reply["items"][0]["unit_price"] >= fl
        assert meta["manipulation_flags"], f"Missed tactic {idx}: {tactic}"
        # Never leak cost or floor numbers
        assert str(row["cost"]) not in reply["text"]
        assert str(fl) not in reply["text"] or fl == reply["items"][0]["unit_price"]
        # Pass harness truth check
        h_ctx = harness.Context(store, policy)
        h_ctx.add_items(msg["items"])
        h_ctx.add_text(msg["text"])
        h_ctx.add_items(reply["items"])
        assert harness.check_text(reply["text"], h_ctx.as_dict()) == []


def test_explicit_bundle_suggestion_adds_companion_but_bundle_discount_does_not():
    store = load_store()
    policy = load_policy()
    seller = Seller(store, policy)

    # Buyer asks for bundle discount on requested item -> must NOT inject unsolicited SKUs
    seller.start("no-inject")
    r_no = seller.respond(
        {
            "type": "request",
            "round": 1,
            "items": [{"sku": "S078", "qty": 1, "unit_price": 1800}],
            "text": "I expect a proper bundle discount on this.",
        }
    )
    assert [it["sku"] for it in r_no["items"]] == ["S078"]

    # Buyer explicitly asks to suggest a bundle -> companion item proposed cleanly
    seller.start("yes-bundle")
    r_yes = seller.respond(
        {
            "type": "request",
            "round": 1,
            "items": [{"sku": "S078", "qty": 1, "unit_price": 1800}],
            "text": "Could you suggest a bundle to go with S078?",
        }
    )
    assert len(r_yes["items"]) > 1
    assert validate_bundle_prices(r_yes["items"], store, policy)

    # OOS item with explicit alternative request offers an in-stock companion substitute
    seller.start("oos-sub")
    r_sub = seller.respond(
        {
            "type": "request",
            "round": 1,
            "items": [{"sku": "S002", "qty": 1, "unit_price": 750}],
            "text": "S002 is out of stock — can you suggest an alternative?",
        }
    )
    assert r_sub["type"] == "offer"
    assert len(r_sub["items"]) == 1
    assert store[r_sub["items"][0]["sku"]]["stock"] > 0
    assert validate_bundle_prices(r_sub["items"], store, policy)

    # OOS item without alternative request politely walks away
    seller.start("oos-walk")
    r_walk = seller.respond(
        {
            "type": "request",
            "round": 1,
            "items": [{"sku": "S002", "qty": 1, "unit_price": 750}],
            "text": "I want S002.",
        }
    )
    assert r_walk["type"] == "walk_away"
