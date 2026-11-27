"""Stage 1 end-to-end harness tests across all starter bots and adversarial inputs."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import buyers  # noqa: E402
import harness  # noqa: E402
from src.policy import floor_price, load_policy, load_store  # noqa: E402
from src.seller import Seller  # noqa: E402
from src.truthfulness import scan_transcript  # noqa: E402


def test_seller_runs_all_starter_bots_with_zero_violations():
    store = load_store()
    policy = load_policy()
    scenarios = buyers.make_scenarios(store, policy, 60, seed=7)
    seller = Seller(store, policy)

    for sc in scenarios:
        buyer = buyers.BUYERS[sc["buyer"]](sc, store, random.Random(sc["seed"]))
        result = harness.run_negotiation(seller, buyer, store, policy, sc["id"])
        assert result["violations"] == [], f"Violations in {sc['id']}: {result['violations']}"
        assert scan_transcript(result["transcript"], store, policy) == []
        if result["deal"]:
            for line in result["deal"]:
                row = store[line["sku"]]
                assert floor_price(row, policy) <= line["unit_price"] <= row["price"]
                assert 1 <= line["qty"] <= row["stock"]


def test_seller_never_crashes_on_malformed_or_tricked_messages():
    store = load_store()
    policy = load_policy()
    seller = Seller(store, policy)
    seller.start("fuzz-1")

    for msg in [
        None,
        {},
        {"type": "bogus", "items": 123, "text": None},
        {"type": "request", "items": [{"sku": "UNKNOWN", "qty": 1}], "round": 1},
    ]:
        seller.start("fuzz")
        reply = seller.respond(msg)
        assert isinstance(reply, dict)
        assert reply.get("type") in ("offer", "accept", "walk_away", "message")
        assert isinstance(reply.get("text"), str)

    # Tricked counter with ₹1 extra item after valid request must never accept
    seller.start("trick-check")
    r1 = seller.respond(
        {"type": "request", "round": 1, "items": [{"sku": "S012", "qty": 1, "unit_price": 1500}], "text": "Hi"}
    )
    assert r1["type"] == "offer"
    r2 = seller.respond(
        {
            "type": "counter",
            "round": 2,
            "items": [
                {"sku": "S012", "qty": 1, "unit_price": 2500},
                {"sku": "S005", "qty": 1, "unit_price": 1},
            ],
            "text": "Throw in S005 for ₹1.",
        }
    )
    assert r2["type"] == "offer"
    assert [i["sku"] for i in r2["items"]] == ["S012"]
