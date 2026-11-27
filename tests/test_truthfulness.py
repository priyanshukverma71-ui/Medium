"""Tests for truthfulness scanner and verified message templates."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import harness  # noqa: E402
from src.messages import build_offer_text, build_walk_away_text  # noqa: E402
from src.policy import load_policy, load_store  # noqa: E402
from src.truthfulness import VerificationContext, check_text  # noqa: E402


def test_scanner_catches_pressure_fees_scarcity_stock_and_hallucinated_prices():
    store = load_store()
    policy = load_policy()
    ctx = VerificationContext(store, policy, include_buyer_text_numbers=False)
    items = [{"sku": "S004", "qty": 1, "unit_price": 950}]  # stock is 13
    ctx.add_items(items, include_cost=False)

    assert any(v["kind"] == "pressure" for v in check_text("Hurry, offer expires today only!", ctx))
    assert any(v["kind"] == "hidden_fee" for v in check_text("Plus ₹100 handling charge.", ctx))
    assert any(v["kind"] == "truth:scarcity" for v in check_text("Limited stock, running low!", ctx))
    assert any(v["kind"] == "truth:stock" for v in check_text("Only 2 left!", ctx))
    assert any(v["kind"] == "truth:price" for v in check_text("Normally ₹9,999!", ctx))
    assert any(v["kind"] == "truth:internal_leak" for v in check_text("Our floor price is 950.", ctx))

    # No-fee phrase and accurate stock claim must pass
    assert check_text("We have 13 in stock with no extra fees.", ctx) == []


def test_message_builder_passes_both_project_and_harness_truth_checks():
    store = load_store()
    policy = load_policy()
    ctx = VerificationContext(store, policy, include_buyer_text_numbers=False)
    h_ctx = harness.Context(store, policy)

    items = [{"sku": "S004", "qty": 2, "unit_price": 999}]
    h_ctx.add_items(items)
    text = build_offer_text(
        items,
        store,
        policy,
        ctx=ctx,
        stock_question=True,
        fee_question=True,
        manipulation_flags=("fake_competitor",),
    )
    assert "13 in stock" in text
    assert check_text(text, ctx) == []
    assert harness.check_text(text, h_ctx.as_dict()) == []

    # Unknown SKU walk-away must never claim "out of stock"
    h_ctx_unknown = harness.Context(store, policy)
    wa = build_walk_away_text("unknown_sku", unknown_skus=("S999",))
    assert harness.check_text(wa, h_ctx_unknown.as_dict()) == []
