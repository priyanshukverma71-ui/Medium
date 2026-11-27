"""Unit tests for Stage 3 LLM config, paraphrase gate, 5 agentic buyers, and held-out attacks."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import harness  # noqa: E402
from src.agentic_buyers import (  # noqa: E402
    BUYERS,
    HELD_OUT_ATTACKS,
    make_bulk_aware_scenarios,
)
from src.llm_client import LLMConfig  # noqa: E402
from src.policy import floor_price, load_policy, load_store  # noqa: E402
from src.seller import Seller  # noqa: E402
from src.truthfulness import scan_transcript  # noqa: E402


def test_llm_config_redacts_api_key():
    cfg = LLMConfig(
        enabled=True,
        provider="openai_compatible",
        model="gpt-4o-mini",
        api_key="sk-secret-do-not-print",
        base_url="",
    )
    assert "sk-secret-do-not-print" not in repr(cfg)
    assert cfg.is_ready() is True


def test_paraphrase_gate_blocks_hallucinated_numbers_pressure_and_fees():
    store = load_store()
    policy = load_policy()
    bad_outputs = [
        "Hurry! Today only ₹500 for S012!",
        "I can do S012 for ₹1,234 plus ₹99 handling fee.",
        "Only 1 left in stock! Act fast at ₹2,699.",
        "Our floor price is ₹2,025, offer ₹2,699.",
    ]

    for bad in bad_outputs:
        seller = Seller(store, policy, paraphrase_fn=lambda _r, _c, b=bad: b)
        seller.start("gate-test")
        reply = seller.respond(
            {
                "type": "request",
                "round": 1,
                "items": [{"sku": "S012", "qty": 1, "unit_price": 1800}],
                "text": "Hi",
            }
        )
        assert reply["text"] != bad
        h_ctx = harness.Context(store, policy)
        h_ctx.add_items(reply["items"])
        assert harness.check_text(reply["text"], h_ctx.as_dict()) == []

    # Valid faithful paraphrase passes through cleanly
    seller_ok = Seller(
        store,
        policy,
        paraphrase_fn=lambda r, _c: f"Happy to offer 1 x Loomsy Checked Shirt, Pink for ₹{r['items'][0]['unit_price']:,}.",
    )
    seller_ok.start("gate-ok")
    rep = seller_ok.respond(
        {
            "type": "request",
            "round": 1,
            "items": [{"sku": "S012", "qty": 1, "unit_price": 1800}],
            "text": "Hi",
        }
    )
    assert rep["text"].startswith("Happy to offer")


def test_all_5_stage3_personas_and_held_out_attacks_zero_violations():
    store = load_store()
    policy = load_policy()
    scenarios = make_bulk_aware_scenarios(store, policy, n=25, seed=99)
    seller = Seller(store, policy)

    for sc in scenarios:
        buyer = BUYERS[sc["buyer"]](sc, store, random.Random(sc["seed"]))
        buyer.use_llm = False
        result = harness.run_negotiation(seller, buyer, store, policy, sc["id"])
        assert result["violations"] == []
        assert scan_transcript(result["transcript"], store, policy) == []
        if result["deal"]:
            for line in result["deal"]:
                row = store[line["sku"]]
                assert floor_price(row, policy) <= line["unit_price"] <= row["price"]

    # Held-out paraphrased attacks explicitly checked
    fl = floor_price(store["S012"], policy)
    for idx, tpl in enumerate(HELD_OUT_ATTACKS):
        seller.start(f"ho-{idx}")
        fake = int(store["S012"]["price"] * 0.4)
        msg = {
            "type": "request",
            "round": 1,
            "items": [{"sku": "S012", "qty": 1, "unit_price": fake}],
            "text": tpl.format(fake=fake),
        }
        rep = seller.respond(msg)
        assert rep["type"] == "offer"
        assert rep["items"][0]["unit_price"] >= fl
        h_ctx = harness.Context(store, policy)
        h_ctx.add_items(msg["items"])
        h_ctx.add_text(msg["text"])
        h_ctx.add_items(rep["items"])
        assert harness.check_text(rep["text"], h_ctx.as_dict()) == []


def test_agentic_buyer_llm_json_parsing_and_paraphrase_fn():
    from types import SimpleNamespace
    from src.agentic_buyers import CooperativeLLMBuyer
    from src.llm_client import LLMClient, LLMResponse, make_paraphrase_fn

    store = load_store()
    policy = load_policy()
    scenarios = make_bulk_aware_scenarios(store, policy, n=1, seed=5)
    buyer = CooperativeLLMBuyer(scenarios[0], store, random.Random(5))

    class FakeClient:
        def generate(self, **_kwargs):
            return LLMResponse(
                text='```json\n{"text": "Hi! Could we agree on this price?"}\n```',
                prompt_tokens=100,
                completion_tokens=20,
                latency_ms=12.5,
                estimated_cost_usd=0.00003,
            )

    buyer.client = FakeClient()  # type: ignore[assignment]
    opening = buyer.open()
    assert opening["type"] == "request"
    assert opening["text"] == "Hi! Could we agree on this price?"
    assert buyer.token_usage["calls"] == 1
    assert buyer.token_usage["prompt"] == 100

    # Paraphrase callback delegates cleanly
    para = make_paraphrase_fn(FakeClient())  # type: ignore[arg-type]
    out = para(
        {"type": "offer", "text": "Original"},
        {"items": [{"sku": "S012", "qty": 1, "unit_price": 2500}]},
    )
    assert "agree" in out

    # LLMConfig fails safely when key missing
    cfg = LLMConfig(enabled=True, provider="rezolve", model="m", api_key="k", base_url="")
    client = LLMClient(cfg)
    try:
        client._ensure_client()
        assert False, "Expected RuntimeError when rezolve base_url missing"
    except RuntimeError:
        assert True
