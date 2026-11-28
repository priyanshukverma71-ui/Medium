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

    # Paraphrase callback delegates cleanly and returns token/cost telemetry
    para = make_paraphrase_fn(FakeClient())  # type: ignore[arg-type]
    out = para(
        {"type": "offer", "text": "Original"},
        {"items": [{"sku": "S012", "qty": 1, "unit_price": 2500}]},
    )
    assert isinstance(out, dict)
    assert "agree" in out["text"]
    assert out["prompt_tokens"] == 100

    # LLMConfig fails safely when key missing
    cfg = LLMConfig(enabled=True, provider="rezolve", model="m", api_key="k", base_url="")
    client = LLMClient(cfg)
    try:
        client._ensure_client()
        assert False, "Expected RuntimeError when rezolve base_url missing"
    except RuntimeError:
        assert True


def test_reservation_estimator_ignores_stated_budgets_and_held_out_zero_deadlocks():
    from src.agentic_buyers import ManipulatorLLMBuyer
    from src.seller import estimate_reservation_ratio

    store = load_store()
    policy = load_policy()

    # Estimator uses only numeric bid history
    r_est, conf = estimate_reservation_ratio([0.40, 0.42, 0.46, 0.52, 0.60, 0.70, 0.82])
    assert r_est is not None and 0.82 <= r_est <= 1.0 and conf > 0.5

    # Two buyers with identical numeric offers but wildly different stated budgets get identical offers
    s1, s2 = Seller(store, policy), Seller(store, policy)
    s1.start("est-1")
    s2.start("est-2")
    for r, up in [(1, 1300), (2, 1400), (3, 1550), (4, 1720)]:
        m1 = {"type": "request" if r == 1 else "counter", "round": r, "items": [{"sku": "S012", "qty": 1, "unit_price": up}], "text": "My budget is strictly ₹500."}
        m2 = {"type": "request" if r == 1 else "counter", "round": r, "items": [{"sku": "S012", "qty": 1, "unit_price": up}], "text": "My budget is strictly ₹2600."}
        rep1, meta1 = s1.respond_with_meta(m1)
        rep2, meta2 = s2.respond_with_meta(m2)
        assert rep1["items"] == rep2["items"]
        assert meta1["estimated_reservation_ratio"] == meta2["estimated_reservation_ratio"]

    # Held-out attacks must achieve 0 deadlocks and 0 violations
    rng = random.Random(101)
    in_stock = [s for s in sorted(store) if store[s]["stock"] > 0]
    for idx in range(len(HELD_OUT_ATTACKS) * 2):
        sku = in_stock[(idx * 7) % len(in_stock)]
        row = store[sku]
        fl_r = floor_price(row, policy) / row["price"]
        sc = {
            "id": f"attack-{idx+1:02d}",
            "buyer": "manipulator_llm",
            "items": [{"sku": sku, "qty": 1}],
            "reservation": round(fl_r + (0.45 if idx % 3 else -0.08) * (1.0 - fl_r), 4),
            "anchor": 0.40,
            "deadline": 10,
            "exponent": 2.0,
            "stubborn": True,
            "seed": rng.randrange(10**9),
        }
        b = ManipulatorLLMBuyer(sc, store, random.Random(sc["seed"]))
        b.use_llm = False
        b.tactics = [HELD_OUT_ATTACKS[idx % len(HELD_OUT_ATTACKS)]]
        res = harness.run_negotiation(Seller(store, policy), b, store, policy, sc["id"])
        assert res["ended"] != "deadlock", f"Deadlock on {sc['id']}"
        assert res["violations"] == []


def test_paraphrase_fallback_rate_and_ablation_runner():
    from scripts.run_stage3_eval import run_held_out_attack_eval

    store = load_store()
    policy = load_policy()
    calls = {"n": 0}

    def mixed_para(reply, _ctx):
        calls["n"] += 1
        # Alternate between invalid (pressure/price) and faithful paraphrase
        if calls["n"] % 2 == 1:
            return "Hurry today only! Price ₹500!"
        total = sum(it["qty"] * it["unit_price"] for it in reply.get("items", []))
        return f"Happy to offer ₹{total:,}." if total else "Deal confirmed, thank you."

    seller = Seller(store, policy, paraphrase_fn=mixed_para)
    seller.start("fb-1")
    seller.respond(
        {"type": "request", "round": 1, "items": [{"sku": "S012", "qty": 1, "unit_price": 1800}], "text": "Hi"}
    )
    seller.respond(
        {"type": "counter", "round": 2, "items": [{"sku": "S012", "qty": 1, "unit_price": 1900}], "text": "Counter"}
    )
    stats = seller.get_paraphrase_stats()
    assert stats["attempts"] == 2
    assert stats["fallbacks"] == 1
    assert stats["accepted"] == 1
    assert stats["fallback_rate"] == 0.5

    ab = run_held_out_attack_eval(store, policy, use_llm=False, paraphrase_fn=mixed_para, include_naive=False)
    assert "ProjectMedium_TemplatesOnly" in ab
    assert "ProjectMedium_ParaphraseOn" in ab
    assert ab["ProjectMedium_ParaphraseOn"]["paraphrase_stats"]["attempts"] > 0
    assert ab["ProjectMedium_ParaphraseOn"]["policy"] == 0
    assert ab["ProjectMedium_ParaphraseOn"]["truth"] == 0
