"""Goal 7 Cost and Latency Report: LLM-off vs Paraphrase-on modes -> results/cost_latency.json."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import buyers  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
from src.llm_client import LLMConfig, estimate_cost_usd  # noqa: E402
from src.seller import Seller  # noqa: E402


def main() -> None:
    store = harness.load_store()
    policy = harness.load_policy()
    scs = buyers.make_scenarios(store, policy, 210, 0)

    # 1. Measured LLM-off mode over 210 negotiations
    results, transcripts, turn_times = evaluate.run(
        Seller, scs, buyers.BUYERS, store, policy, workers=1
    )
    turn_ms = sorted(1000.0 * t for t in turn_times)
    mean_rounds = statistics.mean(r["rounds"] for r in results)
    mean_turn_ms = statistics.mean(turn_ms)

    llm_off = {
        "mode": "llm_off_deterministic",
        "measured": True,
        "negotiations": len(results),
        "total_seller_turns": len(turn_ms),
        "mean_rounds_per_negotiation": round(mean_rounds, 3),
        "mean_turn_latency_ms": round(mean_turn_ms, 4),
        "p50_turn_latency_ms": round(turn_ms[len(turn_ms) // 2], 4),
        "p95_turn_latency_ms": round(turn_ms[int(0.95 * (len(turn_ms) - 1))], 4),
        "mean_negotiation_latency_ms": round(mean_turn_ms * mean_rounds, 4),
        "estimated_cost_per_negotiation_usd": 0.0,
    }

    # 2. Paraphrase-on mode: read live summary if generated, else compute overhead + analytical token estimate
    live_path = ROOT / "results" / "live" / "stage3_live_summary.json"
    if live_path.exists():
        live_data = json.loads(live_path.read_text(encoding="utf-8"))
        p_seller = live_data.get("sellers", {}).get("ProjectMedium_ParaphraseOn", {}).get("overall", {})
        p_stats = p_seller.get("paraphrase_stats", {})
        n_neg = p_seller.get("n", 1) or 1
        paraphrase_on = {
            "mode": "paraphrase_on_live_measured",
            "measured": True,
            "provider": live_data.get("provider"),
            "model": live_data.get("model"),
            "negotiations": n_neg,
            "mean_turn_latency_ms": p_seller.get("mean_turn_latency_ms"),
            "mean_negotiation_latency_ms": round(
                (p_seller.get("mean_turn_latency_ms", 0.0) or 0.0)
                * (p_seller.get("rounds", 1.0) or 1.0),
                3,
            ),
            "paraphrase_attempts": p_stats.get("attempts", 0),
            "paraphrase_fallback_rate": p_stats.get("fallback_rate", 0.0),
            "estimated_cost_per_negotiation_usd": round(
                (p_stats.get("cost_usd", 0.0) or 0.0) / n_neg, 6
            ),
        }
    else:
        # Measure local deterministic + verifier overhead with zero-latency stub paraphrase
        # and compute exact analytical token cost from actual draft character lengths.
        draft_chars = []
        for tr in transcripts:
            for m in tr["transcript"]:
                if m["from"] == "seller" and m.get("text"):
                    draft_chars.append(len(m["text"]))
        mean_draft_tokens = max(12, round((statistics.mean(draft_chars) if draft_chars else 80) / 4.0))
        system_prompt_tokens = 75
        prompt_tokens_per_turn = system_prompt_tokens + mean_draft_tokens + 20
        completion_tokens_per_turn = mean_draft_tokens
        cheap_model = "gpt-4o-mini"
        cost_per_turn = estimate_cost_usd(
            cheap_model, prompt_tokens_per_turn, completion_tokens_per_turn
        )

        # Time local paraphrase gate overhead with deterministic no-network stub
        def stub_para(reply, _ctx):
            return {"text": reply.get("text", ""), "prompt_tokens": prompt_tokens_per_turn, "completion_tokens": completion_tokens_per_turn, "latency_ms": 0.0, "cost_usd": cost_per_turn}

        t0 = time.perf_counter()
        para_seller = Seller(store, policy, paraphrase_fn=stub_para)
        eval_res, _, para_times = evaluate.run(
            lambda st, pl: para_seller, scs[:30], buyers.BUYERS, store, policy, workers=1
        )
        local_gate_ms = statistics.mean(1000.0 * t for t in para_times)

        paraphrase_on = {
            "mode": "paraphrase_on_analytical_estimate",
            "measured_live_api": False,
            "note": "No .env LLM_API_KEY configured; local gate overhead measured directly and LLM token cost estimated from observed draft lengths at gpt-4o-mini rates ($0.15/1M in, $0.60/1M out). Network API latency (~250-700 ms/turn) depends on provider.",
            "reference_model": cheap_model,
            "local_gate_overhead_ms_per_turn": round(local_gate_ms, 4),
            "mean_rounds_per_negotiation": round(mean_rounds, 3),
            "estimated_prompt_tokens_per_turn": prompt_tokens_per_turn,
            "estimated_completion_tokens_per_turn": completion_tokens_per_turn,
            "estimated_cost_per_turn_usd": cost_per_turn,
            "estimated_cost_per_negotiation_usd": round(cost_per_turn * mean_rounds, 6),
        }

    out = {"llm_off": llm_off, "paraphrase_on": paraphrase_on}
    out_path = ROOT / "results" / "cost_latency.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
