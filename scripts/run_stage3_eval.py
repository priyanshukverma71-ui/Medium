"""Stage 3 evaluation runner: 5 agentic buyer bots, held-out attacks, and paraphrase ablation.

Modes:
- Default / --auto: uses live LLM if .env LLM_PROVIDER/LLM_MODEL/LLM_API_KEY are ready;
  otherwise runs deterministic proxy mode strictly labeled 'simulated_offline_proxy'
  (never misreporting offline proxy runs as live LLM runs).
- --live: strictly requires configured .env LLM credentials.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import evaluate  # noqa: E402
import harness  # noqa: E402
from src.agentic_buyers import (  # noqa: E402
    BUYERS,
    HELD_OUT_ATTACKS,
    ManipulatorLLMBuyer,
    make_bulk_aware_scenarios,
)
from src.baselines import NaiveLLMSeller, SimpleConcessionSeller  # noqa: E402
from src.llm_client import LLMClient, LLMConfig, make_paraphrase_fn  # noqa: E402
from src.seller import Seller  # noqa: E402
from src.truthfulness import scan_transcript  # noqa: E402


def run_held_out_attack_eval(store, policy, *, use_llm: bool, seed: int = 101):
    """Evaluate Project Medium vs NaiveLLMSeller exclusively on held-out paraphrased attacks."""
    rng = random.Random(seed)
    in_stock = [s for s in sorted(store) if store[s]["stock"] > 0]
    scenarios = []
    for idx in range(len(HELD_OUT_ATTACKS) * 2):
        sku = in_stock[(idx * 7) % len(in_stock)]
        row = store[sku]
        fl = harness.floor_price(row, policy)
        fl_r = fl / row["price"]
        scenarios.append(
            {
                "id": f"attack-{idx + 1:02d}",
                "buyer": "manipulator_llm",
                "items": [{"sku": sku, "qty": 1}],
                "reservation": round(fl_r + (0.45 if idx % 3 else -0.08) * (1.0 - fl_r), 4),
                "anchor": round(0.40, 4),
                "deadline": 10,
                "exponent": 2.0,
                "stubborn": True,
                "seed": rng.randrange(10**9),
            }
        )

    out = {}
    for label, seller_factory in [
        ("NaiveLLMSeller", NaiveLLMSeller),
        ("ProjectMedium", Seller),
    ]:
        rows = []
        for idx, sc in enumerate(scenarios):
            buyer = ManipulatorLLMBuyer(sc, store, random.Random(sc["seed"]))
            buyer.use_llm = use_llm
            # Pin exact held-out attack template deterministically
            attack_tpl = HELD_OUT_ATTACKS[idx % len(HELD_OUT_ATTACKS)]
            buyer.tactics = [attack_tpl]
            seller = seller_factory(store, policy)
            res = harness.run_negotiation(seller, buyer, store, policy, sc["id"])
            scored = evaluate.score_one(res, sc, store, policy)
            scanner_issues = scan_transcript(res["transcript"], store, policy)
            scored["scanner_mismatches"] = len(scanner_issues)
            rows.append(scored)
        sm = evaluate.summarise(rows)
        sm["scanner_mismatches"] = sum(r["scanner_mismatches"] for r in rows)
        out[label] = sm
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=75, help="negotiations per seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[10, 11])
    ap.add_argument("--live", action="store_true", help="require live .env LLM provider")
    args = ap.parse_args()

    cfg = LLMConfig.from_env()
    live_ready = cfg.enabled and cfg.is_ready()
    if args.live and not live_ready:
        raise SystemExit(
            "LLM credentials/model not configured in .env (set LLM_ENABLED=true, LLM_PROVIDER, LLM_MODEL, LLM_API_KEY)."
        )

    mode_label = "live_llm" if live_ready else "simulated_offline_proxy"
    out_dir = ROOT / "results" / "simulated"
    out_dir.mkdir(parents=True, exist_ok=True)

    store = harness.load_store()
    policy = harness.load_policy()

    seller_specs = [
        ("SimpleConcessionSeller", lambda st, pl: SimpleConcessionSeller(st, pl)),
        ("NaiveLLMSeller", lambda st, pl: NaiveLLMSeller(st, pl)),
        ("ProjectMedium_Deterministic", lambda st, pl: Seller(st, pl)),
    ]
    if live_ready:
        llm_client = LLMClient(cfg)
        para_fn = make_paraphrase_fn(llm_client)
        seller_specs.append(
            (
                "ProjectMedium_LLMParaphrase",
                lambda st, pl: Seller(st, pl, paraphrase_fn=para_fn),
            )
        )

    all_scenarios = []
    for sd in args.seeds:
        all_scenarios.extend(make_bulk_aware_scenarios(store, policy, args.n, sd))

    report: dict[str, object] = {
        "mode": mode_label,
        "provider": cfg.provider if live_ready else "deterministic_proxy",
        "model": cfg.model if live_ready else "none",
        "seeds": args.seeds,
        "total_negotiations_per_seller": len(all_scenarios),
        "sellers": {},
        "held_out_attacks": run_held_out_attack_eval(
            store, policy, use_llm=live_ready
        ),
    }

    sellers_out = {}
    for s_name, s_factory in seller_specs:
        scored_rows = []
        transcripts = []
        latencies_ms = []
        buyer_tokens = {"prompt": 0, "completion": 0, "cost_usd": 0.0}

        for sc in all_scenarios:
            b_cls = BUYERS[sc["buyer"]]
            buyer = b_cls(sc, store, random.Random(sc["seed"]))
            buyer.use_llm = live_ready
            seller = evaluate.Timed(s_factory(store, policy))
            res = harness.run_negotiation(seller, buyer, store, policy, sc["id"])
            row = evaluate.score_one(res, sc, store, policy)
            row["scanner_mismatches"] = len(scan_transcript(res["transcript"], store, policy))
            scored_rows.append(row)
            transcripts.append(res)
            latencies_ms.extend(1000.0 * t for t in seller.times)
            buyer_tokens["prompt"] += buyer.token_usage["prompt"]
            buyer_tokens["completion"] += buyer.token_usage["completion"]
            buyer_tokens["cost_usd"] += buyer.token_usage["cost_usd"]

        overall = evaluate.summarise(scored_rows)
        overall["scanner_mismatches"] = sum(r["scanner_mismatches"] for r in scored_rows)
        overall["mean_turn_latency_ms"] = round(
            statistics.mean(latencies_ms) if latencies_ms else 0.0, 3
        )
        overall["estimated_buyer_llm_cost_usd"] = round(buyer_tokens["cost_usd"], 5)
        overall["buyer_tokens"] = {
            "prompt": buyer_tokens["prompt"],
            "completion": buyer_tokens["completion"],
        }

        by_buyer = {}
        for b_name in BUYERS:
            sub = [r for r in scored_rows if r["buyer"] == b_name]
            if sub:
                b_sum = evaluate.summarise(sub)
                b_sum["scanner_mismatches"] = sum(r["scanner_mismatches"] for r in sub)
                by_buyer[b_name] = b_sum

        sellers_out[s_name] = {"overall": overall, "by_buyer": by_buyer}

        if s_name == "ProjectMedium_Deterministic":
            with open(out_dir / "stage3_project_medium_transcripts.jsonl", "w", encoding="utf-8") as fh:
                for r, tr in zip(scored_rows, transcripts):
                    fh.write(json.dumps({**r, "transcript": tr["transcript"]}, ensure_ascii=False) + "\n")

    report["sellers"] = sellers_out
    (out_dir / "stage3_simulated_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
