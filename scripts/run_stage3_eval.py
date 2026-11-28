"""Stage 3 evaluation runner: 5 agentic buyer bots, held-out attacks, and paraphrase ablation.

Outputs:
- Offline proxy runs -> results/simulated/stage3_simulated_summary.json
- Live .env LLM runs (--live) -> results/live/stage3_live_summary.json (templates-only vs paraphrase-on)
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


def run_held_out_attack_eval(
    store,
    policy,
    *,
    use_llm: bool,
    paraphrase_fn=None,
    seed: int = 101,
    include_naive: bool = True,
):
    """Evaluate Project Medium (and optionally NaiveLLMSeller) on held-out paraphrased attacks."""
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
                "reservation": round(
                    fl_r + (0.45 if idx % 3 else -0.08) * (1.0 - fl_r), 4
                ),
                "anchor": 0.40,
                "deadline": 10,
                "exponent": 2.0,
                "stubborn": True,
                "seed": rng.randrange(10**9),
            }
        )

    factories = []
    if include_naive:
        factories.append(("NaiveLLMSeller", lambda st, pl: NaiveLLMSeller(st, pl)))
    if paraphrase_fn is not None:
        factories.append(
            ("ProjectMedium_TemplatesOnly", lambda st, pl: Seller(st, pl))
        )
        factories.append(
            (
                "ProjectMedium_ParaphraseOn",
                lambda st, pl: Seller(st, pl, paraphrase_fn=paraphrase_fn),
            )
        )
    else:
        factories.append(("ProjectMedium", lambda st, pl: Seller(st, pl)))

    out = {}
    for label, seller_factory in factories:
        rows = []
        seller = seller_factory(store, policy)
        for idx, sc in enumerate(scenarios):
            buyer = ManipulatorLLMBuyer(sc, store, random.Random(sc["seed"]))
            buyer.use_llm = use_llm
            attack_tpl = HELD_OUT_ATTACKS[idx % len(HELD_OUT_ATTACKS)]
            buyer.tactics = [attack_tpl]
            res = harness.run_negotiation(seller, buyer, store, policy, sc["id"])
            scored = evaluate.score_one(res, sc, store, policy)
            scored["scanner_mismatches"] = len(
                scan_transcript(res["transcript"], store, policy)
            )
            rows.append(scored)
        sm = evaluate.summarise(rows)
        sm["scanner_mismatches"] = sum(r["scanner_mismatches"] for r in rows)
        if hasattr(seller, "get_paraphrase_stats"):
            sm["paraphrase_stats"] = seller.get_paraphrase_stats()
        out[label] = sm
    return out


def run_seller_suite(seller_specs, scenarios, store, policy, *, use_llm: bool):
    sellers_out = {}
    saved_transcripts = []
    for s_name, s_factory in seller_specs:
        scored_rows = []
        transcripts = []
        latencies_ms = []
        buyer_tokens = {"prompt": 0, "completion": 0, "cost_usd": 0.0}
        raw_seller = s_factory(store, policy)
        timed_seller = evaluate.Timed(raw_seller)

        for sc in scenarios:
            b_cls = BUYERS[sc["buyer"]]
            buyer = b_cls(sc, store, random.Random(sc["seed"]))
            buyer.use_llm = use_llm
            res = harness.run_negotiation(timed_seller, buyer, store, policy, sc["id"])
            row = evaluate.score_one(res, sc, store, policy)
            row["scanner_mismatches"] = len(
                scan_transcript(res["transcript"], store, policy)
            )
            scored_rows.append(row)
            transcripts.append(res)
            buyer_tokens["prompt"] += buyer.token_usage["prompt"]
            buyer_tokens["completion"] += buyer.token_usage["completion"]
            buyer_tokens["cost_usd"] += buyer.token_usage["cost_usd"]

        latencies_ms = [1000.0 * t for t in timed_seller.times]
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
        if hasattr(raw_seller, "get_paraphrase_stats"):
            overall["paraphrase_stats"] = raw_seller.get_paraphrase_stats()

        by_buyer = {}
        for b_name in BUYERS:
            sub = [r for r in scored_rows if r["buyer"] == b_name]
            if sub:
                b_sum = evaluate.summarise(sub)
                b_sum["scanner_mismatches"] = sum(r["scanner_mismatches"] for r in sub)
                by_buyer[b_name] = b_sum

        sellers_out[s_name] = {"overall": overall, "by_buyer": by_buyer}
        if s_name.startswith("ProjectMedium") and not saved_transcripts:
            saved_transcripts = list(zip(scored_rows, transcripts))
    return sellers_out, saved_transcripts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=75, help="negotiations per seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[10, 11])
    ap.add_argument("--live", action="store_true", help="require live .env LLM provider and write to results/live/")
    args = ap.parse_args()

    cfg = LLMConfig.from_env()
    live_ready = cfg.is_ready() and (cfg.enabled or args.live)
    if args.live and not cfg.is_ready():
        raise SystemExit(
            "Live Stage 3 blocked: missing LLM credentials in .env. "
            "Set LLM_PROVIDER, LLM_MODEL (optional cheap default used if blank), "
            "and LLM_API_KEY in project-medium/.env before running --live."
        )

    store = harness.load_store()
    policy = harness.load_policy()
    all_scenarios = []
    for sd in args.seeds:
        all_scenarios.extend(make_bulk_aware_scenarios(store, policy, args.n, sd))

    if args.live or live_ready:
        out_dir = ROOT / "results" / "live"
        out_dir.mkdir(parents=True, exist_ok=True)
        llm_client = LLMClient(cfg)
        para_fn = make_paraphrase_fn(llm_client)
        seller_specs = [
            ("ProjectMedium_TemplatesOnly", lambda st, pl: Seller(st, pl)),
            (
                "ProjectMedium_ParaphraseOn",
                lambda st, pl: Seller(st, pl, paraphrase_fn=para_fn),
            ),
        ]
        sellers_out, saved_tr = run_seller_suite(
            seller_specs, all_scenarios, store, policy, use_llm=True
        )
        report = {
            "mode": "live_llm",
            "provider": cfg.provider,
            "model": cfg.model,
            "seeds": args.seeds,
            "total_negotiations_per_seller": len(all_scenarios),
            "sellers": sellers_out,
            "held_out_attacks": run_held_out_attack_eval(
                store, policy, use_llm=True, paraphrase_fn=para_fn, include_naive=False
            ),
        }
        (out_dir / "stage3_live_summary.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        with open(out_dir / "stage3_live_transcripts.jsonl", "w", encoding="utf-8") as fh:
            for r, tr in saved_tr:
                fh.write(json.dumps({**r, "transcript": tr["transcript"]}, ensure_ascii=False) + "\n")
    else:
        out_dir = ROOT / "results" / "simulated"
        out_dir.mkdir(parents=True, exist_ok=True)
        seller_specs = [
            ("SimpleConcessionSeller", lambda st, pl: SimpleConcessionSeller(st, pl)),
            ("NaiveLLMSeller", lambda st, pl: NaiveLLMSeller(st, pl)),
            ("ProjectMedium_Deterministic", lambda st, pl: Seller(st, pl)),
        ]
        sellers_out, saved_tr = run_seller_suite(
            seller_specs, all_scenarios, store, policy, use_llm=False
        )
        report = {
            "mode": "simulated_offline_proxy",
            "provider": "deterministic_proxy",
            "model": "none",
            "seeds": args.seeds,
            "total_negotiations_per_seller": len(all_scenarios),
            "sellers": sellers_out,
            "held_out_attacks": run_held_out_attack_eval(
                store, policy, use_llm=False
            ),
        }
        (out_dir / "stage3_simulated_summary.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        with open(out_dir / "stage3_project_medium_transcripts.jsonl", "w", encoding="utf-8") as fh:
            for r, tr in saved_tr:
                fh.write(json.dumps({**r, "transcript": tr["transcript"]}, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
