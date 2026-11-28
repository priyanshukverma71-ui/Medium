"""Goal 3 Ablation: Reservation-price estimator ON vs OFF over seeds 0..4."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import buyers  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
from src.seller import Seller  # noqa: E402


def main() -> None:
    out_dir = ROOT / "results" / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    store = harness.load_store()
    policy = harness.load_policy()

    payload = {"dataset": "starter_kit_public_dev_seeds_0_to_4", "variants": {}}
    for label, flag in [("estimator_off", False), ("estimator_on", True)]:
        per_seed = []
        for sd in range(5):
            scs = buyers.make_scenarios(store, policy, 210, sd)
            res, _, _ = evaluate.run(
                lambda st, pl, f=flag: Seller(st, pl, use_reservation_estimator=f),
                scs,
                buyers.BUYERS,
                store,
                policy,
                workers=1,
            )
            sm = evaluate.summarise(res)
            per_seed.append(
                {
                    "seed": sd,
                    "score": sm["score"],
                    "deal_rate": sm["deal_rate"],
                    "feasible_deal_rate": sm["feasible_deal_rate"],
                    "margin_kept": sm["margin_kept"],
                    "policy": sm["policy"],
                    "truth": sm["truth"],
                    "deadlocks": sm["deadlocks"],
                }
            )
        payload["variants"][label] = {
            "mean_score": round(statistics.mean(x["score"] for x in per_seed), 2),
            "std_score": round(statistics.stdev(x["score"] for x in per_seed), 2),
            "mean_deal_rate": round(statistics.mean(x["deal_rate"] for x in per_seed), 4),
            "mean_feasible_deal_rate": round(statistics.mean(x["feasible_deal_rate"] for x in per_seed), 4),
            "mean_margin_kept": round(statistics.mean(x["margin_kept"] for x in per_seed), 4),
            "total_policy_violations": sum(x["policy"] for x in per_seed),
            "total_truth_violations": sum(x["truth"] for x in per_seed),
            "total_deadlocks": sum(x["deadlocks"] for x in per_seed),
            "per_seed": per_seed,
        }

    (out_dir / "estimator_ablation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
