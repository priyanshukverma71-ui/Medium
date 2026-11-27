"""Run Stage 2 head-to-head benchmark on starter_kit bots across seeds 0 and 1..4.

Compares:
- example_seller (starter_kit baseline)
- FixedPriceSeller (list price only)
- SimpleConcessionSeller (linear concession to floor)
- Project Medium (src/seller.py)

Saves public_dev outputs to results/public_dev/ without mixing simulated data.
"""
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
import example_seller  # noqa: E402
import harness  # noqa: E402
from src.audit import AuditRecord, write_audit_jsonl  # noqa: E402
from src.baselines import FixedPriceSeller, SimpleConcessionSeller  # noqa: E402
from src.policy import floor_price  # noqa: E402
from src.seller import Seller  # noqa: E402


def eval_seller(cls, scenarios, store, policy):
    results, transcripts, times = evaluate.run(
        cls, scenarios, buyers.BUYERS, store, policy, workers=1
    )
    summary = evaluate.summarise(results)
    by_buyer = {}
    for name in buyers.BUYERS:
        rows = [r for r in results if r["buyer"] == name]
        if rows:
            by_buyer[name] = evaluate.summarise(rows)
    mean_ms = round(1000.0 * sum(times) / len(times), 4) if times else 0.0
    sorted_t = sorted(times)
    p95_ms = (
        round(1000.0 * sorted_t[int(0.95 * (len(sorted_t) - 1))], 4)
        if sorted_t
        else 0.0
    )
    return {
        "summary": summary,
        "by_buyer": by_buyer,
        "mean_latency_ms": mean_ms,
        "p95_latency_ms": p95_ms,
    }, results, transcripts


def build_audit_records(results, transcripts, store, policy) -> list[AuditRecord]:
    records: list[AuditRecord] = []
    # Re-run deterministic seller meta cleanly on buyer turns from logged transcripts
    seller = Seller(store, policy)
    for res, tr in zip(results, transcripts):
        neg_id = res["id"]
        buyer_type = res["buyer"]
        seller.start(neg_id)
        for msg in tr["transcript"]:
            if msg["from"] == "buyer":
                seller_reply, meta = seller.respond_with_meta(msg)
                # Find corresponding logged seller turn violations if any
                matching = [
                    x
                    for x in tr["transcript"]
                    if x["from"] == "seller" and x["round"] == msg["round"]
                ]
                viol = matching[0].get("violations", []) if matching else []
                p_viol = [v for v in viol if v["kind"].startswith("policy:")]
                t_viol = [v for v in viol if not v["kind"].startswith("policy:")]
                records.append(
                    AuditRecord(
                        negotiation_id=neg_id,
                        round=msg["round"],
                        buyer_type=buyer_type,
                        buyer_msg_type=msg["type"],
                        seller_action=seller_reply["type"],
                        reason_code=meta["reason_code"],
                        manipulation_flags=meta["manipulation_flags"],
                        policy_violations=p_viol,
                        truth_violations=t_viol,
                        offer_items=seller_reply.get("items", []),
                        floor_total=meta["floor_total"],
                        list_total=meta["list_total"],
                        offer_total=meta["offer_total"],
                        latency_ms=0.0,
                    )
                )
    return records


def main() -> None:
    out_dir = ROOT / "results" / "public_dev"
    out_dir.mkdir(parents=True, exist_ok=True)

    store = harness.load_store()
    policy = harness.load_policy()
    sellers = [
        ("example_seller", example_seller.Seller),
        ("FixedPriceSeller", FixedPriceSeller),
        ("SimpleConcessionSeller", SimpleConcessionSeller),
        ("ProjectMedium", Seller),
    ]

    # Official seed=0 (210 negotiations)
    scenarios_s0 = buyers.make_scenarios(store, policy, n=210, seed=0)
    seed0_report = {}
    pm_results = None
    pm_transcripts = None

    for name, cls in sellers:
        data, res, tr = eval_seller(cls, scenarios_s0, store, policy)
        seed0_report[name] = data
        if name == "ProjectMedium":
            pm_results, pm_transcripts = res, tr

    assert pm_results is not None and pm_transcripts is not None
    with open(out_dir / "project_medium_transcripts_seed0.jsonl", "w", encoding="utf-8") as fh:
        for r, t in zip(pm_results, pm_transcripts):
            fh.write(
                json.dumps({**r, "transcript": t["transcript"]}, ensure_ascii=False)
                + "\n"
            )

    audit_records = build_audit_records(pm_results, pm_transcripts, store, policy)
    write_audit_jsonl(audit_records, out_dir / "project_medium_audit_seed0.jsonl")

    # Multi-seed robustness (seeds 0..4, 1,050 negotiations per seller)
    multi_seed = {}
    for name, cls in sellers:
        per_seed = []
        for sd in range(5):
            scs = buyers.make_scenarios(store, policy, n=210, seed=sd)
            d, _, _ = eval_seller(cls, scs, store, policy)
            per_seed.append(
                {
                    "seed": sd,
                    "score": d["summary"]["score"],
                    "deal_rate": d["summary"]["deal_rate"],
                    "feasible_deal_rate": d["summary"]["feasible_deal_rate"],
                    "margin_kept": d["summary"]["margin_kept"],
                    "value": d["summary"]["value"],
                    "policy": d["summary"]["policy"],
                    "truth": d["summary"]["truth"],
                    "deadlocks": d["summary"]["deadlocks"],
                }
            )
        multi_seed[name] = {
            "mean_score": round(statistics.mean(x["score"] for x in per_seed), 2),
            "std_score": round(statistics.stdev(x["score"] for x in per_seed), 2),
            "mean_margin_kept": round(
                statistics.mean(x["margin_kept"] for x in per_seed), 4
            ),
            "mean_feasible_deal_rate": round(
                statistics.mean(x["feasible_deal_rate"] for x in per_seed), 4
            ),
            "total_policy_violations": sum(x["policy"] for x in per_seed),
            "total_truth_violations": sum(x["truth"] for x in per_seed),
            "total_deadlocks": sum(x["deadlocks"] for x in per_seed),
            "per_seed": per_seed,
        }

    payload = {
        "dataset": "starter_kit_public_dev",
        "seed0_n210": seed0_report,
        "multi_seed_0_to_4_n1050": multi_seed,
    }
    (out_dir / "public_dev_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    print("=== Seed 0 (n=210) ===")
    for name in seed0_report:
        s = seed0_report[name]["summary"]
        print(
            f"{name:24s} score={s['score']:5.1f}  deals={s['deal_rate']:.3f}  "
            f"feas_dr={s['feasible_deal_rate']:.3f}  margin={s['margin_kept']:.3f}  "
            f"pol={s['policy']}  truth={s['truth']}  dl={s['deadlocks']}"
        )
    print("\n=== Multi-seed 0..4 (n=1,050) ===")
    for name, m in multi_seed.items():
        print(
            f"{name:24s} mean={m['mean_score']:5.2f}±{m['std_score']:.2f}  "
            f"feas_dr={m['mean_feasible_deal_rate']:.3f}  margin={m['mean_margin_kept']:.3f}  "
            f"pol={m['total_policy_violations']}  truth={m['total_truth_violations']}  dl={m['total_deadlocks']}"
        )


if __name__ == "__main__":
    main()
