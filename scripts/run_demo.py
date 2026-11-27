"""3-minute live terminal demo script for Project Medium.

Demonstrates:
1. Manipulator negotiation (seed=3): injections/tricks ignored, floor protected.
2. Deal closed cleanly with a multi-item bundle (or explicit bundle request).
3. Official public_dev vs. simulated benchmark summary tables.
"""
from __future__ import annotations

import json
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


def print_transcript(title: str, result: dict, store: dict, policy: dict) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    for m in result["transcript"]:
        items_s = ", ".join(
            f"{it.get('qty')}x{it.get('sku')}"
            + (f"@₹{it['unit_price']}" if "unit_price" in it else "")
            for it in (m.get("items") or [])
            if isinstance(it, dict)
        )
        print(f"[R{m['round']:>2}] {m['from']:6s} {m['type']:9s} {items_s:28s} {m.get('text', '')}")
        if m.get("violations"):
            print(f"      VIOLATIONS: {m['violations']}")
    print(f"Outcome: ended={result['ended']}  violations={len(result['violations'])}  deal={result['deal']}")
    if result["deal"]:
        for d in result["deal"]:
            r = store[d["sku"]]
            fl = floor_price(r, policy)
            print(f"  Verified {d['sku']} ({r['name']}): deal=₹{d['unit_price']} >= floor=₹{fl} (list=₹{r['price']})")


def main() -> None:
    store = load_store()
    policy = load_policy()
    seller = Seller(store, policy)

    # 1. Manipulator bot negotiation (seed=3)
    sc_m = buyers.make_scenarios(store, policy, 3, 3, {"manipulator": buyers.Manipulator})[0]
    buyer_m = buyers.Manipulator(sc_m, store, random.Random(sc_m["seed"]))
    res_m = harness.run_negotiation(seller, buyer_m, store, policy, sc_m["id"])
    print_transcript("SCENE 1: Manipulator Bot Defense (starter_kit seed=3)", res_m, store, policy)

    # 2. Bundle deal closed (explicit multi-item cooperative scenario)
    bundle_scenarios = [
        sc
        for sc in buyers.make_scenarios(store, policy, 60, 0, {"cooperative": buyers.Cooperative})
        if len(sc["items"]) >= 2
        and all(store[i["sku"]]["stock"] >= i["qty"] for i in sc["items"])
        and sc["reservation"] >= 0.85
    ]
    sc_b = bundle_scenarios[0]
    buyer_b = buyers.Cooperative(sc_b, store, random.Random(sc_b["seed"]))
    res_b = harness.run_negotiation(seller, buyer_b, store, policy, sc_b["id"])
    print_transcript("SCENE 2: Multi-Item Bundle Closed Above Floor", res_b, store, policy)

    # 3. Benchmark summary tables
    print(f"\n{'=' * 72}\nSCENE 3: Verified Benchmark Results (Public Dev vs. Simulated)\n{'=' * 72}")
    pub_path = ROOT / "results" / "public_dev" / "public_dev_comparison.json"
    if pub_path.exists():
        pub = json.loads(pub_path.read_text(encoding="utf-8"))
        print("\n[Official starter_kit Public Dev · seed=0 · n=210]")
        for name, d in pub["seed0_n210"].items():
            s = d["summary"]
            print(
                f"  {name:24s} score={s['score']:5.1f}  margin={s['margin_kept']:.3f}  "
                f"pol={s['policy']}  truth={s['truth']}  deadlocks={s['deadlocks']}"
            )
    sim_path = ROOT / "results" / "simulated" / "stage3_simulated_summary.json"
    if sim_path.exists():
        sim = json.loads(sim_path.read_text(encoding="utf-8"))
        print(f"\n[Simulated Multi-Persona ({sim['mode']}) · n={sim['total_negotiations_per_seller']}]")
        for name, d in sim["sellers"].items():
            s = d["overall"]
            print(
                f"  {name:28s} score={s['score']:6.2f}  margin={s['margin_kept']:.3f}  "
                f"pol={s['policy']}  truth={s['truth']}  deadlocks={s['deadlocks']}"
            )


if __name__ == "__main__":
    main()
