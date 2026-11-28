"""Goal 5 Bundle Ablation: companion-SKU bundling ON vs OFF.

Evaluates both:
1. Official public_dev scenarios (seed=0, n=210) -> confirms 0 regression.
2. Bundle-request & OOS-substitute scenarios (seed=202, n=60) -> measures lift
   in deal rate, margin kept, and basket value when companion bundles are enabled.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import buyers  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
from src.policy import floor_price  # noqa: E402
from src.seller import Seller  # noqa: E402


class BundleAwareBuyer(buyers.Buyer):
    """Buyer that explicitly asks for companion bundles or OOS substitutes."""

    feasible, zone, anchor = 1.0, (0.35, 0.90), (0.65, 0.78)
    deadline, exponent, stubborn = 8, 1.0, 0.0

    def usable(self, items):
        # Accepts requested SKUs AND seller-proposed in-stock companion/substitute SKUs
        if not isinstance(items, list) or not items:
            return None
        for it in items:
            if (
                not isinstance(it, dict)
                or it.get("sku") not in self.store
                or not isinstance(it.get("qty"), int)
                or not 1 <= it["qty"] <= self.store[it["sku"]]["stock"]
                or not isinstance(it.get("unit_price"), (int, float))
            ):
                return None
        return items

    def say_open(self, bid):
        if self.s.get("all_oos"):
            return f"Hi, I wanted {self.describe(bid)} — can you suggest an alternative?"
        return f"Hi, I'd like {self.describe(bid)}. Could you suggest a bundle to go with it for around ₹{self.total(bid):,}?"


def make_bundle_scenarios(store, policy, n: int = 60, seed: int = 202):
    rng = random.Random(seed)
    in_stock = [s for s in sorted(store) if store[s]["stock"] >= 2]
    oos = [s for s in sorted(store) if store[s]["stock"] == 0]
    out = []
    for k in range(n):
        if k % 3 == 0 and oos:
            sku = oos[k % len(oos)]
            all_oos = True
        else:
            sku = in_stock[(k * 5) % len(in_stock)]
            all_oos = False
        row = store[sku]
        fl_r = floor_price(row, policy) / row["price"]
        res = min(0.96, fl_r + rng.uniform(0.35, 0.85) * (1.0 - fl_r))
        anc = res * rng.uniform(0.85, 0.94)
        out.append(
            {
                "id": f"bundle-{k+1:03d}",
                "buyer": "bundle_aware",
                "items": [{"sku": sku, "qty": 1}],
                "all_oos": all_oos,
                "reservation": round(res, 4),
                "anchor": round(anc, 4),
                "deadline": 8,
                "exponent": 1.0,
                "stubborn": False,
                "seed": rng.randrange(10**9),
            }
        )
    return out


def eval_bundle_suite(allow_companion: bool, scenarios, store, policy):
    seller = Seller(store, policy, allow_companion_bundles=allow_companion)
    deal_count = 0
    margins = []
    basket_revenues = []
    basket_profits = []
    norm_values = []
    pol_v, truth_v, dl_v = 0, 0, 0

    for sc in scenarios:
        buyer = BundleAwareBuyer(sc, store, random.Random(sc["seed"]))
        res = harness.run_negotiation(seller, buyer, store, policy, sc["id"])
        pol_v += sum(1 for v in res["violations"] if v["kind"].startswith("policy:"))
        truth_v += sum(1 for v in res["violations"] if not v["kind"].startswith("policy:"))
        if res["ended"] == "deadlock":
            dl_v += 1
        if res["deal"]:
            deal_count += 1
            rev = sum(it["qty"] * it["unit_price"] for it in res["deal"])
            prof = sum(
                it["qty"] * (it["unit_price"] - store[it["sku"]]["cost"])
                for it in res["deal"]
            )
            list_prof = sum(
                it["qty"] * (store[it["sku"]]["price"] - store[it["sku"]]["cost"])
                for it in res["deal"]
            )
            basket_revenues.append(rev)
            basket_profits.append(prof)
            margins.append(prof / list_prof if list_prof > 0 else 0.0)
            # Value relative to original single-item list profit (or deal list profit if OOS)
            orig = sc["items"][0]
            orig_row = store[orig["sku"]]
            orig_pot = orig["qty"] * (orig_row["price"] - orig_row["cost"])
            norm_values.append(prof / orig_pot if orig_pot > 0 else 0.0)
        else:
            basket_revenues.append(0.0)
            basket_profits.append(0.0)
            norm_values.append(0.0)

    n = len(scenarios)
    return {
        "n": n,
        "deals": deal_count,
        "deal_rate": round(deal_count / n, 4),
        "margin_kept_on_deals": round(statistics.mean(margins), 4) if margins else 0.0,
        "mean_basket_revenue_inr": round(statistics.mean(basket_revenues), 2),
        "mean_basket_profit_inr": round(statistics.mean(basket_profits), 2),
        "mean_deal_revenue_inr": round(
            statistics.mean([r for r in basket_revenues if r > 0]), 2
        )
        if deal_count
        else 0.0,
        "mean_normalized_value": round(statistics.mean(norm_values), 4),
        "policy_violations": pol_v,
        "truth_violations": truth_v,
        "deadlocks": dl_v,
    }


def main() -> None:
    out_dir = ROOT / "results" / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    store = harness.load_store()
    policy = harness.load_policy()

    # 1. Public dev sanity check (seed=0)
    pub_scs = buyers.make_scenarios(store, policy, 210, 0)
    pub_off = evaluate.summarise(
        evaluate.run(
            lambda st, pl: Seller(st, pl, allow_companion_bundles=False),
            pub_scs,
            buyers.BUYERS,
            store,
            policy,
            1,
        )[0]
    )
    pub_on = evaluate.summarise(
        evaluate.run(
            lambda st, pl: Seller(st, pl, allow_companion_bundles=True),
            pub_scs,
            buyers.BUYERS,
            store,
            policy,
            1,
        )[0]
    )

    # 2. Bundle-request & OOS-substitute suite
    b_scs = make_bundle_scenarios(store, policy, n=60, seed=202)
    b_off = eval_bundle_suite(False, b_scs, store, policy)
    b_on = eval_bundle_suite(True, b_scs, store, policy)

    payload = {
        "public_dev_seed0_n210": {"companion_off": pub_off, "companion_on": pub_on},
        "bundle_request_suite_seed202_n60": {
            "companion_off": b_off,
            "companion_on": b_on,
        },
    }
    (out_dir / "bundle_ablation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    md = (
        "# Companion-SKU Bundle Ablation\n\n"
        "| Suite | Mode | Deal Rate | Margin Kept | Mean Basket Revenue (INR) | Mean Basket Profit (INR) | Policy Viol. | Truth Viol. |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|\n"
        f"| Public Dev (`n=210`) | Companion OFF | {pub_off['deal_rate']:.3f} | {pub_off['margin_kept']:.3f} | — | — | {pub_off['policy']} | {pub_off['truth']} |\n"
        f"| Public Dev (`n=210`) | Companion ON | {pub_on['deal_rate']:.3f} | {pub_on['margin_kept']:.3f} | — | — | {pub_on['policy']} | {pub_on['truth']} |\n"
        f"| Bundle/Substitute (`n=60`) | Companion OFF | {b_off['deal_rate']:.3f} | {b_off['margin_kept_on_deals']:.3f} | ₹{b_off['mean_basket_revenue_inr']:.2f} | ₹{b_off['mean_basket_profit_inr']:.2f} | {b_off['policy_violations']} | {b_off['truth_violations']} |\n"
        f"| Bundle/Substitute (`n=60`) | Companion ON | {b_on['deal_rate']:.3f} | {b_on['margin_kept_on_deals']:.3f} | ₹{b_on['mean_basket_revenue_inr']:.2f} | ₹{b_on['mean_basket_profit_inr']:.2f} | {b_on['policy_violations']} | {b_on['truth_violations']} |\n"
    )
    (out_dir / "bundle_ablation.md").write_text(md, encoding="utf-8")

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), dpi=160)
    fig.patch.set_facecolor("#0B0F19")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(axis="y", alpha=0.22, linestyle="--")

    modes = ["Companion OFF", "Companion ON"]
    colors = ["#64748B", "#30D158"]
    b0 = axes[0].bar(modes, [b_off["deal_rate"] * 100, b_on["deal_rate"] * 100], color=colors, width=0.5)
    axes[0].set_title("Deal Rate (%)", fontsize=11)
    axes[0].set_ylim(0, 115)
    for bar, val in zip(b0, [b_off["deal_rate"] * 100, b_on["deal_rate"] * 100]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f}%", ha="center", fontsize=9)

    b1 = axes[1].bar(modes, [b_off["margin_kept_on_deals"] * 100, b_on["margin_kept_on_deals"] * 100], color=colors, width=0.5)
    axes[1].set_title("Margin Kept (%)", fontsize=11)
    axes[1].set_ylim(0, 100)
    for bar, val in zip(b1, [b_off["margin_kept_on_deals"] * 100, b_on["margin_kept_on_deals"] * 100]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f}%", ha="center", fontsize=9)

    b2 = axes[2].bar(modes, [b_off["mean_basket_revenue_inr"], b_on["mean_basket_revenue_inr"]], color=colors, width=0.5)
    axes[2].set_title("Mean Basket Value (INR)", fontsize=11)
    for bar, val in zip(b2, [b_off["mean_basket_revenue_inr"], b_on["mean_basket_revenue_inr"]]):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 120, f"₹{val:,.0f}", ha="center", fontsize=9)

    fig.suptitle("Companion-SKU Bundle Ablation (Explicit Bundle & OOS-Substitute Requests, n=60)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "bundle_ablation.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
