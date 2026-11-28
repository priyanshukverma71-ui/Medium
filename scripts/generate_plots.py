"""Generate comparison charts for results/public_dev/ and results/simulated/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent


def plot_public_dev() -> None:
    data_path = ROOT / "results" / "public_dev" / "public_dev_comparison.json"
    if not data_path.exists():
        return
    data = json.loads(data_path.read_text(encoding="utf-8"))
    s0 = data["seed0_n210"]

    sellers = ["FixedPriceSeller", "example_seller", "SimpleConcessionSeller", "ProjectMedium"]
    labels = ["Fixed\nPrice", "Starter\nBaseline", "Simple\nLinear", "Project\nMedium"]
    scores = [s0[k]["summary"]["score"] for k in sellers]
    margins = [100.0 * s0[k]["summary"]["margin_kept"] for k in sellers]
    deadlocks = [s0[k]["summary"]["deadlocks"] for k in sellers]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=160)
    fig.patch.set_facecolor("#0B0F19")
    colors = ["#64748B", "#60A5FA", "#38BDF8", "#30D158"]

    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(axis="y", alpha=0.22, linestyle="--")

    bars0 = axes[0].bar(labels, scores, color=colors, width=0.58)
    axes[0].set_title("Official Score (seed=0, n=210)", fontsize=11, pad=10)
    axes[0].set_ylabel("Score")
    axes[0].axhline(0, color="#475569", linewidth=0.8)
    for b, v in zip(bars0, scores):
        axes[0].text(b.get_x() + b.get_width() / 2, v + (1.4 if v >= 0 else -3.8), f"{v:.1f}", ha="center", fontsize=9)

    bars1 = axes[1].bar(labels, margins, color=colors, width=0.58)
    axes[1].set_title("Mean Margin Kept on Deals (%)", fontsize=11, pad=10)
    axes[1].set_ylim(0, 90)
    for b, v in zip(bars1, margins):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

    bars2 = axes[2].bar(labels, deadlocks, color=["#FF453A", "#FF9F0A", "#FF9F0A", "#30D158"], width=0.58)
    axes[2].set_title("Deadlocks (lower is better)", fontsize=11, pad=10)
    for b, v in zip(bars2, deadlocks):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v}", ha="center", fontsize=9)

    fig.suptitle("Project Medium — Official Starter Kit Public Dev Benchmark", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout()
    out_path = ROOT / "results" / "public_dev" / "public_dev_comparison.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_simulated() -> None:
    data_path = ROOT / "results" / "simulated" / "stage3_simulated_summary.json"
    if not data_path.exists():
        return
    data = json.loads(data_path.read_text(encoding="utf-8"))
    sellers = data["sellers"]
    pm_by = sellers["ProjectMedium_Deterministic"]["by_buyer"]
    sc_by = sellers["SimpleConcessionSeller"]["by_buyer"]

    personas = list(pm_by.keys())
    short_names = ["Coop", "HardBarg", "Manip", "Bulk", "FloorExt"]
    pm_scores = [pm_by[p]["score"] for p in personas]
    sc_scores = [sc_by[p]["score"] for p in personas]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor("#0B0F19")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(axis="y", alpha=0.22, linestyle="--")

    x = list(range(len(personas)))
    w = 0.36
    axes[0].bar([i - w / 2 for i in x], sc_scores, width=w, label="SimpleConcessionSeller", color="#38BDF8")
    axes[0].bar([i + w / 2 for i in x], pm_scores, width=w, label="Project Medium", color="#30D158")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names)
    axes[0].set_title(f"5-Persona Benchmark ({data['mode']}, n=150)", fontsize=10.5)
    axes[0].set_ylabel("Score")
    axes[0].legend(frameon=False, fontsize=8.5)

    ho = data["held_out_attacks"]
    ho_names = ["NaiveLLMSeller", "ProjectMedium"]
    ho_scores = [ho[k]["score"] for k in ho_names]
    ho_pol = [ho[k]["policy"] for k in ho_names]
    bars = axes[1].bar(ho_names, ho_scores, color=["#FF453A", "#30D158"], width=0.5)
    axes[1].axhline(0, color="#475569", linewidth=0.8)
    axes[1].set_title("Held-Out Paraphrased Attacks (n=24)", fontsize=10.5)
    for b, sc_v, pol_v in zip(bars, ho_scores, ho_pol):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            sc_v + (5 if sc_v >= 0 else -18),
            f"Score {sc_v:.1f}\n({pol_v} policy viol.)",
            ha="center",
            fontsize=8.5,
        )

    fig.suptitle("Project Medium — Simulated Multi-Persona & Held-Out Robustness", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout()
    out_path = ROOT / "results" / "simulated" / "simulated_comparison.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_estimator_ablation() -> None:
    data_path = ROOT / "results" / "ablations" / "estimator_ablation.json"
    if not data_path.exists():
        return
    data = json.loads(data_path.read_text(encoding="utf-8"))
    v = data["variants"]
    off, on = v["estimator_off"], v["estimator_on"]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.0), dpi=160)
    fig.patch.set_facecolor("#0B0F19")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(axis="y", alpha=0.22, linestyle="--")

    labels = ["Estimator OFF", "Estimator ON"]
    colors = ["#60A5FA", "#30D158"]

    for ax, title, vals, fmt in [
        (axes[0], "Mean Score (seeds 0..4)", [off["mean_score"], on["mean_score"]], "{:.2f}"),
        (axes[1], "Feasible Deal Rate (%)", [off["mean_feasible_deal_rate"] * 100, on["mean_feasible_deal_rate"] * 100], "{:.2f}%"),
        (axes[2], "Margin Kept (%)", [off["mean_margin_kept"] * 100, on["mean_margin_kept"] * 100], "{:.2f}%"),
    ]:
        bars = ax.bar(labels, vals, color=colors, width=0.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(vals) * 1.18)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + max(vals) * 0.025, fmt.format(val), ha="center", fontsize=9)

    fig.suptitle("Reservation Estimator Ablation (1,050 Negotiations across Seeds 0..4)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "ablations" / "estimator_ablation.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    plot_public_dev()
    plot_simulated()
    plot_estimator_ablation()
    print("Generated plots in results/public_dev/, results/simulated/, and results/ablations/.")


if __name__ == "__main__":
    main()
