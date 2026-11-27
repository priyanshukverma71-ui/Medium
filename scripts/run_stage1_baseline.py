"""Run Stage 1 official starter_kit evaluation and record outputs in results/dev_baseline/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import buyers  # noqa: E402
import evaluate  # noqa: E402
import example_seller  # noqa: E402
import harness  # noqa: E402
from src.seller import Seller  # noqa: E402


def main() -> None:
    out_dir = ROOT / "results" / "dev_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    store = harness.load_store()
    policy = harness.load_policy()
    scenarios = buyers.make_scenarios(store, policy, n=210, seed=0)

    report = {}
    for label, cls, log_name in [
        ("example_seller", example_seller.Seller, "example_seller_transcripts.jsonl"),
        ("project_medium_stage1", Seller, "stage1_seller_transcripts.jsonl"),
    ]:
        results, transcripts, times = evaluate.run(
            cls, scenarios, buyers.BUYERS, store, policy, workers=1
        )
        summary = evaluate.summarise(results)
        by_buyer = {}
        for name in buyers.BUYERS:
            rows = [r for r in results if r["buyer"] == name]
            if rows:
                by_buyer[name] = evaluate.summarise(rows)
        report[label] = {
            "summary": summary,
            "by_buyer": by_buyer,
            "mean_latency_ms": round(1000.0 * sum(times) / len(times), 4) if times else 0.0,
        }
        with open(out_dir / log_name, "w", encoding="utf-8") as fh:
            for r, t in zip(results, transcripts):
                fh.write(json.dumps({**r, "transcript": t["transcript"]}, ensure_ascii=False) + "\n")

    (out_dir / "stage1_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
