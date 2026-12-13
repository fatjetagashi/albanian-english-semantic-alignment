"""Regenerate the two report figures from the recorded experiment results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    results = ROOT / "results"
    figures = ROOT / "docs/report/figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    comparison = json.loads((results / "rcsls_comparison.json").read_text())
    intervals = comparison["final_test"]["paired_bootstrap"]["metrics"]
    figure, axis = plt.subplots(figsize=(3.55, 1.9), layout="constrained")
    for row, measure in enumerate(intervals.values()):
        gain = measure["gain"] * 100
        axis.errorbar(
            gain, 2 - row,
            xerr=[[gain - 100 * measure["lower"]], [100 * measure["upper"] - gain]],
            fmt="o", color="#175877", capsize=3, elinewidth=1.6,
        )
    axis.axvline(0, ls="--", color="#555", lw=0.8)
    axis.set(
        yticks=[2, 1, 0], yticklabels=["Hit@1", "Hit@5", "MRR"],
        xlabel="RCSLS gain (percentage points)",
        ylim=(-0.55, 2.55), xlim=(-1.4, 5),
    )
    axis.grid(axis="x", alpha=0.2)
    figure.savefig(figures / "paired_gains.png", dpi=300)
    plt.close(figure)

    study = json.loads((results / "training_size_comparison.json").read_text())
    figure, axis = plt.subplots(figsize=(3.55, 2.3), layout="constrained")
    for metric, label, color, marker in (
        ("precision_at_1", "Hit@1", "#1b4965", "o"),
        ("precision_at_5", "Hit@5", "#a94c21", "s"),
        ("mean_reciprocal_rank", "MRR", "#4f7254", "^"),
    ):
        axis.plot(
            [row["training_pairs"] for row in study["results"]],
            [row[metric] * 100 for row in study["results"]],
            color=color, marker=marker, label=label, lw=1.6, ms=4,
        )
    axis.set(
        xticks=[1000, 3000, 5000, 6838],
        xticklabels=["1,000", "3,000", "5,000", "6,838"],
        xlabel="Bilingual training pairs", ylabel="Score (%)", ylim=(20, 68),
    )
    axis.grid(axis="y", alpha=0.2)
    axis.legend(loc="upper left", ncol=3, fontsize=7, frameon=False)
    figure.savefig(figures / "training_size_comparison.png", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
