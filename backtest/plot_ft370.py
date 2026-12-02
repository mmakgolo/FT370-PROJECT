"""Plot FT370 risk-adjusted performance and the uncertainty around the tilt."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


VARIANTS = {
    "wrds-1m": "One-month momentum",
    "wrds-12m": "12-month momentum",
    "wrds-12-2": "Prior 2–12 months",
    "wrds-12m-capped": "12-month, +500% cap",
    "wrds-complete-12m": "12-month, complete inputs",
    "wrds-name-12m": "12-month, issuer-name links",
}


def draw(results, destination):
    section = results["common_window_2008_2024"]
    available = {key: label for key, label in VARIANTS.items() if key in section}
    if not available:
        raise ValueError("The sensitivity chart requires the WRDS backtest results.")
    estimates = [section[key] for key in available]
    y = np.arange(len(estimates))[::-1]
    blue, red, gray = "#1b5e78", "#a94628", "#6e7882"

    figure, (sharpe, active) = plt.subplots(1, 2, figsize=(10.8, 4.9), sharey=True,
                                            gridspec_kw={"width_ratios": [1, 1.15]})
    figure.subplots_adjust(left=0.25, right=0.96, top=0.76, bottom=0.22, wspace=0.16)
    figure.suptitle("FT370 momentum and filing sentiment", x=0.04, y=0.95, ha="left",
                    fontsize=17, fontweight="semibold", color="#172633")
    figure.text(0.04, 0.866, "WRDS CRSP monthly returns  |  January 2008 to December 2024",
                color="#4f5962", fontsize=10)
    for axis in (sharpe, active):
        axis.axvline(0, color=gray, alpha=0.7, linewidth=1, linestyle="--")
        axis.grid(axis="x", color="#e2e7ea")
        axis.set_axisbelow(True)
        for side in ("left", "right", "top"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#a8b1b9")
        axis.tick_params(axis="y", length=0, pad=10)
        axis.tick_params(colors="#334351", labelsize=9)
    sharpe.scatter([v["R_bench"]["excess_sharpe"] for v in estimates], y + 0.12,
                   color=blue, s=32, label="Momentum benchmark")
    sharpe.scatter([v["R_tilt"]["excess_sharpe"] for v in estimates], y - 0.12,
                   color=red, s=32, marker="D", label="Sentiment tilt")
    sharpe.set_yticks(y, [f"{name} ({result['months']})"
                        for name, result in zip(available.values(), estimates)])
    sharpe.set_xlabel("Annualized excess Sharpe", fontsize=10)
    sharpe.set_xlim(-0.42, 0.80)
    sharpe.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncols=2,
                  frameon=False, fontsize=8, handletextpad=0.15, columnspacing=0.8)

    points = np.array([v["active_annualized_mean"] for v in estimates]) * 100
    lo, hi = (np.array([v["active_hac95"] for v in estimates]) * 100).T
    active.errorbar(points, y, xerr=[points - lo, hi - points], fmt="D",
                    color=red, ecolor=gray, capsize=3, markersize=5, linewidth=1.25)
    active.set_xlabel("Annualized tilt minus benchmark (pp)", fontsize=10)
    active.set_xlim(-8, 5.5)
    figure.text(0.04, 0.055, "Observed months appear in parentheses. Intervals are Newey–West 95% intervals."
                " Returns are before costs.", fontsize=8.5, color="#4f5962")
    figure.savefig(destination, dpi=200, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.results.read_text(encoding="utf-8")), args.out)
