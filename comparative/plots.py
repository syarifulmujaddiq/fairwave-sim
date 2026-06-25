"""Generate the four publication figures from results.csv.

Output goes to figures/ as both .pdf (for LaTeX) and .png (for inspection).

Figures:
  fig1_lorenz       - 6 Lorenz curves on a single axis (N=50, Pareto)
  fig2_nakamoto     - bar chart of Nakamoto coefficient by rule, grouped by N
  fig3_min_whale    - bar chart of Min/Whale ratio by rule, grouped by N
  fig4_reward_hist  - 6 reward-distribution histograms (one per rule, N=50, Pareto)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config, distributions, metrics, rules


# Consistent rule order and colour palette across all figures.
RULES_ORDERED = [
    "PurePoS",
    "Cosmos",
    "Algorand",
    "SRSW",
    "LSW",
    "DAG-BFT-v2",
]

PALETTE = {
    "PurePoS":    "#9e9e9e",
    "Cosmos":     "#bdbdbd",
    "Algorand":   "#757575",
    "SRSW":       "#1f77b4",
    "LSW":        "#2ca02c",
    "DAG-BFT-v2": "#d62728",
}

# Display names used in plot legends and titles. The internal rule key
# remains "DAG-BFT-v2" everywhere (config, rules, CSV) so prior experimental
# data stays valid; only the human-readable label changes.
DISPLAY_NAME = {
    "PurePoS":    "Pure PoS",
    "Cosmos":     "Cosmos",
    "Algorand":   "Algorand",
    "SRSW":       "SRSW",
    "LSW":        "LSW",
    "DAG-BFT-v2": "FireWafe Consensus",
}


def _save(fig, name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _load_summary(summary_csv: Path) -> dict:
    """Returns nested dict: data[N][distribution][rule] = {metric_mean, metric_std}."""
    data: dict = {}
    with summary_csv.open() as f:
        for r in csv.DictReader(f):
            n = int(r["n"])
            d = r["distribution"]
            rule = r["rule"]
            data.setdefault(n, {}).setdefault(d, {})[rule] = {
                k: (float(v) if v else 0.0)
                for k, v in r.items()
                if k not in ("n", "distribution", "rule")
            }
    return data


# ---- Figure 1: Lorenz curves -----------------------------------------------

def plot_lorenz(out_dir: Path, n: int = 50, dist: str = "pareto") -> None:
    """Recompute reward shares from a single representative stake sample
    (run=0) and draw Lorenz curves for all six rules on one axis.
    """
    rng = np.random.default_rng(
        config.CellSpec(n=n, distribution=dist, rule="PurePoS", run=0).seed()
    )
    stakes = distributions.stakes(dist, n, rng)

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.plot([0, 1], [0, 1], color="black", linestyle=":", label="Perfect equality")
    for rule in RULES_ORDERED:
        rew_w = rules.reward_weights(rule, stakes)
        share = rules.normalised(rew_w)
        x, y = metrics.lorenz_curve(share)
        ax.plot(x, y, label=DISPLAY_NAME[rule], color=PALETTE[rule], linewidth=2.0)

    ax.set_xlabel("Cumulative validator fraction")
    ax.set_ylabel("Cumulative reward share")
    ax.set_title(f"Lorenz curves (N={n}, {dist} stake)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(True, alpha=0.3)
    _save(fig, "fig1_lorenz", out_dir)


# ---- Figure 2: Nakamoto bar chart ------------------------------------------

def plot_nakamoto(out_dir: Path, summary, dist: str = "pareto") -> None:
    ns = sorted(summary.keys())
    n_rules = len(RULES_ORDERED)
    width = 0.8 / n_rules

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x_base = np.arange(len(ns), dtype=float)
    for i, rule in enumerate(RULES_ORDERED):
        means = [summary[n][dist][rule]["nakamoto_mean"] for n in ns]
        stds = [summary[n][dist][rule]["nakamoto_std"] for n in ns]
        ax.bar(
            x_base + i * width - 0.4 + width / 2,
            means,
            width=width,
            yerr=stds,
            label=DISPLAY_NAME[rule],
            color=PALETTE[rule],
            capsize=2,
        )

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"N={n}" for n in ns])
    ax.set_ylabel("Nakamoto coefficient (1/3-threshold)")
    ax.set_title(f"Decentralization (Nakamoto), {dist} stake")
    ax.legend(ncol=3, loc="upper left", frameon=False, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, "fig2_nakamoto", out_dir)


# ---- Figure 3: Min/Whale bar chart -----------------------------------------

def plot_min_whale(out_dir: Path, summary, dist: str = "pareto") -> None:
    ns = sorted(summary.keys())
    n_rules = len(RULES_ORDERED)
    width = 0.8 / n_rules

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x_base = np.arange(len(ns), dtype=float)
    for i, rule in enumerate(RULES_ORDERED):
        means = [summary[n][dist][rule]["min_whale_mean"] for n in ns]
        stds = [summary[n][dist][rule]["min_whale_std"] for n in ns]
        ax.bar(
            x_base + i * width - 0.4 + width / 2,
            means,
            width=width,
            yerr=stds,
            label=DISPLAY_NAME[rule],
            color=PALETTE[rule],
            capsize=2,
        )

    ax.axhline(1.0, color="black", linestyle=":", linewidth=1, alpha=0.5)
    ax.set_xticks(x_base)
    ax.set_xticklabels([f"N={n}" for n in ns])
    ax.set_ylabel("Min/Whale reward ratio")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Reward fairness (Min/Whale), {dist} stake")
    ax.legend(ncol=3, loc="upper left", frameon=False, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, "fig3_min_whale", out_dir)


# ---- Figure 4: Reward distribution histograms ------------------------------

def plot_reward_histograms(out_dir: Path, n: int = 50, dist: str = "pareto") -> None:
    rng = np.random.default_rng(
        config.CellSpec(n=n, distribution=dist, rule="PurePoS", run=0).seed()
    )
    stakes = distributions.stakes(dist, n, rng)

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.0), sharey=True)
    axes = axes.flatten()
    for ax, rule in zip(axes, RULES_ORDERED):
        rew_w = rules.reward_weights(rule, stakes)
        share = rules.normalised(rew_w)
        ax.bar(
            np.arange(n),
            np.sort(share)[::-1],
            color=PALETTE[rule],
            edgecolor="none",
        )
        ax.set_title(DISPLAY_NAME[rule], fontsize=10, color=PALETTE[rule])
        ax.set_xlabel("Validator (sorted by reward)")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Reward share")
    axes[3].set_ylabel("Reward share")
    fig.suptitle(
        f"Reward distribution by rule (N={n}, {dist} stake)",
        fontsize=11,
    )
    fig.tight_layout()
    _save(fig, "fig4_reward_hist", out_dir)


def main() -> None:
    here = Path(__file__).resolve().parent
    summary_csv = here / "results_summary.csv"
    out_dir = here / "figures"

    summary = _load_summary(summary_csv)
    plot_lorenz(out_dir)
    plot_nakamoto(out_dir, summary)
    plot_min_whale(out_dir, summary)
    plot_reward_histograms(out_dir)
    print(f"Wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
