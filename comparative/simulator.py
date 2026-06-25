"""Main experimental driver.

For each combination of (rule, N, distribution, run):
  1. Generate N validator stakes from the chosen distribution (seeded).
  2. Compute the rule's reward weights w_rew[i] over those stakes.
  3. Treat long-run reward share as w_rew[i] / sum(w_rew) (T->infty limit).
  4. Compute the four decentralization metrics on that reward share.
  5. Append a row to results.csv.

Why the long-run / expected limit instead of Monte-Carlo sampling?

  * The experimental claim ("rule X is more fair than rule Y") is about the
    rule's *intrinsic* reward distribution, not about sampling variance.
  * Sampling variance vanishes as T -> infty (T=100*N already gives <5% std
    on the metrics for N>=10).
  * Std-dev across the 30 runs in our reported tables comes from the *stake
    sample* (different Pareto draws), which is the variance reviewers
    actually care about.

A separate sanity test in test_basic.py verifies multinomial sampling
converges to this expected share, so the long-run model is faithful.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from . import config, distributions, metrics, rules


def run_one_cell(
    rule: str, n: int, distribution: str, run: int
) -> dict[str, float]:
    spec = config.CellSpec(n=n, distribution=distribution, rule=rule, run=run)
    rng = np.random.default_rng(spec.seed())

    stakes = distributions.stakes(distribution, n, rng)
    rew_w = rules.reward_weights(rule, stakes)
    share = rules.normalised(rew_w)
    # Long-run reward = T * share. Metrics are scale-invariant, so we use share
    # directly without multiplying by T.
    m = metrics.all_metrics(share, stakes)
    return {
        "n": n,
        "distribution": distribution,
        "rule": rule,
        "run": run,
        **m,
    }


def run_all(
    out_csv: Path,
    distributions_to_run: Sequence[str] | None = None,
    runs_per_cell: int | None = None,
) -> int:
    """Iterate the (rule, N, distribution, run) sweep.

    Parameters
    ----------
    out_csv               : path of the per-cell CSV.
    distributions_to_run  : override the distribution list. Defaults
                            to ``config.DISTRIBUTIONS`` (synthetic
                            sweep, 1620 cells). Pass
                            ``config.SYNTHETIC_DISTRIBUTIONS +
                            config.REALISTIC_DISTRIBUTIONS`` to
                            include the chain snapshots from
                            Design fix #8.
    runs_per_cell         : override ``config.RUNS_PER_CELL``.
    """
    fieldnames = [
        "n",
        "distribution",
        "rule",
        "run",
        "min_whale",
        "gini",
        "nakamoto",
        "hhi",
    ]
    dists = (
        tuple(distributions_to_run)
        if distributions_to_run is not None
        else config.DISTRIBUTIONS
    )
    runs = runs_per_cell if runs_per_cell is not None else config.RUNS_PER_CELL
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n_cells = 0
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for n in config.VALIDATOR_COUNTS:
            for dist in dists:
                for rule in config.RULES:
                    for run in range(runs):
                        row = run_one_cell(rule, n, dist, run)
                        w.writerow(row)
                        n_cells += 1
    return n_cells


def aggregate(in_csv: Path, out_csv: Path) -> None:
    """Compute mean and std for each (N, distribution, rule)."""
    data: dict[tuple[int, str, str], list[dict]] = {}
    with in_csv.open() as f:
        for row in csv.DictReader(f):
            key = (int(row["n"]), row["distribution"], row["rule"])
            data.setdefault(key, []).append(row)

    fields = ["min_whale", "gini", "nakamoto", "hhi"]
    out = []
    for (n, dist, rule), rows in sorted(data.items()):
        agg = {"n": n, "distribution": dist, "rule": rule}
        for fld in fields:
            vals = np.array([float(r[fld]) for r in rows])
            agg[f"{fld}_mean"] = float(vals.mean())
            agg[f"{fld}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(agg)

    fieldnames = (
        ["n", "distribution", "rule"]
        + [f"{f}_mean" for f in fields]
        + [f"{f}_std" for f in fields]
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="FireWafe Consensus comparative simulator",
    )
    parser.add_argument(
        "--include-realistic",
        action="store_true",
        help=(
            "Also sweep eth-lido / cosmos-hub / solana-mainnet "
            "snapshots (Design fix #8). Default: synthetic only."
        ),
    )
    parser.add_argument(
        "--realistic-only",
        action="store_true",
        help=(
            "Sweep ONLY the realistic chain snapshots. Useful "
            "for the partial run cited in the paper."
        ),
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help=(
            "Runs per cell (override). Default: "
            f"{config.RUNS_PER_CELL}."
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Override output CSV name (default depends on mode).",
    )
    args = parser.parse_args(argv)

    here = Path(__file__).resolve().parent
    if args.realistic_only:
        dists = config.REALISTIC_DISTRIBUTIONS
        out_name = "results_realistic.csv"
        sum_name = "results_realistic_summary.csv"
    elif args.include_realistic:
        dists = (
            config.SYNTHETIC_DISTRIBUTIONS
            + config.REALISTIC_DISTRIBUTIONS
        )
        out_name = "results_full.csv"
        sum_name = "results_full_summary.csv"
    else:
        dists = config.DISTRIBUTIONS
        out_name = "results.csv"
        sum_name = "results_summary.csv"

    raw = here / (args.out or out_name)
    summary = here / sum_name

    n_cells = run_all(raw, distributions_to_run=dists, runs_per_cell=args.runs)
    aggregate(raw, summary)
    print(f"Wrote {n_cells} cells to {raw}")
    print(f"Wrote summary to {summary}")


if __name__ == "__main__":
    main()
