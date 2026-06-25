#!/usr/bin/env python3
"""Multi-epoch stake-reinvestment simulation for reproducing paper Table 3.

Each epoch:
  1. Compute per-validator reward shares from the current stake vector.
  2. Distribute rewards proportionally and add to stakes.
  3. Report fairness metrics on the *stake* distribution.

Paper reports metrics after 10,000 epochs of reinvestment under
heterogeneous validator profiles (N=50, Pareto), with the five profile
types defined in ``profiles.py``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import config, metrics, profiles, rules


def run_multiepoch(
    rule: str,
    n: int,
    distribution: str,
    epochs: int,
    seed: int = 0xC0FFEE,
    profile_defs: dict[str, dict[str, float]] | None = None,
    profile_counts: dict[str, int] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)

    stakes, U, L, Rep = profiles.assign_profiles(
        n, distribution, rng,
        profile_counts=profile_counts,
        profile_defs=profile_defs,
    )

    initial_m = metrics.all_metrics(stakes, stakes)
    trajectory = {k: [] for k in ["epoch", "gini", "hhi", "nakamoto", "min_whale"]}

    for epoch in range(epochs + 1):
        if epoch % max(1, epochs // 20) == 0 or epoch == epochs:
            m = metrics.all_metrics(stakes, stakes)
            trajectory["epoch"].append(epoch)
            trajectory["gini"].append(m["gini"])
            trajectory["hhi"].append(m["hhi"])
            trajectory["nakamoto"].append(m["nakamoto"])
            trajectory["min_whale"].append(m["min_whale"])

        if epoch == epochs:
            break

        rew_w = rules.reward_weights_profiled(rule, stakes, U, L, Rep)
        total_w = rew_w.sum()
        if total_w <= 0:
            continue
        reward_share = rew_w / total_w

        total_stake = stakes.sum()
        stakes = stakes + reward_share * total_stake * 0.001

    final_m = metrics.all_metrics(stakes, stakes)
    return {
        "rule": rule,
        "gini_start": initial_m["gini"],
        "hhi_start": initial_m["hhi"],
        "gini": final_m["gini"],
        "hhi": final_m["hhi"],
        "nakamoto": final_m["nakamoto"],
        "min_whale": final_m["min_whale"],
        "trajectory": trajectory,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Multi-epoch stake-reinvestment simulation",
    )
    parser.add_argument("--epochs", type=int, default=10_000,
                        help="Number of epochs (default: 10000)")
    parser.add_argument("--n", type=int, default=50,
                        help="Validator count (default: 50)")
    parser.add_argument("--distribution", default="pareto",
                        help="Stake distribution (default: pareto)")
    parser.add_argument("--seed", type=int, default=0xC0FFEE)
    parser.add_argument("--out", default=None,
                        help="Output CSV for trajectory")
    parser.add_argument("--print", action="store_true", default=True)
    args = parser.parse_args(argv)

    profile_defs = dict(profiles.PROFILE_DEFS)
    rules_list = [r for r in config.RULES]  # wrapped to avoid mutation

    if args.print:
        print(f"\n{'='*72}")
        print(f"  Multi-epoch reinvestment — N={args.n}, {args.distribution}")
        print(f"  {args.epochs} epochs, seed={args.seed:#x}")
        print(f"  Profiles: {profile_defs}")
        print(f"{'='*72}")
        print(f"\n{'Rule':<20} {'Gini':<10} {'HHI':<10} {'Nakamoto':<10} {'Min/W':<10}")
        print("-" * 62)

    trajectories = {}
    for rule in rules_list:
        result = run_multiepoch(
            rule, args.n, args.distribution, args.epochs, args.seed,
            profile_defs=profile_defs,
        )
        if args.print:
            print(f"{rule:<20} {result['gini']:<10.4f} {result['hhi']:<10.4f} "
                  f"{result['nakamoto']:<10d} {result['min_whale']:<10.4f}")
        trajectories[rule] = result["trajectory"]

    # Paper comparison
    if args.print:
        print("-" * 62)
        print(f"\nPaper Table 3 (N=50, Pareto, 10,000 epochs):")
        print(f"  Pure-PoS:    Min/W=0.053   Gini=0.490  Nakamoto=6    HHI=0.0389")
        print(f"  SRSW:        Min/W=0.231   Gini=0.262  Nakamoto=9    HHI=0.0247")
        print(f"  LSW:         Min/W=0.744   Gini=0.052  Nakamoto=15   HHI=0.0202")
        print(f"  FairWave:    Min/W=0.838   Gini=0.140  Nakamoto=14   HHI=0.0214")

    if args.out:
        out_path = Path(args.out)
        with out_path.open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["rule", "epoch", "gini", "hhi", "nakamoto", "min_whale"],
            )
            w.writeheader()
            for rule, traj in trajectories.items():
                for i in range(len(traj["epoch"])):
                    w.writerow({
                        "rule": rule,
                        "epoch": traj["epoch"][i],
                        "gini": traj["gini"][i],
                        "hhi": traj["hhi"][i],
                        "nakamoto": traj["nakamoto"][i],
                        "min_whale": traj["min_whale"][i],
                    })
        print(f"\nWrote trajectory to {out_path}")


if __name__ == "__main__":
    main()
