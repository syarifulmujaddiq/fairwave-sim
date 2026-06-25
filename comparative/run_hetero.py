#!/usr/bin/env python3
"""Run comparative simulator with heterogeneous validator profiles.

Reports fairness metrics in the format of paper Table 3 (N=50, Pareto).
"""

from __future__ import annotations

import argparse
import csv
import zlib
from pathlib import Path

import numpy as np

from . import config, metrics, profiles, rules


def _stable_hash(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & 0x7FFFFFFF


def run_hetero_cell(
    rule: str,
    n: int,
    distribution: str,
    run: int,
    profile_counts: dict[str, int] | None = None,
    profile_defs: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Run one cell with heterogeneous validator profiles."""
    rng = np.random.default_rng(0xC0FFEE ^ (run * 31) ^ _stable_hash(rule))

    stakes, U, L, Rep = profiles.assign_profiles(
        n, distribution, rng,
        profile_counts=profile_counts,
        profile_defs=profile_defs,
    )

    rew_w = rules.reward_weights_profiled(rule, stakes, U, L, Rep)
    sel_w = rules.selection_weights_profiled(rule, stakes, U, L, Rep)

    # For the comparative table, use the REWARD share (long-run expected).
    share = rules.normalised(rew_w)
    m = metrics.all_metrics(share, stakes)

    # Also compute on selection share for diagnostic purposes.
    sel_share = rules.normalised(sel_w)
    sel_m = metrics.all_metrics(sel_share, stakes)

    return {
        "n": n,
        "distribution": distribution,
        "rule": rule,
        "run": run,
        "min_whale": m["min_whale"],
        "gini": m["gini"],
        "nakamoto": m["nakamoto"],
        "hhi": m["hhi"],
        "sel_gini": sel_m["gini"],
        "sel_nakamoto": sel_m["nakamoto"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Heterogeneous-profile comparative simulator",
    )
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--n", type=int, default=50,
                        help="Validator count (default: 50)")
    parser.add_argument("--distribution", default="pareto",
                        help="Stake distribution (default: pareto)")
    parser.add_argument("--out", default=None,
                        help="Output CSV path")
    parser.add_argument("--print", action="store_true", default=True,
                        help="Print summary to stdout")
    args = parser.parse_args(argv)

    profile_defs = dict(profiles.PROFILE_DEFS)

    results = []
    rules_list = list(config.RULES)
    for run in range(args.runs):
        for rule in rules_list:
            row = run_hetero_cell(
                rule, args.n, args.distribution, run,
                profile_defs=profile_defs,
            )
            results.append(row)

    # Aggregate
    fields = ["min_whale", "gini", "nakamoto", "hhi"]
    aggregated = {}
    for row in results:
        key = row["rule"]
        aggregated.setdefault(key, []).append(row)

    if args.print:
        print(f"\n{'='*72}")
        print(f"  Heterogeneous profiles — N={args.n}, {args.distribution}")
        print(f"  {args.runs} runs per rule")
        print(f"  Profiles: {profile_defs}")
        print(f"{'='*72}")
        print(f"{'Rule':<20} {'Min/W':<10} {'Gini':<10} {'Nakamoto':<10} {'HHI':<10}")
        print("-" * 62)
        for rule in rules_list:
            rows = aggregated.get(rule, [])
            if not rows:
                continue
            vals = {f: np.array([r[f] for r in rows]) for f in fields}
            mean_str = " ".join(
                f"{vals[f].mean():<10.4f}" for f in fields
            )
            std_str = " ".join(
                f"({vals[f].std(ddof=1):<7.4f})" for f in fields
            )
            print(f"{rule:<20} {mean_str}")
            print(f"{'':20} {std_str}")
        print("-" * 62)
        # Paper comparison
        print(f"\nPaper Table 3 (N=50, Pareto, 10,000 epochs, seed=142, pareto_raw):")
        print(f"  Pure-PoS:   Min/W=0.053  Gini=0.490  Nakamoto=6    HHI=0.0389")
        print(f"  SRSW:       Min/W=0.231  Gini=0.262  Nakamoto=9    HHI=0.0247")
        print(f"  LSW:        Min/W=0.744  Gini=0.052  Nakamoto=15   HHI=0.0202")
        print(f"  FairWave:   Min/W=0.838  Gini=0.140  Nakamoto=14   HHI=0.0214")

    # Write CSV
    if args.out:
        out_path = Path(args.out)
        fieldnames = [
            "n", "distribution", "rule", "run",
            "min_whale", "gini", "nakamoto", "hhi",
            "sel_gini", "sel_nakamoto",
        ]
        with out_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(results)
        print(f"\nWrote {len(results)} rows to {out_path}")


if __name__ == "__main__":
    main()
