"""Heterogeneous validator profiles for the comparative simulator.

Matches the five profile types described in the FairWave paper (Section 5–6):
  whale-good  – high stake, excellent uptime / reputation / latency
  whale-bad   – high stake, degraded uptime / reputation / latency
  medium-good – medium stake, above-average quality
  small-good  – low stake, excellent uptime / reputation / latency
  small-bad   – low stake, degraded uptime / reputation / latency

U, L, Rep are in [0, 1].  stake_mult defines the nominal stake multiplier
applied to MAX_STAKE during profile assignment.
"""

from __future__ import annotations

import numpy as np

from . import config

# -------- Profile definitions ------------------------------------------------

PROFILE_DEFS: dict[str, dict[str, float]] = {
    "whale-good":    {"stake_mult": 0.95, "U": 0.92, "L": 0.92, "Rep": 0.92},
    "whale-bad":     {"stake_mult": 0.90, "U": 0.10, "L": 0.10, "Rep": 0.10},
    "medium-good":   {"stake_mult": 0.50, "U": 0.45, "L": 0.45, "Rep": 0.45},
    "small-good":    {"stake_mult": 0.12, "U": 1.00, "L": 1.00, "Rep": 1.00},
    "small-bad":     {"stake_mult": 0.10, "U": 0.90, "L": 0.90, "Rep": 0.90},
}

# Number of validators assigned to each profile (total must equal n).
# For n=50, this gives 3 whale-good + 3 whale-bad + 14 medium-good +
# 15 small-good + 15 small-bad = 50.
PROFILE_COUNTS: dict[int, dict[str, int]] = {
    10: {"whale-good": 1, "whale-bad": 1, "medium-good": 2,
         "small-good": 3, "small-bad": 3},
    50: {"whale-good": 3, "whale-bad": 3, "medium-good": 14,
         "small-good": 15, "small-bad": 15},
    100: {"whale-good": 5, "whale-bad": 5, "medium-good": 30,
          "small-good": 30, "small-bad": 30},
}


def assign_profiles(
    n: int,
    distribution: str,
    rng: np.random.Generator,
    profile_counts: dict[str, int] | None = None,
    profile_defs: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate stakes, U, L, Rep vectors for n validators with profiles.

    Stakes are drawn from the given distribution, then each validator is
    assigned a profile based on its stake quantile so that ``whale-*``
    profiles occupy the highest stakes and ``small-*`` the lowest.

    Parameters
    ----------
    n :
        Number of validators.
    distribution :
        Stake distribution name (``pareto``, ``pareto_raw``, ...).
    rng :
        Seeded numpy Generator.
    profile_counts :
        Per-profile counts dict; defaults to ``PROFILE_COUNTS[n]``.
    profile_defs :
        Per-profile parameter dict; defaults to ``PROFILE_DEFS``.

    Returns
    -------
    stakes :
        Float array, length n.
    U :
        Float array [0,1], length n.
    L :
        Float array [0,1], length n.
    Rep :
        Float array [0,1], length n.
    """
    from . import distributions  # late import to avoid circular

    if profile_counts is None:
        profile_counts = PROFILE_COUNTS.get(n)
        if profile_counts is None:
            raise ValueError(f"No default profile_counts for n={n}; "
                             f"provide explicit ``profile_counts``.")
    if profile_defs is None:
        profile_defs = PROFILE_DEFS

    assert sum(profile_counts.values()) == n, \
        f"profile_counts sum {sum(profile_counts.values())} != n {n}"

    stakes = distributions.stakes(distribution, n, rng)
    order = np.argsort(stakes)

    ordered_profiles = sorted(
        profile_defs.keys(),
        key=lambda k: profile_defs[k]["stake_mult"],
    )

    U_arr = np.empty(n, dtype=float)
    L_arr = np.empty(n, dtype=float)
    Rep_arr = np.empty(n, dtype=float)
    out_stakes = np.empty(n, dtype=float)

    cursor = 0
    for profile_name in ordered_profiles:
        count = profile_counts.get(profile_name, 0)
        if count == 0:
            continue
        idx_sorted = slice(cursor, cursor + count)
        orig_idx = order[idx_sorted]
        U_arr[orig_idx] = profile_defs[profile_name]["U"]
        L_arr[orig_idx] = profile_defs[profile_name]["L"]
        Rep_arr[orig_idx] = profile_defs[profile_name]["Rep"]
        out_stakes[orig_idx] = stakes[orig_idx]
        cursor += count

    return out_stakes, U_arr, L_arr, Rep_arr
