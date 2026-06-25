"""Decentralization and fairness metrics.

Section 4 of COMPARATIVE_SIMULATOR_SPEC.md.

All metrics operate on a 1-D vector of non-negative reward counts, indexed
by validator. Higher index does not imply anything about size; metrics are
invariant under permutation.
"""

from __future__ import annotations

import math

import numpy as np


def _validate(rewards: np.ndarray) -> np.ndarray:
    arr = np.asarray(rewards, dtype=float)
    if arr.ndim != 1:
        raise ValueError("rewards must be 1-D")
    if arr.size == 0:
        raise ValueError("rewards must be non-empty")
    if np.any(arr < -1e-9):
        raise ValueError("rewards must be non-negative")
    return np.maximum(arr, 0.0)


def min_whale_ratio(rewards: np.ndarray, stakes: np.ndarray) -> float:
    """Reward of the smallest-stake validator divided by reward of the
    largest-stake validator.

    Range [0, 1]. Higher is fairer.

    Notes:
      - We anchor on STAKE, not reward, because the "Min/Whale" intuition
        is about the smallest staker getting a fair share relative to the
        biggest staker. Sorting by reward would be circular.
    """
    rewards = _validate(rewards)
    stakes = np.asarray(stakes, dtype=float)
    if stakes.shape != rewards.shape:
        raise ValueError("stakes and rewards must align")
    i_min = int(np.argmin(stakes))
    i_max = int(np.argmax(stakes))
    if rewards[i_max] <= 0:
        return 0.0
    return float(rewards[i_min] / rewards[i_max])


def gini_coefficient(rewards: np.ndarray) -> float:
    """Standard Gini coefficient.

    Range [0, 1]. Lower means more equal.

    Implementation: O(n log n) via sorted-cumsum identity
      G = 1 - 2 * (sum_i (n - i) * x_(i)) / (n * sum_x)  (1-indexed sort)
    which is equivalent to the absolute-difference definition.
    """
    rewards = _validate(rewards)
    n = rewards.size
    total = rewards.sum()
    if total <= 0:
        return 0.0
    sorted_r = np.sort(rewards)
    # 1-indexed cumulative weighting
    idx = np.arange(1, n + 1, dtype=float)
    g = (2.0 * np.sum(idx * sorted_r) / (n * total)) - (n + 1) / n
    # numerical clamp
    return float(max(0.0, min(1.0, g)))


def nakamoto_coefficient(rewards: np.ndarray, threshold: float = 1.0 / 3.0) -> int:
    """Smallest k such that the top-k cumulative reward share >= threshold.

    Standard interpretation:
      - threshold=1/3 => safety threshold for BFT (collusion of 1/3 can break
        liveness)
      - threshold=1/2 => simple majority

    Higher is more decentralized.

    Range [1, n].
    """
    rewards = _validate(rewards)
    total = rewards.sum()
    if total <= 0:
        return rewards.size
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    sorted_desc = np.sort(rewards)[::-1]
    cum = np.cumsum(sorted_desc) / total
    # First index where cum >= threshold (then +1 to convert to count)
    above = np.argmax(cum >= threshold - 1e-12)
    # numpy.argmax on all-False returns 0, guard:
    if cum[above] < threshold - 1e-12:
        return rewards.size
    return int(above + 1)


def hhi(rewards: np.ndarray) -> float:
    """Herfindahl-Hirschman Index = sum of squared shares.

    Range [1/n, 1]. Lower is more decentralized.
    """
    rewards = _validate(rewards)
    total = rewards.sum()
    if total <= 0:
        return 1.0
    shares = rewards / total
    return float(np.sum(shares ** 2))


def lorenz_curve(rewards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (population_fraction, cumulative_share) suitable for plotting.

    Curve passes through (0,0) and (1,1). The closer to the diagonal, the
    more equal the distribution.
    """
    rewards = _validate(rewards)
    n = rewards.size
    sorted_r = np.sort(rewards)
    total = sorted_r.sum() if sorted_r.sum() > 0 else 1.0
    cum_share = np.concatenate([[0.0], np.cumsum(sorted_r) / total])
    pop_frac = np.linspace(0.0, 1.0, n + 1)
    return pop_frac, cum_share


def all_metrics(
    rewards: np.ndarray, stakes: np.ndarray
) -> dict[str, float]:
    """Convenience: compute all four metrics at once."""
    return {
        "min_whale": min_whale_ratio(rewards, stakes),
        "gini": gini_coefficient(rewards),
        "nakamoto": nakamoto_coefficient(rewards),
        "hhi": hhi(rewards),
    }
