"""Stake distributions used by the comparative simulator.

Synthetic families:
  * uniform    - validators evenly spaced on [MIN_STAKE, MAX_STAKE]
  * geometric  - exponential decay (a few large, many small)
  * pareto     - heavy-tail Pareto(alpha=1.5), most realistic for live PoS
  * pareto_raw - unbounded Pareto(1.5) for heterogeneous validator profiles

All generators take an explicit numpy ``Generator`` to keep determinism per
experimental cell.
"""

from __future__ import annotations

import numpy as np

from . import config


def uniform_stakes(n: int, rng: np.random.Generator) -> np.ndarray:
    del rng
    if n <= 0:
        raise ValueError("n must be positive")
    if n == 1:
        return np.array([config.MAX_STAKE], dtype=float)
    stakes = np.linspace(config.MIN_STAKE, config.MAX_STAKE, num=n)
    return stakes


def geometric_stakes(n: int, rng: np.random.Generator) -> np.ndarray:
    del rng
    if n <= 0:
        raise ValueError("n must be positive")
    powers = np.arange(n, dtype=float)
    raw = config.MIN_STAKE * (config.GEOMETRIC_RATIO ** powers)
    stakes = np.minimum(raw, config.MAX_STAKE)
    return stakes


def pareto_stakes(n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        raise ValueError("n must be positive")
    raw = rng.pareto(config.PARETO_ALPHA, size=n) + 1.0
    lo, hi = raw.min(), raw.max()
    if hi <= lo:
        return np.full(n, config.MIN_STAKE, dtype=float)
    span = config.MAX_STAKE - config.MIN_STAKE
    stakes = config.MIN_STAKE + (raw - lo) / (hi - lo) * span
    return stakes


def pareto_raw_stakes(n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        raise ValueError("n must be positive")
    return config.MIN_STAKE + rng.pareto(config.PARETO_ALPHA, size=n) * 8000.0


_DISPATCH = {
    "uniform": uniform_stakes,
    "geometric": geometric_stakes,
    "pareto": pareto_stakes,
    "pareto_raw": pareto_raw_stakes,
}


def stakes(distribution: str, n: int, rng: np.random.Generator) -> np.ndarray:
    fn = _DISPATCH.get(distribution.lower())
    if fn is None:
        raise ValueError(
            f"Unknown distribution {distribution!r}; valid: {list(_DISPATCH)}"
        )
    out = fn(n, rng)
    assert out.shape == (n,)
    assert np.all(out >= config.MIN_STAKE - 1e-6)
    if distribution.lower() != "pareto_raw":
        assert np.all(out <= config.MAX_STAKE + 1e-6)
    return out
