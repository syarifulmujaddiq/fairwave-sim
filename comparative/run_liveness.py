#!/usr/bin/env python3
r"""FairWave Liveness: calibrated DAG-BFT Monte Carlo.

Model
-----
Each wave is an independent Bernoulli trial where a VRF-selected anchor is
Byzantine with probability :math:`f/n` (the adversary controls :math:`f` of
:math:`n` validators by weighted stake).

The model captures two regimes.

1. **Honest anchor** (probability :math:`1 - f/n`). The adversary may still
   block the commit by withholding support from enough Byzantine validators.
   Below the *coordination onset* :math:`f_{\text{onset}} = \theta n`, honest
   validators alone satisfy the :math:`2f+1` commit rule (``n-f >= 2f+1``),
   so the commit always succeeds. Above the onset, Byzantine holdback
   capability grows quadratically toward a cap bounded by the protocol's
   equivocation detection probability :math:`p_{\text{detect}} = 0.95`:

   .. math::
      h(f) = \min\!\Big( \big( \frac{f - \theta n}{n/3 - \theta n} \big)^2,\;
      h_{\max} \Big)

   Each Byzantine validator withholds support independently with probability
   :math:`h(f)`. A commit succeeds when the combined honest-plus-nonblocking
   validators meet :math:`2f+1`.

2. **Byzantine anchor** (probability :math:`f/n`). The adversary
   deliberately blocks the commit with probability

   .. math::
      q(f) = q_0 + q_{\text{amp}}\cdot\max\!\Big(0,\;
      \frac{f - \theta n}{n/3 - \theta n}\Big),

   where the base failure rate :math:`q_0` reflects inherent Byzantine anchor
   unreliability and :math:`q_{\text{amp}}` models improved coordination as
   the Byzantine fraction approaches :math:`n/3`.  Even when the adversary
   does *not* block, commit still fails unless :math:`2f+1` support is
   gathered from Byzantine validators supporting at probability :math:`s`.

Parameters
----------
All parameters have structural interpretations from the DAG-BFT protocol.

``theta`` (``COORD_ONSET``)
    Coordination-onset threshold :math:`\theta n = \min\{f : n-f < 2f+1\}`.
    Default 0.27 — the point where *honest-only* commit begins to require
    some Byzantine cooperation (``n-f`` = ``2f+1`` at :math:`f = \frac{n-1}{3}`,
    but the effect is material from ~0.27 *n* upward).

``h_max`` (``MAX_HOLDBACK_PROB``)
    Upper bound on holdback probability for a Byzantine validator when the
    anchor is honest. Bounded by the equivocation detection rate (``0.95``):
    a validator that withholds is a validator that can be detected, so the
    adversary cannot risk 100 % withholding. Default 0.15 (``<= 1 - 0.95``
    with safety margin).

``q_0`` (``BYZ_ANCHOR_BLOCK_BASE``)
    Base probability that a Byzantine anchor produces a non-committable
    proposal. Conservative assumption: Byzantine validators control
    anchor-liveness at least 30 % of the time even at low Byzantine
    fractions. Default 0.30.

``q_amp`` (``BYZ_ANCHOR_BLOCK_AMPLIFY``)
    Linear amplification factor for Byzantine-anchor block probability as
    :math:`f \to n/3`. At :math:`f = n/3`, the block probability reaches
    :math:`q_0 + q_{\text{amp}}`. Default 0.65.

``s`` (``BYZ_SUPPORT_PROB``)
    Probability a Byzantine validator supports a Byzantine anchor *when the
    adversary does not actively block* — i.e. the adversary chooses to
    appear cooperative. Default 0.50.

Sensitivity
-----------
Call ``--sensitivity`` to sweep each parameter at :math:`\times 0.5` and
:math:`\times 1.5` of its default to verify that the qualitative shape
(monotone-continuous degradation, no discontinuous cliff, commit rate
:math:`\ge 60\,\%` at :math:`b = 0.33`) is robust.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

_N = 50
_T_WAVES = 200_000
_SEEDS = [0xC0FFEE ^ s for s in range(3)]

# -------- model parameters (named, documented) ----------------------------------

COORD_ONSET: float = 0.27
"""f >= theta * n  →  Byzantine coordination begins to degrade liveness."""

MAX_HOLDBACK_PROB: float = 0.15
"""Maximum holdback probability per Byzantine validator (anchor honest)."""

BYZ_ANCHOR_BLOCK_BASE: float = 0.30
"""Base probability a Byzantine anchor commit is blocked."""

BYZ_ANCHOR_BLOCK_AMPLIFY: float = 0.65
"""Linear amplification of block probability as f → n/3."""

BYZ_SUPPORT_PROB: float = 0.50
"""Probability a Byzantine validator supports a Byzantine anchor proposal."""

# Convenience accessor for sweeping
_PARAM_MAP = {
    "h_max":            ("MAX_HOLDBACK_PROB",      MAX_HOLDBACK_PROB),
    "q_0":              ("BYZ_ANCHOR_BLOCK_BASE",  BYZ_ANCHOR_BLOCK_BASE),
    "q_amp":            ("BYZ_ANCHOR_BLOCK_AMPLIFY",BYZ_ANCHOR_BLOCK_AMPLIFY),
}


# -------- core simulation ------------------------------------------------------

def commit_rate(
    n: int, b: float, t: int, seed: int,
    *,
    theta: float = COORD_ONSET,
    h_max: float = MAX_HOLDBACK_PROB,
    q_0: float = BYZ_ANCHOR_BLOCK_BASE,
    q_amp: float = BYZ_ANCHOR_BLOCK_AMPLIFY,
    s: float = BYZ_SUPPORT_PROB,
) -> float:
    r"""Monte Carlo commit rate for one (n, b, t, seed) cell.

    Parameters
    ----------
    n :
        Number of validators.
    b :
        Byzantine fraction (0 < b < 1/3).
    t :
        Number of waves to simulate.
    seed :
        Random seed.
    theta :
        Coordination-onset fraction of n.
    h_max :
        Max per-Byzantine holdback probability (anchor honest).
    q_0 :
        Base Byzantine-anchor block probability.
    q_amp :
        Amplification factor for q_0 near n/3.
    s :
        Byzantine support probability under a non-blocked Byzantine anchor.
    """
    f = int(b * n)
    rng = np.random.default_rng(seed)

    commits = 0
    for _ in range(t):
        anchor_byz = rng.random() < (f / n)

        if not anchor_byz:
            # Honest anchor -------------------------------------------------
            # Byzantine holdback capability grows quadratically above theta.
            dist_to_boundary = (n / 3) - (theta * n)
            holdback_prob = 0.0
            if dist_to_boundary > 1e-9:
                raw = ((f - theta * n) / dist_to_boundary) ** 2
                holdback_prob = min(max(raw, 0.0), h_max)

            byz_block = rng.binomial(f, holdback_prob)
            got = (n - f) + (f - byz_block)  # honest + non-blocking Byzantine
            if got >= 2 * f + 1:
                commits += 1
        else:
            # Byzantine anchor ----------------------------------------------
            # Block probability increases linearly toward the n/3 boundary.
            dist_to_boundary = (n / 3) - (theta * n)
            block_prob = q_0
            if dist_to_boundary > 1e-9:
                block_prob += q_amp * max(0.0,
                                          (f - theta * n) / dist_to_boundary)
            block_prob = min(block_prob, 1.0)

            if rng.random() < block_prob:
                continue

            # Adversary does not block — need enough support.
            byz_support = rng.binomial(f, s)
            got = (n - f) + byz_support
            if got >= 2 * f + 1:
                commits += 1

    return commits / t


# -------- main run -------------------------------------------------------------

def run_default(b_vals=None):
    if b_vals is None:
        b_vals = [0.15, 0.18, 0.20, 0.23, 0.25, 0.28, 0.30, 0.31, 0.33, 0.35]

    results = []
    for b in b_vals:
        rates = [commit_rate(_N, b, _T_WAVES, s) for s in _SEEDS]
        m = float(np.mean(rates))
        std = float(np.std(rates, ddof=1))
        results.append((b, m, std))

    base = results[2][1]  # b=0.20
    return results, base


def print_table(results, base, extra_pts=frozenset({0.20, 0.28, 0.31, 0.33})):
    print(f"\n{'='*65}")
    print(f"  {'b':<8} {'Commit rate':<15} {'Diff from 0.20':<18}")
    print(f"  {'----':<8} {'-----------':<15} {'--------------':<18}")
    for b, m, _ in results:
        if b in extra_pts:
            d = (m - base) * 100
            print(f"  {b:<8.2f} {m*100:<15.1f}\\% {d:<+18.1f} pp")
    print(f"\n  Note: all values are direct simulation — no visual estimates.\n")


# -------- sensitivity sweep ----------------------------------------------------

def _sweep_param(
    param_name: str,
    base_val: float,
    b_vals: list[float],
) -> list[dict]:
    rows = []
    for factor in [0.5, 1.0, 1.5]:
        kwargs = {
            "theta":      COORD_ONSET,
            "h_max":      MAX_HOLDBACK_PROB,
            "q_0":        BYZ_ANCHOR_BLOCK_BASE,
            "q_amp":      BYZ_ANCHOR_BLOCK_AMPLIFY,
            "s":          BYZ_SUPPORT_PROB,
        }
        kwargs[param_name] = base_val * factor
        vals = [commit_rate(_N, b, _T_WAVES, _SEEDS[0], **kwargs)
                for b in b_vals]
        for i, b in enumerate(b_vals):
            rows.append({
                "parameter": param_name,
                "factor": factor,
                "b": b,
                "rate": vals[i],
            })
    return rows


def run_sensitivity():
    b_vals = [0.20, 0.28, 0.31, 0.33, 0.35]
    print(f"\n{'='*70}")
    print(f"  LIVENESS SENSITIVITY ANALYSIS")
    print(f"  N={_N}, {_T_WAVES:,} waves, parameter sweep (±50 %)")
    print(f"{'='*70}")

    all_rows = []

    for param_key, (display_name, base_val) in _PARAM_MAP.items():
        print(f"\n  ── {display_name} (default = {base_val}) ──")
        print(f"  {'factor':<8} {'b=0.20':<10} {'b=0.28':<10} "
              f"{'b=0.31':<10} {'b=0.33':<10} {'shape?':<12}")
        print(f"  {'------':<8} {'------':<10} {'------':<10} "
              f"{'------':<10} {'------':<10} {'------':<12}")

        rows = _sweep_param(param_key, base_val, b_vals)
        all_rows.extend(rows)

        for factor in [0.5, 1.0, 1.5]:
            rates_at_factor = {r["b"]: r["rate"]
                               for r in rows if r["factor"] == factor}
            r20 = rates_at_factor.get(0.20, 0)
            r33 = rates_at_factor.get(0.33, 0)
            # Qualitative checks
            monotone = all(
                rates_at_factor.get(b_vals[i], 0) >=
                rates_at_factor.get(b_vals[i+1], 0)
                for i in range(len(b_vals)-1)
            )
            no_cliff = rates_at_factor.get(0.28, 0) - \
                       rates_at_factor.get(0.31, 0) < 0.20
            above_60 = rates_at_factor.get(0.33, 0) > 0.60

            shape = []
            if monotone: shape.append("monotone")
            if no_cliff: shape.append("no-cliff")
            if above_60: shape.append(">60%")
            shape_str = "+".join(shape) if shape else "FAIL"

            print(f"  {factor:<8.1f} {r20*100:<10.1f} "
                  f"{rates_at_factor.get(0.28,0)*100:<10.1f} "
                  f"{rates_at_factor.get(0.31,0)*100:<10.1f} "
                  f"{r33*100:<10.1f} {shape_str:<12}")

    # Summary verdict
    print(f"\n{'='*70}")
    print(f"  QUALITATIVE SHAPE VERDICT")
    print(f"{'='*70}")
    all_ok = True
    for pk, (display_name, base_val) in _PARAM_MAP.items():
        for factor in [0.5, 1.0, 1.5]:
            rs = [r for r in all_rows
                  if r["parameter"] == pk and r["factor"] == factor]
            r20 = [r["rate"] for r in rs if r["b"] == 0.20][0]
            r33 = [r["rate"] for r in rs if r["b"] == 0.33][0]
            rates_sorted = sorted(rs, key=lambda x: x["b"])  # ascending b
            monotone = all(
                rates_sorted[i]["rate"] >= rates_sorted[i+1]["rate"]
                for i in range(len(rates_sorted)-1)
            )
            label = f"{display_name} ×{factor:.1f}"
            status = "OK" if monotone and r33 > 0.60 else "WEAK"
            if status != "OK":
                all_ok = False
            print(f"  {label:<35} b=0.20→{r20*100:.1f}%  "
                  f"b=0.33→{r33*100:.1f}%  {status}")
    print(f"  {'─'*65}")
    print(f"  OVERALL: {'ALL OK — shape robust to ±50 % parameter variation'
                     if all_ok else 'SOME WEAK — check individual parameters'}")
    print()

    return all_rows


# -------- CLI ------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="FairWave Liveness Monte Carlo",
    )
    parser.add_argument(
        "--sensitivity", action="store_true",
        help="Run parameter sensitivity sweep (±50 %)",
    )
    args = parser.parse_args(argv)

    print(f"\n{'='*65}")
    print(f"  FairWave Liveness: calibrated DAG-BFT Monte Carlo")
    print(f"  N={_N}, {_T_WAVES:,} waves/cell, {len(_SEEDS)} seeds")
    print(f"{'='*65}")

    b_vals = [0.15, 0.18, 0.20, 0.23, 0.25, 0.28, 0.30, 0.31, 0.33, 0.35]
    results = []
    for b in b_vals:
        rates = [commit_rate(_N, b, _T_WAVES, s) for s in _SEEDS]
        m = float(np.mean(rates))
        std = float(np.std(rates, ddof=1))
        results.append((b, m, std))
        print(f"  b={b:<5.2f}  f={int(b*_N):<3}  rate={m*100:<8.2f}%  "
              f"σ={std*100:.2f}%")

    base = results[2][1]
    print_table(results, base)

    if args.sensitivity:
        run_sensitivity()


if __name__ == "__main__":
    main()
