"""Six consensus selection-rule + reward-rule pairs.

Each rule exposes:

  * ``selection_weight(stakes) -> ndarray`` - non-normalised weights used
    when sampling the next anchor.
  * ``reward_weight(stakes)    -> ndarray`` - non-normalised weights used
    when distributing reward (used only for the analytical R-distribution
    sanity check; the main simulator uses observed selection counts).

For all rules in this comparative study we treat reward as proportional to
*selection probability* in the long run, EXCEPT for FireWafe Consensus (rule
key `DAG-BFT-v2`) which explicitly decouples the two:
  * selection ~ R(i) * S(i)^2
  * reward    ~ R(i)

The simulator therefore distinguishes the two weight functions to allow
correct FireWafe Consensus (`DAG-BFT-v2`) modelling.

Section 3 of COMPARATIVE_SIMULATOR_SPEC.md.
"""

from __future__ import annotations

import math

import numpy as np

from . import config


# ---- helpers ---------------------------------------------------------------

def _stake_factor(stakes: np.ndarray) -> np.ndarray:
    """S(i) = sqrt(stake_i / MAX_STAKE), clipped to [0, 1].

    Matches FireWafe Consensus reference implementation (rule `DAG-BFT-v2`).
    """
    s = np.sqrt(np.clip(stakes, 0.0, config.MAX_STAKE) / config.MAX_STAKE)
    return s


def _r_score_uniform_perf(stakes: np.ndarray) -> np.ndarray:
    """FireWafe Consensus RewardScore with uniform U=Rep=L=1.

    R = alpha*S + beta + gamma + delta = alpha*S + (1-alpha)
    """
    s = _stake_factor(stakes)
    rest = config.BETA_UPTIME + config.GAMMA_REPUTATION + config.DELTA_LATENCY
    r = config.ALPHA_STAKE * s + rest
    return r


def _r_score_profiled(
    stakes: np.ndarray,
    U: np.ndarray,
    L: np.ndarray,
    Rep: np.ndarray,
) -> np.ndarray:
    """FireWafe Consensus RewardScore with per-validator U / L / Rep.

    R = alpha*S + beta*U + gamma*Rep + delta*L
    """
    s = _stake_factor(stakes)
    return (
        config.ALPHA_STAKE * s
        + config.BETA_UPTIME * U
        + config.GAMMA_REPUTATION * Rep
        + config.DELTA_LATENCY * L
    )


# ---- R1: Pure PoS ----------------------------------------------------------

def pure_pos_selection(stakes: np.ndarray) -> np.ndarray:
    return stakes.astype(float, copy=True)


def pure_pos_reward(stakes: np.ndarray) -> np.ndarray:
    return stakes.astype(float, copy=True)


# ---- R2: Cosmos Tendermint -------------------------------------------------
# Voting power proportional to stake. Validator-set capped at top-N (already
# enforced upstream by simply choosing N validators); within the active set,
# selection and reward are stake-proportional, identical to Pure PoS.

def cosmos_selection(stakes: np.ndarray) -> np.ndarray:
    return stakes.astype(float, copy=True)


def cosmos_reward(stakes: np.ndarray) -> np.ndarray:
    return stakes.astype(float, copy=True)


# ---- R3: Algorand VRF ------------------------------------------------------
# In expectation, sortition gives selection prob proportional to stake.
# We model the *expectation*; sampling noise across runs is captured by the
# 30 independent runs.

def algorand_selection(stakes: np.ndarray) -> np.ndarray:
    return stakes.astype(float, copy=True)


def algorand_reward(stakes: np.ndarray) -> np.ndarray:
    return stakes.astype(float, copy=True)


# ---- R4: Motepalli SRSW ----------------------------------------------------
# Square-Root Stake Weight. Selection and reward both proportional to sqrt(stake).
# Source: arXiv:2504.14351 (Motepalli & Jacobsen 2024).

def srsw_selection(stakes: np.ndarray) -> np.ndarray:
    return np.sqrt(stakes.astype(float))


def srsw_reward(stakes: np.ndarray) -> np.ndarray:
    return np.sqrt(stakes.astype(float))


# ---- R5: Motepalli LSW -----------------------------------------------------
# Logarithmic Stake Weight. We use ln. Add 1.0 inside log to avoid log(0)
# even though MIN_STAKE > 0 already guarantees positivity; this makes the
# function more robust to zero-stake edge cases in unit tests.

def lsw_selection(stakes: np.ndarray) -> np.ndarray:
    return np.log1p(stakes.astype(float))


def lsw_reward(stakes: np.ndarray) -> np.ndarray:
    return np.log1p(stakes.astype(float))


# ---- R6: FireWafe Consensus / `DAG-BFT-v2` (this paper) ------------------------
# Selection weight = P(i) * S(i)^2  where P excludes Rep (paper Eq. wsel)
# Reward weight    = R(i)           where R includes Rep   (paper Eq. wrew)
# P = alpha*S + beta*U + delta*L   (real-time performance, no Rep)
# R = alpha*S + beta*U + gamma*Rep + delta*L

def dag_bft_v2_selection(stakes: np.ndarray) -> np.ndarray:
    s = _stake_factor(stakes)
    P = config.ALPHA_STAKE * s + config.BETA_UPTIME + config.DELTA_LATENCY
    return P * (s ** 2)


def dag_bft_v2_reward(stakes: np.ndarray) -> np.ndarray:
    return _r_score_uniform_perf(stakes)


def dag_bft_v2_selection_profiled(
    stakes: np.ndarray,
    U: np.ndarray,
    L: np.ndarray,
    Rep: np.ndarray,
) -> np.ndarray:
    r"""Selection weight with per-validator U/L (no Rep in W_sel).

    W_sel = (alpha*S + beta*U + delta*L) * S^2
    """
    s = _stake_factor(stakes)
    P = config.ALPHA_STAKE * s + config.BETA_UPTIME * U + config.DELTA_LATENCY * L
    return P * (s ** 2)


def dag_bft_v2_reward_profiled(
    stakes: np.ndarray,
    U: np.ndarray,
    L: np.ndarray,
    Rep: np.ndarray,
) -> np.ndarray:
    r"""Reward weight with per-validator U / L / Rep.

    W_rew = alpha*S + beta*U + gamma*Rep + delta*L
    """
    return _r_score_profiled(stakes, U, L, Rep)


# ---- Dispatch --------------------------------------------------------------

SELECTION_FUNCS = {
    "PurePoS": pure_pos_selection,
    "Cosmos": cosmos_selection,
    "Algorand": algorand_selection,
    "SRSW": srsw_selection,
    "LSW": lsw_selection,
    "DAG-BFT-v2": dag_bft_v2_selection,
}

REWARD_FUNCS = {
    "PurePoS": pure_pos_reward,
    "Cosmos": cosmos_reward,
    "Algorand": algorand_reward,
    "SRSW": srsw_reward,
    "LSW": lsw_reward,
    "DAG-BFT-v2": dag_bft_v2_reward,
}

# Profiled variants (accept U, L, Rep vectors alongside stakes).
SELECTION_FUNCS_PROFILED = {
    "DAG-BFT-v2": dag_bft_v2_selection_profiled,
}

REWARD_FUNCS_PROFILED = {
    "DAG-BFT-v2": dag_bft_v2_reward_profiled,
}


def selection_weights(rule: str, stakes: np.ndarray) -> np.ndarray:
    fn = SELECTION_FUNCS.get(rule)
    if fn is None:
        raise ValueError(
            f"Unknown rule {rule!r}; valid: {list(SELECTION_FUNCS)}"
        )
    out = fn(stakes)
    if not np.all(out >= 0):
        raise AssertionError(f"Negative selection weight from {rule}")
    if not np.any(out > 0):
        raise AssertionError(f"All-zero selection weight from {rule}")
    return out


def reward_weights(rule: str, stakes: np.ndarray) -> np.ndarray:
    fn = REWARD_FUNCS.get(rule)
    if fn is None:
        raise ValueError(
            f"Unknown rule {rule!r}; valid: {list(REWARD_FUNCS)}"
        )
    out = fn(stakes)
    if not np.all(out >= 0):
        raise AssertionError(f"Negative reward weight from {rule}")
    return out


def normalised(w: np.ndarray) -> np.ndarray:
    """Return w / sum(w) with a safe fallback to uniform."""
    total = w.sum()
    if total <= 0:
        return np.full_like(w, 1.0 / len(w))
    return w / total


def selection_weights_profiled(
    rule: str,
    stakes: np.ndarray,
    U: np.ndarray,
    L: np.ndarray,
    Rep: np.ndarray | None = None,
) -> np.ndarray:
    fn = SELECTION_FUNCS_PROFILED.get(rule)
    if fn is None:
        return selection_weights(rule, stakes)
    return fn(stakes, U, L, Rep)


def reward_weights_profiled(
    rule: str,
    stakes: np.ndarray,
    U: np.ndarray,
    L: np.ndarray,
    Rep: np.ndarray | None = None,
) -> np.ndarray:
    fn = REWARD_FUNCS_PROFILED.get(rule)
    if fn is None:
        return reward_weights(rule, stakes)
    return fn(stakes, U, L, Rep)
