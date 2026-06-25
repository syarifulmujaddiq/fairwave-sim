"""Global configuration for the comparative consensus simulator.

All hyper-parameters live here so experiments are reproducible from a single
file. Override values in run scripts via simple monkey-patching if needed.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass


def _stable_hash(s: str) -> int:
    """Process- and platform-independent 32-bit hash of a string.

    Python's built-in :func:`hash` is randomised per-process for ``str``
    inputs (PEP 456); we therefore use :func:`zlib.crc32` which is
    deterministic across processes, Python versions and platforms. This
    is required for bit-exact reproducibility of the comparative
    simulator without having to set ``PYTHONHASHSEED=0`` externally.
    """
    return zlib.crc32(s.encode("utf-8"))


# ---- Stake bounds ----------------------------------------------------------

MIN_STAKE: float = 5_000.0
MAX_STAKE: float = 50_000.0


# ---- FireWafe Consensus multi-factor scoring weights ---------------------------
# These match `distributed/node_dag_bft.py` defaults. The internal rule key
# in this file (and in CSV) remains `DAG-BFT-v2` for historical data
# continuity; "FireWafe Consensus" is just the working display name.

ALPHA_STAKE: float = 0.20
BETA_UPTIME: float = 0.25
GAMMA_REPUTATION: float = 0.40
DELTA_LATENCY: float = 0.15

assert abs(ALPHA_STAKE + BETA_UPTIME + GAMMA_REPUTATION + DELTA_LATENCY - 1.0) < 1e-9


# ---- Experimental design ---------------------------------------------------

VALIDATOR_COUNTS: tuple[int, ...] = (10, 50, 100)
# Synthetic distributions (always in the sweep).
SYNTHETIC_DISTRIBUTIONS: tuple[str, ...] = ("uniform", "geometric", "pareto")
# Realistic chain snapshots added in Design fix #8. Listed
# separately so callers can opt in via
# ``--include-realistic`` when running the simulator (the
# default sweep stays at the historical 1620 cells for
# reproducibility).
REALISTIC_DISTRIBUTIONS: tuple[str, ...] = (
    "eth-lido", "cosmos-hub", "solana-mainnet",
)
DISTRIBUTIONS: tuple[str, ...] = SYNTHETIC_DISTRIBUTIONS
RULES: tuple[str, ...] = (
    "PurePoS",
    "Cosmos",
    "Algorand",
    "SRSW",
    "LSW",
    "DAG-BFT-v2",
)
RUNS_PER_CELL: int = 30


def rounds_for(n: int) -> int:
    """T(N) = 100 * N rounds, per spec section 6."""
    return 100 * n


# ---- Pareto distribution ---------------------------------------------------

PARETO_ALPHA: float = 1.5

# ---- Geometric distribution ------------------------------------------------

GEOMETRIC_RATIO: float = 1.5


# ---- Reproducibility -------------------------------------------------------

BASE_SEED: int = 0xC0FFEE


@dataclass(frozen=True)
class CellSpec:
    """Identifies one experimental cell (rule x N x distribution x run)."""

    n: int
    distribution: str
    rule: str
    run: int

    def seed(self) -> int:
        """Per-cell deterministic seed.

        We *do* want different runs to produce different stake samples (so
        std-dev is meaningful). Hence the run is part of the seed.

        Uses :func:`_stable_hash` (CRC32) instead of Python's built-in
        :func:`hash` so the seed is identical across processes regardless
        of ``PYTHONHASHSEED``.
        """
        return (
            BASE_SEED
            ^ (self.n * 7919)
            ^ _stable_hash(self.distribution)
            ^ _stable_hash(self.rule)
            ^ (self.run * 31)
        ) & 0x7FFFFFFF
