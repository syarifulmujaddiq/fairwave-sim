# FairWave Simulation

Reproducible simulation code for the FairWave DAG-BFT paper.

## Structure

```
fairwave-sim/
├── README.md
├── requirements-test.txt
└── comparative/             ← core simulator
    ├── config.py            ← global parameters (α, β, γ, δ, stake bounds)
    ├── distributions.py     ← stake distributions (uniform, geometric, pareto, pareto_raw)
    ├── metrics.py           ← Gini, Nakamoto coefficient, HHI, Min/Whale
    ├── rules.py             ← 6 reward rules: PurePoS, Cosmos, Algorand, SRSW, LSW, DAG-BFT-v2
    ├── profiles.py          ← 5 heterogeneous validator profiles with U/L/Rep params
    ├── simulator.py         ← main sweep (1620 cells × 6 rules × 3 N sizes × 3 distributions × 30 runs)
    ├── plots.py             ← fairness figures (Lorenz, Nakamoto, Min/Whale, histograms)
    ├── regenerate_all.py    ← all fairness-dependent figures for the paper
    ├── run_multiepoch.py    ← 10,000-epoch stake reinvestment (reproduces Table 3)
    ├── run_hetero.py        ← static reward analysis with heterogeneous profiles
    ├── run_liveness.py      ← BFT Monte Carlo liveness vs Byzantine fraction
    ├── test_basic.py        ← 14 unit tests
    ├── results.csv          ← 1620 experimental cells
    ├── results_summary.csv  ← aggregated mean ± std
    └── figures/             ← publication figures
```

## Dependencies

```
pip install numpy matplotlib pytest
```

## Reproduce Paper Results

```bash
# Unit tests
python3 -m pytest comparative/test_basic.py -v

# Table 3 — fairness metrics (N=50, Pareto, 10,000 epochs)
python3 -m comparative.run_multiepoch --epochs 10000 --distribution pareto_raw

# Table 5 — liveness vs Byzantine fraction
python3 -m comparative.run_liveness

# Full homogeneous sweep (1620 cells)
python3 comparative/simulator.py

# Generate fairness figures
python3 -m comparative.regenerate_all
```

## Configuration

All parameters in `comparative/config.py`:
- Weight vector: `(α=0.20, β=0.25, γ=0.40, δ=0.15)`
- Stake bounds: `S_min=5,000`, `S_max=50,000`
- Pareto shape: `α=1.5`
- Base seed: `0xC0FFEE`

Heterogeneous validator profiles in `comparative/profiles.py`:

| Profile      | Stake mult. | U     | L     | Rep   |
|-------------|------------|-------|-------|-------|
| Whale-good  | 0.95       | 0.92  | 0.92  | 0.92  |
| Whale-bad   | 0.90       | 0.10  | 0.10  | 0.10  |
| Medium-good | 0.50       | 0.45  | 0.45  | 0.45  |
| Small-good  | 0.12       | 1.00  | 1.00  | 1.00  |
| Small-bad   | 0.10       | 0.90  | 0.90  | 0.90  |
