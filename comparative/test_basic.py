"""Sanity tests for distributions, rules, and metrics.

Run with:  python -m unittest comparative.test_basic   from the
consensus-simulator/ directory, or directly:
    python comparative/test_basic.py
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from . import config, distributions, metrics, rules


class TestDistributions(unittest.TestCase):
    def test_uniform_bounds(self):
        rng = np.random.default_rng(0)
        s = distributions.stakes("uniform", 10, rng)
        self.assertEqual(s.shape, (10,))
        self.assertAlmostEqual(s.min(), config.MIN_STAKE)
        self.assertAlmostEqual(s.max(), config.MAX_STAKE)

    def test_geometric_within_bounds(self):
        rng = np.random.default_rng(0)
        s = distributions.stakes("geometric", 50, rng)
        self.assertTrue(np.all(s >= config.MIN_STAKE - 1e-6))
        self.assertTrue(np.all(s <= config.MAX_STAKE + 1e-6))

    def test_pareto_deterministic_per_seed(self):
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        s1 = distributions.stakes("pareto", 30, rng1)
        s2 = distributions.stakes("pareto", 30, rng2)
        np.testing.assert_array_equal(s1, s2)


class TestRulesShape(unittest.TestCase):
    def test_all_rules_return_positive(self):
        rng = np.random.default_rng(1)
        s = distributions.stakes("pareto", 20, rng)
        for rule in config.RULES:
            sel = rules.selection_weights(rule, s)
            rew = rules.reward_weights(rule, s)
            self.assertEqual(sel.shape, s.shape, rule)
            self.assertEqual(rew.shape, s.shape, rule)
            self.assertTrue(np.all(sel >= 0), rule)
            self.assertTrue(np.all(rew >= 0), rule)


class TestRulesCorrectness(unittest.TestCase):
    """Rule-specific formulae verified by closed form on hand-picked stakes."""

    def setUp(self):
        # whale, medium, min
        self.stakes = np.array(
            [config.MAX_STAKE, 20_000.0, config.MIN_STAKE], dtype=float
        )

    def test_pure_pos(self):
        np.testing.assert_array_almost_equal(
            rules.selection_weights("PurePoS", self.stakes), self.stakes
        )

    def test_srsw(self):
        np.testing.assert_array_almost_equal(
            rules.selection_weights("SRSW", self.stakes),
            np.sqrt(self.stakes),
        )

    def test_lsw(self):
        np.testing.assert_array_almost_equal(
            rules.selection_weights("LSW", self.stakes),
            np.log1p(self.stakes),
        )

    def test_dag_bft_v2(self):
        # Selection: P = 0.20*S + 0.40, W_sel = P * S^2 (paper Eq. wsel, no Rep)
        # Reward:    R = 0.20*S + 0.80         (paper Eq. wrew, includes Rep)
        s = np.sqrt(self.stakes / config.MAX_STAKE)
        P = config.ALPHA_STAKE * s + config.BETA_UPTIME + config.DELTA_LATENCY
        expected_sel = P * s**2
        np.testing.assert_array_almost_equal(
            rules.selection_weights("DAG-BFT-v2", self.stakes), expected_sel
        )
        r = config.ALPHA_STAKE * s + (1.0 - config.ALPHA_STAKE)
        np.testing.assert_array_almost_equal(
            rules.reward_weights("DAG-BFT-v2", self.stakes), r
        )


class TestMetrics(unittest.TestCase):
    def test_perfect_equality(self):
        r = np.full(10, 100.0)
        s = np.full(10, 1.0)
        self.assertAlmostEqual(metrics.min_whale_ratio(r, s), 1.0)
        self.assertAlmostEqual(metrics.gini_coefficient(r), 0.0, places=6)
        self.assertEqual(metrics.nakamoto_coefficient(r), 4)  # ceil(10/3)
        self.assertAlmostEqual(metrics.hhi(r), 0.1, places=6)

    def test_perfect_inequality(self):
        r = np.zeros(10)
        r[0] = 1000.0
        s = np.arange(10, dtype=float)  # last one = whale
        # whale (idx 9, stake 9) reward = 0; min (idx 0, stake 0) reward = 1000
        # but stakes argmax = 9 with reward 0 -> ratio = 0
        self.assertAlmostEqual(metrics.min_whale_ratio(r, s), 0.0)
        # Gini of single-mass distribution -> (n-1)/n
        self.assertAlmostEqual(metrics.gini_coefficient(r), 0.9, places=6)
        # Nakamoto: top-1 controls 100% >= 1/3
        self.assertEqual(metrics.nakamoto_coefficient(r), 1)
        # HHI: single share = 1, sum of squares = 1
        self.assertAlmostEqual(metrics.hhi(r), 1.0)

    def test_nakamoto_threshold_half(self):
        r = np.array([4.0, 3.0, 2.0, 1.0])
        # cumulative shares: 0.4, 0.7, 0.9, 1.0
        # >= 1/3 -> k=1; >= 1/2 -> k=2
        self.assertEqual(metrics.nakamoto_coefficient(r, 1.0 / 3.0), 1)
        self.assertEqual(metrics.nakamoto_coefficient(r, 0.5), 2)

    def test_lorenz_passes_through_endpoints(self):
        r = np.array([1.0, 2.0, 3.0, 4.0])
        x, y = metrics.lorenz_curve(r)
        self.assertAlmostEqual(x[0], 0.0)
        self.assertAlmostEqual(x[-1], 1.0)
        self.assertAlmostEqual(y[0], 0.0)
        self.assertAlmostEqual(y[-1], 1.0)


class TestRuleConvergence(unittest.TestCase):
    """Verify long-run sampling converges to expected probabilities."""

    def test_pure_pos_converges_to_stake_share(self):
        rng = np.random.default_rng(0)
        n = 10
        s = distributions.stakes("pareto", n, rng)
        weights = rules.normalised(rules.selection_weights("PurePoS", s))
        T = 200_000
        samples = rng.choice(n, size=T, p=weights)
        empirical = np.bincount(samples, minlength=n) / T
        # within 2% of expected for each validator
        np.testing.assert_allclose(empirical, weights, atol=0.02)

    def test_dag_bft_v2_selection_uses_W_not_R(self):
        rng = np.random.default_rng(1)
        n = 5
        s = distributions.stakes("geometric", n, rng)
        sel = rules.normalised(rules.selection_weights("DAG-BFT-v2", s))
        rew_w = rules.normalised(rules.reward_weights("DAG-BFT-v2", s))
        # whale should have higher selection share than reward share
        whale = int(np.argmax(s))
        self.assertGreater(sel[whale], rew_w[whale])


if __name__ == "__main__":
    unittest.main()
