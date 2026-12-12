"""Multiple-testing control behaves as advertised."""

from __future__ import annotations

import numpy as np

from sieve import stats


def test_bh_known_example() -> None:
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    np.testing.assert_array_equal(stats.benjamini_hochberg(p, q=0.05), [True, True] + [False] * 8)
    assert stats.benjamini_hochberg(np.array([np.nan, 0.0]), 0.1).tolist() == [False, True]


def test_bh_controls_fdr_on_mixture() -> None:
    rng = np.random.default_rng(0)
    fdp = []
    for _ in range(300):
        null = rng.uniform(size=900)
        alt = rng.beta(0.1, 5.0, size=100)
        found = stats.benjamini_hochberg(np.concatenate([null, alt]), q=0.10)
        fdp.append(found[:900].sum() / max(found.sum(), 1))
    assert np.mean(fdp) <= 0.10 + 0.01


def test_holm_controls_fwer() -> None:
    rng = np.random.default_rng(1)
    any_reject = np.mean([stats.holm(rng.uniform(size=50), 0.05).any() for _ in range(2000)])
    assert any_reject <= 0.06


def test_deflated_sharpe_rejects_best_of_many_noise_strategies() -> None:
    rng = np.random.default_rng(2)
    r = rng.normal(0.0, 0.01, size=(1000, 500))
    sharpes = r.mean(axis=0) / r.std(axis=0, ddof=1)
    best = r[:, int(np.argmax(sharpes))]
    assert stats.probabilistic_sharpe(best) > 0.95  # looks great alone
    assert stats.deflated_sharpe(best, 500, sharpes) < 0.9  # not significant after 500 tries


def test_deflated_sharpe_keeps_a_real_edge() -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, 0.01, size=(1000, 100))
    r[:, 0] += 0.002  # daily Sharpe 0.2, about 3.2 annualized
    sharpes = r.mean(axis=0) / r.std(axis=0, ddof=1)
    assert stats.deflated_sharpe(r[:, 0], 100, sharpes) > 0.95


def test_reality_check() -> None:
    rng = np.random.default_rng(4)
    noise = rng.normal(0.0, 0.01, size=(750, 50))
    assert stats.reality_check(noise, n_boot=300, seed=1) > 0.05
    edge = noise.copy()
    edge[:, 7] += 0.002
    assert stats.reality_check(edge, n_boot=300, seed=1) < 0.05


def test_bootstrap_indices_are_valid() -> None:
    idx = stats.stationary_bootstrap_indices(100, 5.0, np.random.default_rng(0))
    assert idx.min() >= 0 and idx.max() < 100 and idx.size == 100
