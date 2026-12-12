"""IC, timing and Newey-West inference."""

from __future__ import annotations

import numpy as np

from sieve import metrics, panel


def test_forward_returns_timing_and_delisting() -> None:
    ret = np.array([[0.1], [0.2], [0.3], [np.nan], [0.0]])
    fwd = metrics.forward_returns(ret, horizon=2)  # earned on days t+2 and t+3
    np.testing.assert_allclose(fwd[0, 0], (1.3) * 1.0 - 1.0)  # day 3 missing counts as cash
    np.testing.assert_allclose(fwd[1, 0], 1.0 * 1.0 - 1.0)
    assert np.isnan(fwd[2:]).all()


def test_planted_signal_is_recovered() -> None:
    p = panel.synthetic(n_days=500, n_names=300, seed=1, planted_ic=0.05)
    s = metrics.ic_summary(p.field("turnover"), p.field("returns"), p.scored_mask(), horizon=1)
    assert 0.035 < s.mean_ic < 0.065
    assert s.nw_t > 5


def test_noise_signal_is_not_significant() -> None:
    p = panel.synthetic(n_days=500, n_names=300, seed=2)
    s = metrics.ic_summary(p.field("turnover"), p.field("returns"), p.scored_mask(), horizon=5)
    assert abs(s.nw_t) < 3


def test_signal_using_next_return_earns_nothing() -> None:
    """A signal equal to day t+1's return is already priced in by the time we can trade."""
    p = panel.synthetic(n_days=400, n_names=200, seed=3)
    r = p.field("returns")
    peek = np.full_like(r, np.nan)
    peek[:-1] = r[1:]
    s = metrics.ic_summary(peek, r, p.scored_mask(), horizon=1)
    assert abs(s.nw_t) < 3


def test_newey_west_has_correct_size_on_overlapping_sums() -> None:
    """Overlapping 5-day sums of white noise: naive t over-rejects, HAC t does not."""
    rng = np.random.default_rng(11)
    naive_rej = hac_rej = 0
    reps = 400
    for _ in range(reps):
        e = rng.standard_normal(1004)
        x = np.convolve(e, np.ones(5), mode="valid")  # MA(4), mean zero
        t_naive = x.mean() / (x.std(ddof=1) / np.sqrt(x.size))
        _, t_hac, _ = metrics.newey_west_t(x, metrics.hac_lags(5, x.size))
        naive_rej += abs(t_naive) > 1.96
        hac_rej += abs(t_hac) > 1.96
    assert naive_rej / reps > 0.25
    assert hac_rej / reps < 0.10
