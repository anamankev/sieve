"""Backtest timing, costs and accounting."""

from __future__ import annotations

import numpy as np
import pytest

from sieve import backtest, panel


def _costs(p: panel.Panel) -> backtest.CostInputs:
    return backtest.CostInputs(p.field("spread"), p.field("volatility"), p.field("adv"))


def test_book_is_dollar_neutral_with_unit_legs() -> None:
    p = panel.synthetic(n_days=50, n_names=200, seed=0)
    w = backtest.quantile_book(p.field("turnover"), p.scored_mask(), 0.1)
    np.testing.assert_allclose(w.sum(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.abs(w).sum(axis=1), 2.0)


def test_planted_signal_makes_money_and_peeking_does_not() -> None:
    p = panel.synthetic(n_days=600, n_names=300, seed=4, planted_ic=0.05)
    m, r = p.scored_mask(), p.field("returns")
    good = backtest.run(p.field("turnover"), r, m, _costs(p), holding=1).summary()
    assert good.sharpe_gross > 3
    peek = np.full_like(r, np.nan)
    peek[:-1] = r[1:]  # tomorrow's return: not tradeable under the execution lag
    bad = backtest.run(peek, r, m, _costs(p), holding=1).summary()
    assert abs(bad.sharpe_gross) < 2.0


def test_costs_grow_with_aum_and_holding_cuts_turnover() -> None:
    p = panel.synthetic(n_days=300, n_names=200, seed=5, planted_ic=0.05)
    m, r, s = p.scored_mask(), p.field("returns"), p.field("turnover")
    small = backtest.run(s, r, m, _costs(p), holding=1, aum=1e6).summary()
    big = backtest.run(s, r, m, _costs(p), holding=1, aum=1e9).summary()
    slow = backtest.run(s, r, m, _costs(p), holding=10, aum=1e6).summary()
    assert big.cost_drag_annual > small.cost_drag_annual > 0
    np.testing.assert_allclose(big.ann_return_gross, small.ann_return_gross)
    assert slow.turnover_daily < 0.5 * small.turnover_daily


def test_execution_lag_accounting() -> None:
    """One name long, one short, fixed signal: day-by-day P&L is held weights times returns."""
    t, n = 6, 20
    sig = np.tile(np.arange(n, dtype=float), (t, 1))
    ret = np.zeros((t, n))
    ret[:, -1] = 0.01  # the top name gains 1% every day
    mask = np.ones((t, n), dtype=bool)
    zero = np.zeros((t, n))
    c = backtest.CostInputs(zero, zero, np.full((t, n), 1e12))
    res = backtest.run(sig, ret, mask, c, holding=1, quantile=0.5)
    # Book from day 0 is traded at the close of day 1 and first earns on day 2.
    assert res.gross[0] == 0 and res.gross[1] == 0
    np.testing.assert_allclose(res.gross[2:], 0.01 / 10)


def test_liquidity_half_spread_scales_and_clips() -> None:
    adv = np.array([1e8, 4e8, 2.5e7, 1e12, 1e3, np.nan])
    h = backtest.liquidity_half_spread(adv, 0.0005)
    np.testing.assert_allclose(h[:3], [0.0005, 0.00025, 0.001])
    assert h[3] == 0.0001 and h[4] == 0.0025 and h[5] == backtest.MISSING_HALF_SPREAD


def test_fixed_half_spread_overrides_estimate() -> None:
    dw = np.array([[0.5, -0.5]])
    est = backtest.CostInputs(
        np.full((1, 2), 0.02), np.full((1, 2), np.nan), np.full((1, 2), np.nan)
    )
    fixed = backtest.CostInputs(
        est.spread, est.volatility, est.adv, sell_fee=0.0, fixed_half_spread=0.0005
    )
    no_impact = backtest.MISSING_HALF_SPREAD  # missing liquidity inputs charge this as impact
    assert backtest.trade_costs(dw, 1e6, fixed)[0] == pytest.approx(0.0005 + no_impact)


def test_cost_of_a_trade_never_exceeds_its_notional() -> None:
    # A delisting contract: dollar volume collapses to $10 while the book unwinds 2% of $50M.
    dw = np.array([[0.02, -0.02]])
    dying = backtest.CostInputs(
        np.full((1, 2), np.nan),
        np.full((1, 2), 0.5),
        np.array([[10.0, 1e9]]),
        sell_fee=0.0,
        fixed_half_spread=0.0005,
    )
    cost = backtest.trade_costs(dw, 50e6, dying)[0]
    assert cost <= 0.02 * backtest.MAX_UNIT_COST + 0.02 * 0.02  # liquid leg: ~1.6% of 2%
    assert cost >= 0.02 * backtest.MAX_UNIT_COST  # the dying leg is charged its full notional
