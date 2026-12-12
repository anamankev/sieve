"""Crypto panel: kline parsing, symbol filter, point-in-time universe, metadata round trip."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from sieve import crypto, dsl, panel, research
from sieve.registry import Period, Splits


def test_eligible_symbols() -> None:
    assert crypto.eligible("BTCUSDT") and crypto.eligible("LUNAUSDT")
    for s in ("USDCUSDT", "BTCUPUSDT", "ETHBEARUSDT", "BTCBUSD", "EURUSDT", "USDT"):
        assert not crypto.eligible(s)


def test_parse_kline_csv_handles_ms_and_us_timestamps() -> None:
    ms = b"1609459200000,1,2,0.5,1.5,10,1609545599999,15,7,4,6,0\n"
    us = b"1735689600000000,1,2,0.5,1.5,10,1735775999999999,15,7,4,6,0\n"
    a, b = crypto.parse_kline_csv(ms), crypto.parse_kline_csv(us)
    assert a["date"][0] == dt.date(2021, 1, 1)
    assert b["date"][0] == dt.date(2025, 1, 1)
    assert a["quote_volume"][0] == 15.0 and a["taker_buy_quote"][0] == 6.0


def _write_raw(raw: Path, n_sym: int = 140, days: int = 1500) -> None:
    rng = np.random.default_rng(0)
    raw.mkdir(parents=True)
    dates = pl.date_range(
        dt.date(2017, 9, 1), dt.date(2017, 9, 1) + dt.timedelta(days - 1), eager=True
    )
    for j in range(n_sym):
        start = int(rng.integers(0, 400))
        end = days if j % 7 else int(rng.integers(start + 200, days))  # some coins die
        r = rng.normal(0.0, 0.04, end - start)
        close = 10.0 * np.exp(np.cumsum(r))
        qv = rng.lognormal(15 + j / 40, 0.3, end - start)
        pl.DataFrame(
            {
                "date": dates[start:end],
                "open": close,
                "high": close * 1.02,
                "low": close * 0.98,
                "close": close,
                "quote_volume": qv,
                "trades": qv / 100,
                "taker_buy_quote": qv * 0.5,
                "symbol": f"C{j:03d}USDT",
            }
        ).write_parquet(raw / f"C{j:03d}USDT.parquet")


@pytest.fixture(scope="module")
def crypto_panel(tmp_path_factory: pytest.TempPathFactory) -> panel.Panel:
    root = tmp_path_factory.mktemp("crypto")
    _write_raw(root / "raw")
    return panel.load(crypto.build_panel(root / "raw", root / "cache"))


def test_panel_metadata_and_universe(crypto_panel: panel.Panel) -> None:
    p = crypto_panel
    assert p.periods_per_year == 365 and p.commission == crypto.COMMISSION
    assert p.factor_names == ("mkt_ew", "btc")
    assert p.quantile == crypto.QUANTILE
    assert p.aum in p.capacity_aum and p.cost_inputs().fixed_half_spread == crypto.FIXED_HALF_SPREAD
    assert "mktcap" not in p.available_fields and "taker_buy_ratio" in p.available_fields
    uni = np.asarray(p.universe)
    assert uni.sum(axis=1).max() == crypto.UNIVERSE_SIZE
    # A coin is never a member before MIN_HISTORY days of its own trading.
    close = np.asarray(p.fields["close"])
    for j in range(uni.shape[1]):
        listed = np.flatnonzero(np.isfinite(close[:, j]))
        if listed.size and uni[:, j].any():
            assert np.flatnonzero(uni[:, j]).min() >= listed.min() + crypto.MIN_HISTORY


def test_universe_ranks_on_prior_day_volume(crypto_panel: panel.Panel) -> None:
    p = crypto_panel
    dv = np.asarray(p.fields["dollar_volume"], dtype=float)
    uni = np.asarray(p.universe)
    t = 900
    # Trailing 30-day mean through t-1 decides membership on day t.
    trail = np.nanmean(dv[t - crypto.DV_WINDOW : t], axis=0)
    members = set(np.flatnonzero(uni[t]))
    eligible = [j for j in np.argsort(-np.nan_to_num(trail, nan=-1)) if np.isfinite(trail[j])]
    top = set(eligible[: crypto.UNIVERSE_SIZE + 10])
    assert len(members - top) <= 5  # history filter can swap a few borderline names


def test_crypto_formula_scoring_and_field_check(crypto_panel: panel.Panel) -> None:
    splits = Splits(
        dev=(dt.date(2018, 6, 1), dt.date(2019, 12, 31)),
        validation=(dt.date(2020, 2, 1), dt.date(2020, 9, 30)),
        holdout=(dt.date(2020, 11, 1), dt.date(2021, 6, 30)),
    )
    dev = crypto_panel.window(Period.DEV, splits)
    s, _ = research.score(dsl.parse("-TS_Return(close, 7)", dev.available_fields), dev, Period.DEV)
    assert s.backtest.n_days > 300 and np.isfinite(s.backtest.sharpe_net)
    with pytest.raises(dsl.FormulaError):
        dsl.parse("Rank(mktcap)", dev.available_fields)
