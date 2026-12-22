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


def test_parse_funding_sums_events_per_day() -> None:
    raw = (
        b"calc_time,funding_interval_hours,last_funding_rate\n"
        b"1704067200000,8,0.0001\n1704096000000,8,0.0002\n1704124800000,8,-0.00005\n"
        b"1704153600000,8,0.0003\n"
    )
    df = crypto.parse_funding_csv(raw).sort("date")
    assert df["date"].to_list() == [dt.date(2024, 1, 1), dt.date(2024, 1, 2)]
    assert df["funding"].to_list() == pytest.approx([0.00025, 0.0003])


def test_perp_returns_net_out_funding(tmp_path: Path) -> None:
    _write_raw(tmp_path / "raw", n_sym=60, days=700)
    _write_raw(tmp_path / "spot", n_sym=60, days=700)
    fund = tmp_path / "funding"
    fund.mkdir()
    dates = pl.date_range(dt.date(2017, 9, 1), dt.date(2017, 9, 1) + dt.timedelta(699), eager=True)
    for f in sorted((tmp_path / "raw").glob("*.parquet")):
        sym = f.stem
        pl.DataFrame({"date": dates, "funding": [0.001] * 700, "symbol": sym}).write_parquet(
            fund / f"{sym}.parquet"
        )
    spot_cache = crypto.build_panel(tmp_path / "raw", tmp_path / "c1")
    perp_cache = crypto.build_panel(
        tmp_path / "raw", tmp_path / "c2", crypto.PERP, fund, tmp_path / "spot"
    )
    spot, perp = panel.load(spot_cache), panel.load(perp_cache)
    r_spot = np.asarray(spot.fields["returns"], dtype=float)
    r_perp = np.asarray(perp.fields["returns"], dtype=float)
    ok = np.isfinite(r_spot)
    np.testing.assert_allclose(r_perp[ok], r_spot[ok] - 0.001, atol=1e-6)
    assert perp.short_fee_annual == 0.0 and perp.commission == crypto.PERP_COMMISSION
    assert {"funding", "basis"} <= perp.available_fields
    basis = np.asarray(perp.fields["basis"], dtype=float)
    assert np.nanmax(np.abs(basis)) < 1e-6  # fixture perp and spot closes are identical


def test_outside_assets_are_recent_listings_that_go_quiet_at_weekends() -> None:
    rng = np.random.default_rng(5)

    def coin(name: str, first: dt.date, weekend: float) -> pl.DataFrame:
        days = [first + dt.timedelta(days=k) for k in range(200)]
        step = [weekend if d.weekday() >= 5 else 1.0 for d in days]
        close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, 200) * step))
        return pl.DataFrame({"date": days, "symbol": [name] * 200, "close": close})

    new, old = dt.date(2026, 2, 1), dt.date(2023, 2, 1)
    raw = pl.concat(
        [
            coin("STOCKUSDT", new, 0.1),
            coin("COINUSDT", new, 0.9),
            coin("OLDUSDT", old, 0.1),
            coin("UUSDT", new, 1.0),
        ]
    )
    assert crypto.outside_assets(raw) == {"STOCKUSDT", "UUSDT"}
