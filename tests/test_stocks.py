"""Alpaca equity panel: asset filter, parsing, ticker reuse, causal prices, $5 filter."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from sieve import panel, stocks
from sieve.factors import FACTOR_COLUMNS


def test_common_stock_filter() -> None:
    base = {"class": "us_equity", "exchange": "NASDAQ", "symbol": "AAPL", "name": "Apple Inc."}
    assert stocks.common_stock(base)
    assert not stocks.common_stock({**base, "name": "SPDR S&P 500 ETF Trust", "symbol": "SPY"})
    assert not stocks.common_stock({**base, "symbol": "BRK.B"})
    assert not stocks.common_stock({**base, "exchange": "OTC"})


def test_bars_frame_parses_payload() -> None:
    payload = {
        "bars": {
            "AAPL": [
                {
                    "t": "2016-01-04T05:00:00Z",
                    "o": 1,
                    "h": 2,
                    "l": 0.5,
                    "c": 1.5,
                    "v": 100,
                    "n": 7,
                    "vw": 1.2,
                }
            ]
        },
        "next_page_token": None,
    }
    df = stocks.bars_frame(payload)
    assert df["date"][0] == dt.date(2016, 1, 4) and df["close"][0] == 1.5
    assert df["trades"][0] == 7.0


def test_french_csv_parses_percent_rows() -> None:
    raw = (
        b"This file was created by CMPT_ME_BEME_OP_INV_RETS_DAILY\n\n"
        b",Mkt-RF,SMB,HML,RMW,CMA,RF\n"
        b"20160104,  -1.59,  -0.83,   0.53,   0.20,   0.30,   0.000\n"
        b"20160105,   0.12,  -0.21,   0.01,   0.10,   0.20,   0.000\n\n"
        b"Copyright 2026 Eugene F. Fama and Kenneth R. French\n"
    )
    df = stocks._french_csv(raw)
    assert df.height == 2 and df["Mkt-RF"][0] == pytest.approx(-0.0159)


def _session_dates(n: int) -> list[dt.date]:
    d, out = dt.date(2016, 1, 4), []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def _write_raw(root: Path, n_sym: int = 1100, days: int = 400) -> list[dt.date]:
    rng = np.random.default_rng(1)
    dates = _session_dates(days)
    raws, adjs = [], []
    for j in range(n_sym):
        r = rng.normal(0.0003, 0.02, days)
        adj = 30.0 * np.exp(np.cumsum(r))
        raw = adj.copy()
        if j == 0:
            raw[200:] = raw[200:] / 2.0  # 2-for-1 split on day 200; adjusted series is smooth
        if j == 1:
            raw = raw / 10.0  # trades near $3: never passes the $5 filter
        sym = f"S{j:04d}"
        vol = rng.lognormal(13 + j / 300, 0.3, days)
        keep = np.ones(days, dtype=bool)
        if j == 2:
            keep[150:180] = False  # ticker reused after a 30-session gap
        common = {"symbol": sym, "date": dates, "volume": vol, "trades": vol / 100}
        raws.append(pl.DataFrame({**common, "open": raw, "high": raw * 1.01, "low": raw * 0.99,
                                  "close": raw}).filter(pl.Series(keep)))  # fmt: skip
        adjs.append(pl.DataFrame({**common, "open": adj, "high": adj * 1.01, "low": adj * 0.99,
                                  "close": adj}).filter(pl.Series(keep)))  # fmt: skip
    for sub, frames in (("raw", raws), ("all", adjs)):
        (root / sub).mkdir(parents=True)
        pl.concat(frames).write_parquet(root / sub / "a.parquet")
    pl.DataFrame(
        {"date": dates, **{c: np.full(days, 0.0001) for c in FACTOR_COLUMNS}}
    ).write_parquet(root / "french.parquet")
    return dates


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[panel.Panel, list[str]]:
    root = tmp_path_factory.mktemp("stocks")
    _write_raw(root / "raw")
    out = stocks.build_panel(root / "raw", root / "cache")

    syms = json.loads((out / "meta.json").read_text())["symbols"]
    return panel.load(out), syms


def test_split_does_not_create_a_return(built: tuple[panel.Panel, list[str]]) -> None:
    p, syms = built
    j = syms.index("S0000")
    ret = np.asarray(p.fields["returns"], dtype=float)[:, j]
    assert np.nanmin(ret) > -0.2  # the raw close halves on day 200
    close = np.asarray(p.fields["close"], dtype=float)[:, j]
    assert np.nanmax(np.abs(close[1:] / close[:-1] - 1 - ret[1:])) < 1e-4  # causal levels


def test_price_filter_gap_split_and_universe(built: tuple[panel.Panel, list[str]]) -> None:
    p, syms = built
    uni = np.asarray(p.universe)
    assert not uni[:, syms.index("S0001")].any()  # always under $5
    assert "S0002#1" in syms  # second life of a reused ticker
    assert uni.sum(axis=1).max() == stocks.UNIVERSE_SIZE
    first_member = np.flatnonzero(uni.any(axis=1)).min()
    assert first_member >= stocks.MIN_HISTORY
    assert p.factors is not None and p.factors.shape == (p.dates.size, len(FACTOR_COLUMNS))
    assert "mktcap" not in p.available_fields and p.periods_per_year == 252


def test_missing_keys_fail_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPACA_API_KEY_ID", raising=False)
    with pytest.raises(stocks.AlpacaKeyError):
        stocks.headers()


def test_candidates_enumerate_tickers_but_drop_listed_funds() -> None:
    assets = [
        {"class": "us_equity", "exchange": "ARCA", "symbol": "SPY", "name": "SPDR S&P 500 ETF"},
        {"class": "us_equity", "exchange": "NASDAQ", "symbol": "GOOGL", "name": "Alphabet Inc."},
    ]
    c = set(stocks.candidate_symbols(assets))
    assert {"SIVB", "A", "ZZZZ", "GOOGL"} <= c  # unlisted tickers kept, 5-letter listed kept
    assert "SPY" not in c and "XIV" not in c
    every = 26 + 26**2 + 26**3 + 26**4
    assert len(c) == every - len(stocks.KNOWN_ETPS) - 1 + 1  # minus ETPs and SPY, plus GOOGL


def test_liquid_symbols_keep_every_possible_member() -> None:
    dates = _session_dates(80)
    rows = []
    for j in range(30):
        px = 3.0 if j == 0 else 20.0  # j=0 is too cheap to ever count
        rows += [(f"S{j:02d}", d, px, 1000.0 * (j + 1)) for d in dates]
    raw = pl.DataFrame(rows, schema=["symbol", "date", "close", "volume"], orient="row")
    keep = stocks.liquid_symbols(raw, size=10)
    assert keep == {f"S{j:02d}" for j in range(20, 30)}


def test_overlapping_batch_files_fail_loudly(tmp_path: Path) -> None:
    day = dt.date(2020, 1, 2)
    bars = pl.DataFrame({"symbol": ["A", "B"], "date": [day, day], "close": [1.0, 2.0]})
    bars.write_parquet(tmp_path / "one.parquet")
    bars.head(1).write_parquet(tmp_path / "two.parquet")
    with pytest.raises(ValueError, match="duplicate"):
        stocks._read(tmp_path)
