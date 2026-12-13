"""NVIDIA-reproduction arm: ticker list, cached download, panel build, and the ported metrics."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats

from sieve import dsl, panel, research, yahoo
from sieve.registry import Period, Splits

ROOT = Path(__file__).resolve().parents[1]


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "nvidia_eval", ROOT / "scripts" / "nvidia_eval.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["nvidia_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


nve = _load_script()


def _sessions(n: int, start: dt.date = dt.date(2016, 1, 4)) -> list[dt.date]:
    d, out = start, []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def _bars(dates: list[dt.date], seed: int, drop_first: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    close = 50.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(dates))))
    return pl.DataFrame(
        {
            "date": dates,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.lognormal(13, 0.3, len(dates)),
        }
    ).slice(drop_first)


def _write_raw(root: Path, n_sym: int = 120, days: int = 1700) -> list[dt.date]:
    root.mkdir(parents=True)
    dates = _sessions(days)
    for j in range(n_sym):
        _bars(dates, j, drop_first=300 if j == 0 else 0).write_parquet(root / f"T{j:02d}.parquet")
    return dates


# ---------------------------------------------------------------------------------------------
# Ticker list and download
# ---------------------------------------------------------------------------------------------


def test_ticker_list_is_nvidias() -> None:
    t = yahoo.SP500_TICKERS
    assert len(t) == len(set(t)) > 300
    assert {"AAPL", "MSFT", "XOM", "ZBRA"} <= set(t) and t[0] == "A" and t[-1] == "ZBRA"


def test_download_retries_caches_and_reports_missing(tmp_path: Path) -> None:
    dates = _sessions(30)
    calls: list[list[str]] = []

    def fetch(tickers: list[str], start: dt.date, end: dt.date) -> dict[str, pl.DataFrame]:
        calls.append(tickers)
        if len(calls) == 1:
            raise ConnectionError("rate limited")
        return {t: _bars(dates, i) for i, t in enumerate(tickers) if t != "GONE"}

    out = tmp_path / "raw"
    n = yahoo.download(out, ["AAA", "BBB", "GONE"], fetch=fetch, backoff=0.0)
    assert n == 2 and len(calls) == 2  # first attempt failed, second succeeded
    assert sorted(p.stem for p in out.glob("*.parquet")) == ["AAA", "BBB"]
    calls.clear()
    assert yahoo.download(out, ["AAA", "BBB"], fetch=fetch, backoff=0.0) == 0
    assert calls == []  # cached tickers are not requested again
    assert yahoo.download(out, ["AAA", "GONE"], fetch=fetch, backoff=0.0, retries=1) == 0
    assert calls == [["GONE"]]  # only the uncached ticker is retried


def test_frames_from_download_splits_multiindex() -> None:
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    cols = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["AAA", "BBB"]], names=["Price", "Ticker"]
    )
    raw = pd.DataFrame(np.arange(20, dtype=float).reshape(2, 10), index=idx, columns=cols)
    raw[("Close", "BBB")] = np.nan  # BBB never traded
    got = yahoo.frames_from_download(raw, ["AAA", "BBB", "CCC"])
    assert list(got) == ["AAA"]
    assert got["AAA"]["date"].to_list() == [dt.date(2020, 1, 2), dt.date(2020, 1, 3)]
    assert got["AAA"].columns == list(yahoo.BAR_COLUMNS)


# ---------------------------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[panel.Panel, list[dt.date], Path]:
    root = tmp_path_factory.mktemp("sp500yf")
    dates = _write_raw(root / "raw")
    out = yahoo.build_panel(root / "raw", root / "cache")
    return panel.load(out), dates, out


def test_panel_universe_is_every_ticker_with_a_price(
    built: tuple[panel.Panel, list[dt.date], Path],
) -> None:
    p, dates, out = built
    meta = json.loads((out / "meta.json").read_text())
    assert out.name == "sp500yf" and meta["factor_names"] == [] and p.factors is None
    assert set(p.available_fields) == set(yahoo.YAHOO_FIELDS)
    uni = np.asarray(p.universe)
    assert uni.shape == (len(dates), 120) and p.dates.size == len(dates)
    assert not uni[:300, 0].any() and uni[300:, 0].all()  # late listing joins on its first bar
    assert uni[:, 1:].all()  # no ranking, no filter: everyone with a price is in
    assert p.periods_per_year == 252 and "survivorship" in p.universe_note


def test_panel_fields_come_from_bars(built: tuple[panel.Panel, list[dt.date], Path]) -> None:
    p, dates, _ = built
    j = 5
    bars = _bars(dates, j)
    close = np.asarray(p.fields["close"], dtype=float)[:, j]
    ret = np.asarray(p.fields["returns"], dtype=float)[:, j]
    assert close == pytest.approx(bars["close"].to_numpy(), rel=1e-6)
    assert np.isnan(ret[0])
    assert ret[1:] == pytest.approx(close[1:] / close[:-1] - 1.0, abs=1e-6)
    dv = np.asarray(p.fields["dollar_volume"], dtype=float)[:, j]
    assert dv == pytest.approx((bars["close"] * bars["volume"]).to_numpy(), rel=1e-5)
    assert np.isfinite(np.asarray(p.fields["adv"])[100:, j]).all()
    assert np.isfinite(np.asarray(p.fields["volatility"])[100:, j]).all()
    with pytest.raises(dsl.FormulaError):
        dsl.parse("Rank(mktcap)", p.available_fields)


def test_dev_window_scores_with_stock_splits(
    built: tuple[panel.Panel, list[dt.date], Path],
) -> None:
    p, _, _ = built
    splits = Splits.sp500yf()
    assert splits.dev == Splits.stocks().dev
    dev = p.window(Period.DEV, splits)
    node = dsl.parse("-TS_Return(close, 5)", dev.available_fields)
    s, _ = research.score(node, dev, Period.DEV)
    assert s.backtest.n_days > 1000 and np.isfinite(s.backtest.sharpe_net)


# ---------------------------------------------------------------------------------------------
# NVIDIA's metrics, by hand
# ---------------------------------------------------------------------------------------------


def _chain(signs: list[int], n_names: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Signal = name rank 1..n; the forward return of date d is sign_d * rank * 1%, so the rank
    IC of date d is exactly sign_d. The last date has no forward return."""
    ranks = np.arange(1, n_names + 1, dtype=float)
    close = np.full((len(signs) + 1, n_names), 100.0)
    for d, sgn in enumerate(signs):
        close[d + 1] = close[d] * (1.0 + sgn * ranks * 0.01)
    return np.tile(ranks, (len(signs) + 1, 1)), close


def test_nvidia_metrics_matches_hand_computation() -> None:
    signal, close = _chain([1, 1, 1, -1, 1])
    m = nve.nvidia_metrics(signal, close, periods=1)
    # IC series [1, 1, 1, -1, 1]: mean 0.6, population std sqrt(1 - 0.36) = 0.8
    assert m["num_periods"] == 5
    assert m["mean_ic"] == pytest.approx(0.6)
    assert m["ic_std"] == pytest.approx(0.8)
    assert m["ic_ir"] == pytest.approx(0.75)
    t = 0.6 / (0.8 / np.sqrt(5))  # = 3 sqrt(5) / 4
    assert m["t_stat"] == pytest.approx(3 * np.sqrt(5) / 4) and m["t_stat"] == pytest.approx(t)
    assert m["p_value"] == pytest.approx(2 * (1 - stats.t.cdf(t, df=4)))
    assert 0.1 < m["p_value"] < 0.25  # t = 1.68 on 4 degrees of freedom
    assert m["good"] is False  # |IC| 0.6 clears 0.02, but p > 0.05


def test_nvidia_metrics_skips_thin_dates_and_uses_five_day_returns() -> None:
    signal, close = _chain([1, 1, 1, -1, 1, 1])
    signal[5, :2] = np.nan  # 8 names left on date 5: skipped (fewer than 10)
    m = nve.nvidia_metrics(signal, close, periods=1)
    assert m["num_periods"] == 5 and m["mean_ic"] == pytest.approx(0.6)
    # periods=5 uses close[t+5] / close[t] - 1: with 7 rows only dates 0 and 1 have a return
    m5 = nve.nvidia_metrics(signal, close, periods=5)
    assert m5["num_periods"] == 2 and m5["mean_ic"] == pytest.approx(1.0)


def test_nvidia_acceptance_rule_quirks() -> None:
    signal, close = _chain([1, 1, 1, 1, 1])
    m = nve.nvidia_metrics(signal, close, periods=1)
    # a constant IC of 1: the t-statistic is astronomical (or absent), and the rule accepts it
    assert m["mean_ic"] == pytest.approx(1.0) and m["good"] is True
    assert m["p_value"] is None or m["p_value"] < 1e-9
    neg_sig, neg_close = _chain([-1] * 5)
    assert nve.nvidia_metrics(neg_sig, neg_close, periods=1)["good"] is True  # sign is ignored
    assert nve.nvidia_metrics(signal, close, periods=1, ic_threshold=1.5)["good"] is False
    empty = nve.nvidia_metrics(np.full((6, 10), np.nan), close, periods=1)
    assert empty["mean_ic"] is None and empty["good"] is False


# ---------------------------------------------------------------------------------------------
# The comparison script end to end
# ---------------------------------------------------------------------------------------------


def test_script_scores_logged_formulas(
    built: tuple[panel.Panel, list[dt.date], Path], tmp_path: Path
) -> None:
    p, _, _out = built
    splits = Splits.sp500yf()
    dev = p.window(Period.DEV, splits)
    run = tmp_path / "stocks"
    (run / "registry").mkdir(parents=True)
    lines, formulas = [], ["-TS_Return(close, 5)", "Rank(volatility)", "Rank(mktcap)"]
    for f in formulas[:2]:
        s, _ = research.score(dsl.parse(f, dev.available_fields), dev, Period.DEV)
        lines.append(json.dumps({**s.record(), "logged_at": "2026-12-01T00:00:00"}))
    lines.append(json.dumps({"formula": formulas[2], "formula_id": "x", "period": "dev"}))
    (run / "registry" / "trials.jsonl").write_text("\n".join(lines) + "\n")
    first = json.loads(lines[0])["formula"]
    (run / "validation.json").write_text(json.dumps([{"formula": first, "survives": False}]))

    trials = nve.logged_dev_trials([run])
    assert len(trials) == 3
    rows, dropped = nve.evaluate(trials, nve.validation_outcomes([run]), p, splits)
    assert len(rows) == 2 and dropped == 1  # mktcap does not exist on Yahoo bars
    by = {r["formula"]: r for r in rows}
    assert by[first]["validated"] is True and by[first]["survives_validation"] is False
    assert by[first]["yf_dev_pass"] in (True, False) and by[first]["nv_num_periods"] > 1000
    text = nve.summarize(rows, dropped, p, [run.name])
    assert "2 unique logged dev formulas" in text and "NVIDIA discovery" in text
