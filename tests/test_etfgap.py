"""EWJ gap study: no look-ahead, costs, Tokyo-session filter, planted reversal."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from sieve import etfgap


def _bars(reversal: float, seed: int, n: int = 1500) -> pl.DataFrame:
    """Funds follow futures plus yen plus a gap; `reversal` of the gap undoes overnight."""
    rng = np.random.default_rng(seed)
    days = [dt.date(2009, 1, 1) + dt.timedelta(days=k) for k in range(2 * n)]
    days = [d for d in days if d.weekday() < 5][:n]
    fut, yen = rng.normal(0, 0.012, n), rng.normal(0, 0.006, n)
    gap, night = rng.normal(0, 0.004, n), rng.normal(0, 0.003, n)
    prev = np.concatenate([[0.0], gap[:-1]])
    over = night - reversal * prev
    close = np.cumsum(fut + yen + gap + over) + math.log(50)
    before = np.concatenate([[math.log(50)], close[:-1]])
    opens = before + over

    def leg(ticker: str, o: np.ndarray, c: np.ndarray) -> pl.DataFrame:
        o, c = np.exp(o), np.exp(c)
        hi, lo = np.maximum(o, c) * 1.001, np.minimum(o, c) * 0.999
        cols = {"open": o, "high": hi, "low": lo, "close": c, "adj": c}
        return pl.DataFrame({"ticker": [ticker] * n, "date": days, **cols})

    f, y = np.cumsum(fut) + math.log(20000), np.cumsum(yen) + math.log(80)
    noise = [np.cumsum(rng.normal(0, 0.01, n)) + 4 for _ in range(3)]
    return pl.concat(
        [
            leg("EWJ", opens, close),
            leg("NKD=F", f, f),
            leg("FXY", y, y),
            leg("^N225", f, f),
            leg("SPY", noise[0], noise[0]),
            leg("EWY", noise[1], noise[1]),
            leg("EWT", noise[2], noise[2]),
        ]
    )


def test_planted_reversal_is_found_and_noise_is_not() -> None:
    hit = etfgap.evaluate(_bars(0.6, seed=1), "dev")
    flat = etfgap.evaluate(_bars(0.0, seed=2), "dev")
    assert hit["primary"]["t"] > 4 and hit["both_pass"]
    assert abs(flat["primary"]["t"]) < 3 and not flat["both_pass"]
    assert set(hit["secondary"]) >= set(etfgap.SECONDARY)


def test_z_ignores_the_future_and_leaves_today_out_of_the_fit() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, 1))
    y = 0.5 * x[:, 0] + rng.normal(size=400)
    z = etfgap.rolling_z(y, x)
    late = y.copy()
    late[301:] += 100
    assert np.array_equal(z[:301], etfgap.rolling_z(late, x)[:301], equal_nan=True)
    today = y.copy()
    today[300] += 1.0
    a, b = np.column_stack([np.ones(250), x[50:300, 0]]), y[50:300]
    e = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
    want = 1.0 / math.sqrt(float(e @ e) / 248)
    assert math.isclose(etfgap.rolling_z(today, x)[300] - z[300], want, rel_tol=1e-9)
    assert np.isnan(z[:250]).all()


def test_overnight_return_adds_the_dividend_and_uses_the_next_open() -> None:
    bars = _bars(0.0, seed=4)
    f = etfgap.frame(bars, etfgap.PRIMARY)
    d = f["date"][10]
    ewj = bars.filter(pl.col("ticker") == "EWJ").sort("date")
    i = ewj["date"].to_list().index(d)
    assert math.isclose(f["overnight"][10], math.log(ewj["open"][i + 1] / ewj["close"][i]))
    # A 2% dividend paid on day i+1: earlier adjusted closes fall by 2%, raw prices do not.
    paid = bars.with_columns(
        pl.when((pl.col("ticker") == "EWJ") & (pl.col("date") <= d))
        .then(pl.col("adj") * 0.98)
        .otherwise(pl.col("adj"))
        .alias("adj")
    )
    g = etfgap.frame(paid, etfgap.PRIMARY).filter(pl.col("date") == d)
    assert math.isclose(g["overnight"][0], f["overnight"][10] - math.log(0.98), rel_tol=1e-9)


def test_nights_without_a_tokyo_session_are_dropped() -> None:
    bars = _bars(0.0, seed=5)
    f = etfgap.frame(bars, etfgap.PRIMARY)
    d, nxt = f["date"][10], f["date"][11]
    closed = bars.filter(~((pl.col("ticker") == "^N225") & (pl.col("date") == nxt)))
    g = etfgap.frame(closed, etfgap.PRIMARY)
    assert g.height == f.height - 1 and d not in g["date"].to_list()


def test_costs_use_the_price_quoted_before_the_reverse_split() -> None:
    before = etfgap.side_cost(dt.date(2015, 1, 5), 40.0, "EWJ")
    assert math.isclose(before, 0.005 / 10.0)
    assert etfgap.side_cost(dt.date(2020, 1, 6), 60.0, "EWJ") == 1e-4
