"""Building the panel from drift-format files (synthetic, never licensed data)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from sieve import panel

N = 30


def _write_drift(root: Path, years: list[int], seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    raw_dir = root / "data" / "raw" / "crsp_daily"
    feat_dir = root / "data" / "panel"
    raw_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    days = np.busday_offset(np.datetime64(f"{years[0]}-01-01"), 0, roll="forward")
    end = np.datetime64(f"{years[-1]}-12-31")
    all_days = np.arange(days, end + np.timedelta64(1, "D"), dtype="datetime64[D]")
    all_days = all_days[np.is_busday(all_days)]
    t = all_days.size
    ret = rng.normal(0.0005, 0.02, (t, N))
    price = 20.0 * np.cumprod(1.0 + ret, axis=0)
    shares = np.tile(np.linspace(1e6, 3e7, N), (t, 1))
    split_day = int(np.searchsorted(all_days, np.datetime64(f"{years[-1]}-06-01")))
    # Large caps (always in the top 10): permno 29 splits 2-for-1, permno 30 delists.
    price[split_day:, N - 2] /= 2.0  # raw price halves; the return does not
    shares[split_day:, N - 2] *= 2.0
    alive = np.ones((t, N), dtype=bool)
    alive[split_day + 20 :, N - 1] = False
    ret[split_day + 19, N - 1] = -0.4  # delisting return on its last day
    frames = []
    for j in range(N):
        rows = alive[:, j]
        frames.append(
            pl.DataFrame(
                {
                    "permno": np.full(rows.sum(), j + 1, dtype=np.int64),
                    "date": all_days[rows],
                    "ret": ret[rows, j],
                    "open": price[rows, j],
                    "high": price[rows, j] * 1.01,
                    "low": price[rows, j] * 0.99,
                    "close": price[rows, j],
                    "volume": np.full(rows.sum(), 1e5),
                    "shares": shares[rows, j],
                    "primaryexch": ["N"] * int(rows.sum()),
                    "delisting": np.zeros(rows.sum(), dtype=bool),
                }
            )
        )
    df = pl.concat(frames).with_columns(pl.col("date").cast(pl.Date))
    for y in years:
        part = df.filter(pl.col("date").dt.year() == y)
        part.write_parquet(raw_dir / f"{y}.parquet")
        part.select(
            "date",
            "permno",
            "ret",
            pl.lit(0.0).alias("ret_oc"),
            "close",
            pl.lit(0.002).alias("spread"),
            pl.lit(0.02).alias("vol"),
            (pl.col("close") * pl.col("volume")).alias("adv"),
            (pl.col("close") * pl.col("shares")).alias("mktcap"),
        ).write_parquet(feat_dir / f"{y}.parquet")


def test_build_from_drift(tmp_path: Path) -> None:
    _write_drift(tmp_path / "drift", [2019, 2020])
    both = panel.load(panel.build_from_drift(tmp_path / "drift", 2019, 2020, tmp_path / "c", 10))
    first = panel.load(panel.build_from_drift(tmp_path / "drift", 2019, 2019, tmp_path / "c", 10))

    # Causal adjustment: adding a later year (with a split) never changes earlier prices.
    n19 = first.dates.size
    cols = np.searchsorted(both.permnos, first.permnos)
    np.testing.assert_allclose(
        np.asarray(both.fields["close"])[:n19][:, cols],
        np.asarray(first.fields["close"]),
        rtol=1e-5,
        equal_nan=True,
    )

    # The split does not show up as a -50% move in adjusted prices.
    j = int(np.searchsorted(both.permnos, N - 1))
    assert both.permnos[j] == N - 1
    c = np.asarray(both.fields["close"])[:, j].astype(float)
    r = np.asarray(both.fields["returns"])[:, j].astype(float)
    np.testing.assert_allclose(c[1:] / c[:-1] - 1.0, r[1:], rtol=1e-4, atol=1e-6)

    # Delisted names keep their history and delisting return.
    k = int(np.searchsorted(both.permnos, N))
    assert both.permnos[k] == N
    rr = np.asarray(both.fields["returns"])[:, k]
    last = int(np.flatnonzero(np.isfinite(rr)).max())
    np.testing.assert_allclose(rr[last], -0.4, rtol=1e-6)

    # Universe: top 10 by prior-day market cap, nobody before 60 days of history.
    uni = np.asarray(both.universe)
    assert uni.sum(axis=1).max() <= 10
    assert not uni[:60].any()
    assert uni[200].sum() == 10


def test_universe_uses_prior_day_market_cap(tmp_path: Path) -> None:
    lf = pl.LazyFrame(
        {
            "permno": [1, 1, 1, 2, 2, 2],
            "date": [dt.date(2020, 1, d) for d in (2, 3, 6)] * 2,
            "ret": [0.0] * 6,
            "close": [10.0] * 6,
            "mktcap": [1.0, 1.0, 1.0, 0.5, 5.0, 5.0],  # permno 2 jumps on day 2
        }
    )
    old = (panel.MIN_HISTORY,)
    panel.MIN_HISTORY = 1
    try:
        out = panel._with_universe(lf, 1).collect().sort("permno", "date")
    finally:
        (panel.MIN_HISTORY,) = old
    member = dict(zip(zip(out["permno"], out["date"], strict=True), out["member"], strict=True))
    assert member[(1, dt.date(2020, 1, 3))] is True  # day 2 still ranks by day-1 cap
    assert member[(2, dt.date(2020, 1, 6))] is True  # the jump counts from the next day
