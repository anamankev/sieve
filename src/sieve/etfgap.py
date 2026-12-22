"""EWJ against Nikkei futures and the yen (decision 38).

EWJ, the CME Nikkei future and the yen trust FXY are all priced at 16:00 New York time, hours
before Tokyo opens. The part of EWJ's daily return that the futures and the yen do not explain is
the gap; the test asks whether it reverses by the next New York open, after Tokyo has traded.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from sieve import metrics, stats
from sieve.registry import HoldoutToken

Array = npt.NDArray[np.float64]

WINDOW = 250  # prior US days in the fair-value regression
ENTRY = 1.0  # |z| at which the tradable rule takes a position
MIN_SIDE_COST = 1e-4  # one basis point per side
HALF_TICK = 0.005  # dollars
MAX_OVERNIGHT = 0.15  # larger absolute overnight returns are treated as bad prints
BASIS_DAYS = 20  # trailing days for the futures' mean distance from the Tokyo open
SPLIT_DAY, SPLIT = dt.date(2016, 11, 7), 4.0  # EWJ 1-for-4 reverse split

SPLITS = {
    "dev": (dt.date(2009, 1, 2), dt.date(2015, 12, 31)),
    "validation": (dt.date(2016, 1, 4), dt.date(2019, 12, 31)),
    "holdout": (dt.date(2020, 1, 2), dt.date(2026, 11, 30)),
}
TICKERS = ("EWJ", "NKD=F", "FXY", "SPY", "^N225", "EWY", "EWT")
# Name: (fund, regressors, local market or None). A tuple inside a regressor list is summed.
Spec = tuple[str, tuple[tuple[str, ...], ...], str | None]
PRIMARY: Spec = ("EWJ", (("NKD=F", "FXY"),), "^N225")
SECONDARY: dict[str, Spec] = {
    "EWJ on SPY and FXY": ("EWJ", (("SPY",), ("FXY",)), "^N225"),
    "EWY on SPY": ("EWY", (("SPY",),), None),
    "EWT on SPY": ("EWT", (("SPY",),), None),
}


def rolling_z(y: Array, x: Array, window: int = WINDOW) -> Array:
    """Residual of today's y from an OLS fit on the prior `window` rows, over that fit's SD."""
    n, k = x.shape
    full = np.column_stack([np.ones(n), x])
    out = np.full(n, np.nan)
    for t in range(window, n):
        a, b = full[t - window : t], y[t - window : t]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        coef, *_ = np.linalg.lstsq(a, b, rcond=None)
        e = b - a @ coef
        sd = math.sqrt(float(e @ e) / (window - k - 1))
        if sd > 0:
            out[t] = (y[t] - float(full[t] @ coef)) / sd
    return out


def side_cost(day: dt.date, close: float, fund: str) -> float:
    """Cost per side as a fraction: a basis point, or half a cent on the price then quoted."""
    quoted = close / SPLIT if fund == "EWJ" and day < SPLIT_DAY else close
    return max(MIN_SIDE_COST, HALF_TICK / quoted)


def frame(bars: pl.DataFrame, spec: Spec) -> pl.DataFrame:
    """One row per US day: the gap's z, the next overnight and day returns, and the cost."""
    fund, groups, local = spec
    names = [t for g in groups for t in g]
    px = bars.filter(pl.col("ticker") == fund).sort("date").select("date", "adj")
    for t in names:
        leg = bars.filter(pl.col("ticker") == t).select("date", pl.col("adj").alias(t))
        px = px.join(leg, on="date", how="inner")
    px = px.sort("date")
    ret = px.select("date", *[pl.col(c).log().diff().alias(c) for c in ["adj", *names]])
    y = ret["adj"].to_numpy().astype(float)
    x = np.column_stack([sum(ret[t].to_numpy().astype(float) for t in g) for g in groups])
    sig = pl.DataFrame({"date": px["date"], "z": rolling_z(y, x)})

    f = bars.filter(pl.col("ticker") == fund).sort("date")
    factor = pl.col("adj") / pl.col("close")
    f = f.with_columns(
        (pl.col("open") * factor).alias("aopen"),
        pl.col("open").is_between(pl.col("low") * 0.9999, pl.col("high") * 1.0001).alias("good"),
    ).with_columns(
        pl.col("date").shift(-1).alias("next_date"),
        (pl.col("aopen").shift(-1).log() - pl.col("adj").log()).alias("overnight"),
        (pl.col("adj").shift(-1).log() - pl.col("aopen").shift(-1).log()).alias("next_day"),
        pl.col("good").shift(-1).alias("next_good"),
    )
    f = f.filter(pl.col("next_good") & (pl.col("overnight").abs() <= MAX_OVERNIGHT))
    out = sig.join(f, on="date", how="inner").sort("date")
    cost = [side_cost(d, c, fund) for d, c in out.select("date", "close").iter_rows()]
    out = out.with_columns(pl.Series("side_cost", cost, dtype=pl.Float64))
    if local is not None:
        home = (
            bars.filter(pl.col("ticker") == local)
            .sort("date")
            .select(pl.col("date").alias("home_date"), pl.col("open").alias("home_open"))
        )
        out = (
            out.with_columns((pl.col("date") + pl.duration(days=1)).alias("after"))
            .join_asof(home, left_on="after", right_on="home_date", strategy="forward")
            .filter(pl.col("home_date") <= pl.col("next_date"))
        )
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias("home_open"))
    return out.filter(pl.col("z").is_not_null() & pl.col("z").is_finite()).select(
        "date", "z", "overnight", "next_day", "side_cost", "home_open"
    )


def test(x: Array) -> dict[str, float]:
    n = int(np.isfinite(x).sum())
    mean, t, n = metrics.newey_west_t(x, metrics.hac_lags(1, max(n, 1)))
    p = stats.one_sided_p(t) if math.isfinite(t) else float("nan")
    return {"mean": mean, "t": t, "p_one_sided": p, "n": n}


def trade(f: pl.DataFrame) -> dict[str, Any]:
    """The tradable rule: fade |z| >= ENTRY from the close to the next open, both sides paid."""
    z = f["z"].to_numpy()
    pos = np.where(np.abs(z) >= ENTRY, -np.sign(z), 0.0)
    gross = pos * f["overnight"].to_numpy()
    net = gross - 2.0 * np.abs(pos) * f["side_cost"].to_numpy()
    on = pos != 0
    sd = float(net.std(ddof=1)) if net.size > 1 else 0.0
    return {
        **test(net),
        "trades": int(on.sum()),
        "gross_bp_per_trade": float(gross[on].mean() * 1e4) if on.any() else None,
        "net_bp_per_trade": float(net[on].mean() * 1e4) if on.any() else None,
        "sharpe_net": float(net.mean()) / sd * math.sqrt(252.0) if sd > 0 else None,
    }


def tokyo_open(f: pl.DataFrame, bars: pl.DataFrame) -> dict[str, float]:
    """z against Tokyo's open relative to the futures; positive means the gap held information."""
    fut = bars.filter(pl.col("ticker") == "NKD=F").select("date", pl.col("close").alias("fut"))
    g = f.join(fut, on="date", how="inner").sort("date")
    b = (pl.col("home_open") / pl.col("fut")).log()
    g = g.with_columns(b.alias("b")).with_columns(
        (pl.col("b") - pl.col("b").shift(1).rolling_mean(BASIS_DAYS)).alias("move")
    )
    return test((g["z"] * g["move"]).to_numpy().astype(float))


def in_period(f: pl.DataFrame, period: str) -> pl.DataFrame:
    return f.filter(pl.col("date").is_between(*SPLITS[period]))


def evaluate(bars: pl.DataFrame, period: str, token: HoldoutToken | None = None) -> dict[str, Any]:
    if period == "holdout" and token is None:
        raise PermissionError("the holdout needs a token from Registry.open_holdout()")
    f = in_period(frame(bars, PRIMARY), period)

    def reversal(g: pl.DataFrame, col: str = "overnight") -> dict[str, float]:
        return test((-g["z"] * g[col]).to_numpy())

    years = f.group_by(pl.col("date").dt.year().alias("y"), maintain_order=True)
    primary, traded = reversal(f), trade(f)
    return {
        "period": period,
        "primary": primary,
        "trade": traded,
        "both_pass": primary["p_one_sided"] < 0.05 and traded["p_one_sided"] < 0.05,
        "secondary": {
            "entered at the next open": reversal(f, "next_day"),
            "Tokyo open against futures": tokyo_open(f, bars),
            **{k: reversal(in_period(frame(bars, s), period)) for k, s in SECONDARY.items()},
        },
        "by_year": {
            str(k[0]): {**reversal(g), "net_bp": trade(g)["net_bp_per_trade"]} for k, g in years
        },
    }
