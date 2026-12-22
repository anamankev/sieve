"""Cross-market gaps: Shanghai against New York, gold, silver, copper (decision 32) and crude (33).

Each Shanghai trading day t, the dominant SHFE contract's settlement is converted to US dollars
per COMEX unit, stripped of China's VAT where the price carries it, and compared with the last
COMEX close and USD/CNY rate known before the Shanghai close. The log premium's deviation from
its trailing mean, scaled by its trailing standard deviation, is the signal. The test asks
whether it predicts COMEX returns from the next COMEX close, which a US-only trader can capture.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from sieve import metrics, stats
from sieve.registry import HoldoutToken

GRAMS_PER_OZ = 31.1034768
LB_PER_TONNE = 2204.62262185

# SHFE quote unit to COMEX unit: CNY/g and CNY/kg to USD/oz, CNY/t to USD/lb.
TO_COMEX_UNIT = {
    "crude": 1.0,  # INE CNY/bbl to NYMEX USD/bbl
    "gold": GRAMS_PER_OZ,
    "silver": GRAMS_PER_OZ / 1000.0,
    "copper": 1.0 / LB_PER_TONNE,
}
SHFE_VARIETY = {"gold": "AU", "silver": "AG", "copper": "CU", "crude": "SC"}
COMEX_TICKER = {"gold": "GC=F", "silver": "SI=F", "copper": "HG=F", "crude": "CL=F"}
METALS = ("gold", "silver", "copper")  # the primary test pools these
SECONDARY = ("crude",)  # INE medium sour against WTI: tested alone (decision 33)
COMMODITIES = METALS + SECONDARY
VAT_INCLUSIVE = {"gold": False, "silver": True, "copper": True, "crude": False}  # INE is bonded
# China's standard VAT rate on goods: 17% to 16% on 1 May 2018, to 13% on 1 April 2019.
VAT_STEPS = ((dt.date(2019, 4, 1), 0.13), (dt.date(2018, 5, 1), 0.16), (dt.date(1994, 1, 1), 0.17))

HORIZON = 5  # COMEX trading days held after entry
WINDOW = 250  # trailing Shanghai days for the premium's mean and standard deviation
CLIP = 2.0  # |z| cap for the position
COST_BPS = 2.0  # per unit of turnover; COMEX fees and half-spread are well under 1 bp

SPLITS = {
    "dev": (dt.date(2016, 1, 4), dt.date(2020, 12, 31)),
    "validation": (dt.date(2021, 2, 1), dt.date(2022, 12, 30)),
    "holdout": (dt.date(2023, 2, 1), dt.date(2026, 11, 30)),
}


# Decision 37: the crude rule, frozen after the holdout, is followed on Shanghai days from here on.
FORWARD_START = dt.date(2026, 12, 23)
FORWARD_FUTILITY = 250  # usable days: stop if the running t is negative
FORWARD_FINAL = 500  # usable days: the only day count at which the forward test is read


EVENTS = {  # dated policy events of decision 32; premium deviation is reported in [-5, +20] days
    "China gold import quota tightened": dt.date(2016, 12, 1),
    "China gold import quota halted": dt.date(2019, 5, 1),
    "China gold import quota tightened again": dt.date(2024, 8, 1),
    "China gold import quota expanded": dt.date(2025, 4, 1),
    "EO 14220 copper Section 232 probe": dt.date(2025, 2, 25),
    "Proclamation 10962 copper tariff": dt.date(2025, 7, 30),
    "CBP ruling N351466 gold bars": dt.date(2025, 7, 31),
    "Gold tariff exemption order": dt.date(2025, 9, 5),
    "China gold VAT reform": dt.date(2025, 11, 1),
    "China silver export licensing": dt.date(2026, 1, 1),
    "Section 232 copper modification": dt.date(2026, 4, 6),
}
EVENT_SPAN = (-5, 20)  # Shanghai trading days around the event


def vat_rate(day: dt.date) -> float:
    return next(rate for start, rate in VAT_STEPS if day >= start)


def dominant(shfe: pl.DataFrame, variety: str) -> pl.DataFrame:
    """The highest-open-interest contract of a variety each day (date, settle)."""
    return (
        shfe.filter(pl.col("variety") == variety)
        .filter(pl.col("settle") > 0)
        .sort(["date", "open_interest", "symbol"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .first()
        .select("date", "settle")
    )


def shanghai_usd(metal: str, settle: pl.Expr, usdcny: pl.Expr, day: pl.Expr) -> pl.Expr:
    """SHFE settlement in USD per COMEX unit, VAT removed where the quote includes it."""
    usd = settle / usdcny * TO_COMEX_UNIT[metal]
    if not VAT_INCLUSIVE[metal]:
        return usd
    vat = day.map_elements(vat_rate, return_dtype=pl.Float64)
    return usd / (1.0 + vat)


def gap_frame(
    metal: str, shfe: pl.DataFrame, comex: pl.DataFrame, fx: pl.DataFrame
) -> pl.DataFrame:
    """One row per Shanghai day: premium, its trailing z-score and the COMEX forward return.

    comex: date, close (one metal); fx: date, usdcny. Only COMEX and FX values dated strictly
    before the Shanghai day enter the premium; the forward return starts at the first COMEX
    close on or after it, which is later in absolute time than the Shanghai close.
    """
    sh = dominant(shfe, SHFE_VARIETY[metal]).sort("date")
    cx = comex.sort("date")
    known = cx.select(pl.col("date").alias("cx_date"), pl.col("close").alias("cx_prev"))
    fxk = fx.sort("date").select(pl.col("date").alias("fx_date"), "usdcny")
    df = (
        sh.with_columns((pl.col("date") - pl.duration(days=1)).alias("before"))
        .join_asof(known, left_on="before", right_on="cx_date", strategy="backward")
        .join_asof(fxk, left_on="before", right_on="fx_date", strategy="backward")
        .drop_nulls(["cx_prev", "usdcny"])
        .with_columns(
            shanghai_usd(metal, pl.col("settle"), pl.col("usdcny"), pl.col("date")).alias("sh_usd")
        )
        .with_columns((pl.col("sh_usd") / pl.col("cx_prev")).log().alias("premium"))
    )
    roll = pl.col("premium").shift(1).rolling_mean(WINDOW, min_samples=WINDOW)
    sd = pl.col("premium").shift(1).rolling_std(WINDOW, min_samples=WINDOW)
    df = df.with_columns(((pl.col("premium") - roll) / sd).alias("z"))
    out = outcomes(df["date"].to_list(), cx)
    return pl.concat([df, out.drop("date")], how="horizontal").select(
        "date", "settle", "usdcny", "cx_prev", "sh_usd", "premium", "z", *out.columns[1:]
    )


DAILY = [f"r{k}" for k in range(1, HORIZON + 1)]


def outcomes(days: list[dt.date], comex: pl.DataFrame) -> pl.DataFrame:
    """For each Shanghai day: the first COMEX close on or after it and the returns that follow.

    `fwd` is the HORIZON-day log return after entry; r1..r5 are the simple one-day returns inside
    it. Days around a non-positive price have no return (WTI, April 2020).
    """
    cx = comex.sort("date").with_row_index("i")
    entry = cx.select(pl.col("date").alias("entry_date"), pl.col("i").cast(pl.Int64).alias("ei"))
    df = pl.DataFrame({"date": days}, schema={"date": pl.Date}).join_asof(
        entry, left_on="date", right_on="entry_date", strategy="forward"
    )
    close = cx["close"].to_numpy().astype(float)
    close = np.where(close > 0, close, np.nan)
    i = df["ei"].to_numpy().astype(float)
    ok = np.isfinite(i) & (i + HORIZON < close.size)
    j = i[ok].astype(int)
    fwd = np.full(i.size, np.nan)
    fwd[ok] = np.log(close[j + HORIZON] / close[j])
    cols = {"fwd": fwd}
    for k, name in enumerate(DAILY, start=1):
        cols[name] = np.full(i.size, np.nan)
        cols[name][ok] = close[j + k] / close[j + k - 1] - 1.0
    return df.rename({"ei": "entry_i"}).with_columns(**{k: pl.Series(v) for k, v in cols.items()})


def in_period(df: pl.DataFrame, period: str) -> pl.DataFrame:
    a, b = SPLITS[period]
    return df.filter(pl.col("date").is_between(a, b))


def usable(frame: pl.DataFrame) -> pl.DataFrame:
    """Rows with a finite signal and outcome (end-of-sample returns are NaN, not null)."""
    return frame.drop_nulls(["z", "fwd"]).filter(
        pl.col("z").is_finite() & pl.col("fwd").is_finite()
    )


@dataclass(frozen=True)
class Test:
    mean: float
    t: float
    p_one_sided: float
    n: int


def _nw(x: np.ndarray) -> Test:
    n = int(np.isfinite(x).sum())
    mean, t, n = metrics.newey_west_t(x, metrics.hac_lags(HORIZON, max(n, 1)))
    p = stats.one_sided_p(t) if math.isfinite(t) else float("nan")
    return Test(mean, t, p, n)


def pooled_product(frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Daily cross-metal mean of z x forward return (the primary statistic's series)."""
    parts = [
        usable(f).select("date", (pl.col("z") * pl.col("fwd")).alias(m)) for m, f in frames.items()
    ]
    out = parts[0]
    for p in parts[1:]:
        out = out.join(p, on="date", how="full", coalesce=True)
    cols = list(frames)
    return out.sort("date").select("date", pl.mean_horizontal(cols).alias("x"))


def strategy(frame: pl.DataFrame) -> dict[str, float]:
    """Annualised Sharpe of trading COMEX on the clipped z-score, staggered over the horizon.

    Each signal adds a 1/HORIZON slice at clip(z)/CLIP, held for the HORIZON COMEX days after its
    entry close. Daily P&L is the summed position times that day's COMEX return, less COST_BPS
    per unit of position change. (Until decision 40 this scored each signal as a fifth of its
    five-day return, whose overlap hides volatility and roughly doubled the Sharpe.)
    """
    f = usable(frame)
    if f.height < 50:
        return {"days": float(f.height)}
    size = np.clip(f["z"].to_numpy(), -CLIP, CLIP) / CLIP / HORIZON
    first = f["entry_i"].to_numpy().astype(int)
    base = int(first.min()) + 1
    pos = np.zeros(int(first.max()) + HORIZON + 1 - base)
    ret = np.full(pos.size, np.nan)
    for k, name in enumerate(DAILY):
        np.add.at(pos, first + 1 + k - base, size)
        ret[first + 1 + k - base] = f[name].to_numpy()
    gross = pos * ret
    net = gross - np.abs(np.diff(pos, prepend=0.0)) * COST_BPS / 1e4

    def sr(r: np.ndarray) -> float:
        r = r[np.isfinite(r)]
        sd = float(r.std(ddof=1))
        return float(r.mean()) / sd * math.sqrt(252.0) if sd > 0 else float("nan")

    return {"days": float(f.height), "sharpe_gross": sr(gross), "sharpe_net": sr(net)}


def event_windows(frame: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Mean z before (days -5..-1) and after (0..+20) each event inside the frame's dates."""
    days = frame["date"].to_list()
    z = frame["z"].to_numpy()
    out: dict[str, dict[str, float]] = {}
    for name, when in EVENTS.items():
        i = next((k for k, d in enumerate(days) if d >= when), None)
        if i is None or i + EVENT_SPAN[0] < 0 or i + EVENT_SPAN[1] >= len(days):
            continue
        out[name] = {
            "z_before": float(np.nanmean(z[i + EVENT_SPAN[0] : i])),
            "z_after": float(np.nanmean(z[i : i + EVENT_SPAN[1] + 1])),
            "z_max_abs_after": float(np.nanmax(np.abs(z[i : i + EVENT_SPAN[1] + 1]))),
        }
    return out


def by_year(frame: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Premium level and dispersion per calendar year."""
    g = frame.group_by(pl.col("date").dt.year().alias("y")).agg(
        pl.col("premium").mean().alias("mean"), pl.col("premium").std().alias("sd")
    )
    return {
        str(r["y"]): {"mean": float(r["mean"]), "sd": float(r["sd"] or float("nan"))}
        for r in g.sort("y").iter_rows(named=True)
    }


def evaluate(
    frames: dict[str, pl.DataFrame], period: str, token: HoldoutToken | None = None
) -> dict[str, Any]:
    if period == "holdout" and token is None:
        raise PermissionError("the holdout needs a token from Registry.open_holdout()")
    win = {m: in_period(f, period) for m, f in frames.items()}
    pooled = {m: f for m, f in win.items() if m in METALS}
    primary = _nw(pooled_product(pooled)["x"].to_numpy())
    out: dict[str, Any] = {"period": period, "primary": primary.__dict__, "metals": {}}
    for m, f in win.items():
        g = usable(f)
        z, r = g["z"].to_numpy(), g["fwd"].to_numpy()
        slope = float(np.polyfit(z, r, 1)[0]) if g.height > 10 else float("nan")
        out["metals"][m] = {
            "days": g.height,
            "premium_mean": float(np.nanmean(f["premium"].to_numpy())) if f.height else None,
            "premium_sd": float(np.nanstd(f["premium"].to_numpy(), ddof=1))
            if f.height > 1
            else None,
            "product": _nw((g["z"] * g["fwd"]).to_numpy()).__dict__,
            "slope": slope,
            **strategy(g),
            "by_year": by_year(f),
            "events": event_windows(f),
        }
    return out


def forward_signals(frame: pl.DataFrame, logged: set[str]) -> list[dict[str, Any]]:
    """Signals dated on or after FORWARD_START that are not in the log yet."""
    f = frame.filter(pl.col("date") >= FORWARD_START).drop_nulls("z")
    return [
        {"date": r["date"].isoformat(), "z": r["z"], "premium": r["premium"]}
        for r in f.filter(pl.col("z").is_finite()).iter_rows(named=True)
        if r["date"].isoformat() not in logged
    ]


def forward_status(
    comex: pl.DataFrame, frame: pl.DataFrame, log: list[dict[str, Any]]
) -> dict[str, Any]:
    """Score every logged signal against the full COMEX series.

    The logged z is used, so later data revisions cannot alter it, and `frame` (recent Shanghai
    days only) serves just to measure such revisions. The futility rule looks at every count
    from FORWARD_FUTILITY up, so a stop, once reached, stays reached.
    """
    if not log:
        return {"signals": 0, "scored": 0, "status": "waiting for the first signal"}
    sig = pl.DataFrame(
        {
            "date": [dt.date.fromisoformat(r["date"]) for r in log],
            "z_logged": [float(r["z"]) for r in log],
        }
    ).sort("date")
    out = outcomes(sig["date"].to_list(), comex)
    x = sig["z_logged"].to_numpy() * out["fwd"].to_numpy()
    x = x[np.isfinite(x)]
    used = x[:FORWARD_FINAL]
    counts = range(FORWARD_FUTILITY, min(used.size, FORWARD_FINAL - 1) + 1)
    stop = next((n for n in counts if float(used[:n].mean()) < 0), None)
    test = _nw(used)
    if stop is not None:
        status = f"stopped for futility at {stop} scored days"
    elif used.size >= FORWARD_FINAL:
        status = "passed" if test.p_one_sided < 0.05 else "failed"
    else:
        status = "tracking: the running numbers are descriptive"
    now = sig.join(frame.select("date", "z"), on="date", how="inner")
    return {
        "signals": sig.height,
        "scored": int(x.size),
        "max_z_revision": (now["z"] - now["z_logged"]).abs().max(),
        "running": test.__dict__,
        "status": status,
    }
