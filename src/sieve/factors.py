"""Alpha after known factors: is the edge new, or repackaged size, value, momentum?

The long-short book is dollar neutral and self-financing, so its daily return is regressed
directly on Fama-French five factors plus momentum (UMD), with Newey-West standard errors.
Factor file layout follows drift.research.load_factors
(WRDS ff.fivefactors_daily and ff.factors_daily).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from sieve.ops import Array

FACTOR_COLUMNS = ("mktrf", "smb", "hml", "rmw", "cma", "umd")
PERCENT_THRESHOLD = 0.2  # mean |daily market excess| above 0.2 means the file is in percent
TRADING_DAYS = 252


@dataclass(frozen=True)
class FactorAlpha:
    annual_alpha: float
    alpha_t: float  # Newey-West
    betas: dict[str, float]
    r_squared: float
    n_obs: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def load_factors(drift_raw: Path) -> pl.DataFrame:
    ff5 = pl.read_parquet(drift_raw / "ff5.parquet")
    ff3 = pl.read_parquet(drift_raw / "ff3.parquet")
    out = (
        ff5.select("date", "mktrf", "smb", "hml", "rmw", "cma")
        .join(ff3.select("date", "umd"), on="date", how="inner")
        .with_columns(pl.col("date").cast(pl.Date))
        .drop_nulls()
        .sort("date")
    )
    mean_abs = out["mktrf"].abs().mean()
    if isinstance(mean_abs, float) and mean_abs > PERCENT_THRESHOLD:
        out = out.with_columns(pl.col(*FACTOR_COLUMNS) / 100.0)
    return out


def factor_matrix(factors: pl.DataFrame, dates: np.ndarray) -> Array:
    """(T, 6) factor returns aligned to panel dates; NaN where a date has no factor row."""
    f_dates = factors["date"].to_numpy().astype("datetime64[D]")
    pos = np.searchsorted(f_dates, dates)
    ok = (pos < f_dates.size) & (f_dates[np.minimum(pos, f_dates.size - 1)] == dates)
    vals = factors.select(FACTOR_COLUMNS).to_numpy().astype(np.float64)
    out = np.full((dates.size, len(FACTOR_COLUMNS)), np.nan)
    out[ok] = vals[pos[ok]]
    return out


def ols_newey_west(y: Array, x: Array, lags: int) -> tuple[Array, Array, float]:
    """Coefficients (constant first), HAC t-stats, and R-squared."""
    n = y.size
    xc = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(xc, y, rcond=None)
    e = y - xc @ beta
    xtx_inv = np.linalg.inv(xc.T @ xc)
    xe = xc * e[:, None]
    s = xe.T @ xe
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        g = xe[k:].T @ xe[:-k]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(e @ e) / ss_tot if ss_tot > 0 else float("nan")
    return beta, t, r2


def factor_alpha(
    returns: Array,
    factor_returns: Array,
    names: tuple[str, ...] = FACTOR_COLUMNS,
    periods_per_year: int = TRADING_DAYS,
) -> FactorAlpha:
    ok = np.isfinite(returns) & np.isfinite(factor_returns).all(axis=1)
    y, x = returns[ok], factor_returns[ok]
    n = int(y.size)
    if n < 60:
        nan = float("nan")
        return FactorAlpha(nan, nan, {}, nan, n)
    lags = math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))
    beta, t, r2 = ols_newey_west(y, x, lags)
    return FactorAlpha(
        annual_alpha=float(beta[0]) * periods_per_year,
        alpha_t=float(t[0]),
        betas={f: float(b) for f, b in zip(names, beta[1:], strict=True)},
        r_squared=r2,
        n_obs=n,
    )
