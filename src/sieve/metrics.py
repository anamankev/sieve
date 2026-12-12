"""Signal-quality statistics: forward returns, daily rank IC, and Newey-West inference.

Timing convention: a signal stamped on day t uses data through the close of t and is traded at
the close of t+1. Its forward return over horizon h therefore runs from the close of t+1 to the
close of t+1+h. Skipping a day keeps the score honest about execution delay.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numba as nb
import numpy as np

from sieve.ops import Array, Mask, _cs_rank

MIN_IC_NAMES = 30  # fewer names make a daily rank correlation too noisy to average
EXECUTION_LAG = 1  # days between the signal stamp and the trade
HAC_HORIZON_MULTIPLE = 3  # see hac_lags


def forward_returns(ret: Array, horizon: int, lag: int = EXECUTION_LAG) -> Array:
    """Compounded return from the close of t+lag to the close of t+lag+horizon.

    A missing daily return counts as zero: after a delisting the position is cash, and the
    delisting return itself is already in `ret` on the last trading day. That keeps delisted
    names in the sample instead of dropping their worst outcomes.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    t_len = ret.shape[0]
    logr = np.log1p(np.where(np.isfinite(ret), np.maximum(ret, -0.999999), 0.0))
    csum = np.vstack([np.zeros((1, ret.shape[1])), np.cumsum(logr, axis=0)])
    out = np.full(ret.shape, np.nan)
    last = t_len - lag - horizon
    if last > 0:
        start = np.arange(last) + lag + 1  # first return earned is on day t+lag+1
        out[:last] = np.expm1(csum[start + horizon - 1 + 1] - csum[start])
    return out


@nb.njit(parallel=True, cache=True)
def _row_pearson(a: Array, b: Array, min_names: int) -> Array:
    t_len, n = a.shape
    out = np.full(t_len, np.nan)
    for t in nb.prange(t_len):
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        m = 0
        for j in range(n):
            x = a[t, j]
            y = b[t, j]
            if np.isnan(x) or np.isnan(y):
                continue
            m += 1
            sx += x
            sy += y
            sxx += x * x
            syy += y * y
            sxy += x * y
        if m < min_names:
            continue
        cov = sxy - sx * sy / m
        vx = sxx - sx * sx / m
        vy = syy - sy * sy / m
        if vx > 1e-18 and vy > 1e-18:
            out[t] = cov / math.sqrt(vx * vy)
    return out


def rank_ic(signal: Array, fwd: Array, mask: Mask) -> Array:
    """Daily Spearman correlation between the signal and forward returns among universe names."""
    valid = mask & np.isfinite(signal) & np.isfinite(fwd)
    rs = _cs_rank(np.ascontiguousarray(signal, dtype=np.float64), valid)
    rf = _cs_rank(np.ascontiguousarray(fwd, dtype=np.float64), valid)
    return _row_pearson(rs, rf, MIN_IC_NAMES)


def newey_west_t(x: Array, lags: int) -> tuple[float, float, int]:
    """Mean, HAC t-statistic (Bartlett kernel) and sample size of a series, NaNs dropped.

    Newey, W. and West, K. (1987), Econometrica 55(3), 703-708.
    """
    v = x[np.isfinite(x)]
    n = v.size
    if n < max(10, 2 * lags + 2):
        return float("nan"), float("nan"), n
    mean = float(v.mean())
    e = v - mean
    s = float(e @ e) / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        s += 2.0 * w * float(e[k:] @ e[:-k]) / n
    se = math.sqrt(max(s, 0.0) / n)
    return mean, (mean / se if se > 0 else float("nan")), n


def hac_lags(horizon: int, n: int) -> int:
    """Lag length for overlapping-horizon series.

    Overlap makes the first horizon-1 autocovariances large. Bartlett weights shrink them, so a
    lag of horizon-1 underestimates the variance by about a quarter for a 5-day horizon. Three
    times the horizon keeps that bias near 5% (tests/test_metrics.py checks the test's size).
    Never below the Newey-West (1994) rule of thumb.
    """
    rule = math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))
    return max(HAC_HORIZON_MULTIPLE * horizon, rule, 1)


def rank_autocorrelation(signal: Array, mask: Mask, lag: int = 1) -> float:
    """Mean day-over-day correlation of cross-sectional ranks: high means low turnover."""
    r = _cs_rank(np.ascontiguousarray(signal, dtype=np.float64), mask & np.isfinite(signal))
    prev = np.full_like(r, np.nan)
    prev[lag:] = r[:-lag]
    ac = _row_pearson(r, prev, MIN_IC_NAMES)
    return float(np.nanmean(ac)) if np.isfinite(ac).any() else float("nan")


@dataclass(frozen=True)
class ICSummary:
    horizon: int
    mean_ic: float
    nw_t: float
    ic_ir_annual: float  # mean / std * sqrt(periods per year / horizon)
    hit_rate: float  # share of days with IC > 0
    n_days: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def ic_summary(
    signal: Array, ret: Array, mask: Mask, horizon: int, periods_per_year: int = 252
) -> ICSummary:
    ic = rank_ic(signal, forward_returns(ret, horizon), mask)
    v = ic[np.isfinite(ic)]
    mean, t, n = newey_west_t(ic, hac_lags(horizon, max(v.size, 1)))
    sd = float(v.std(ddof=1)) if v.size > 1 else float("nan")
    ir = mean / sd * math.sqrt(periods_per_year / horizon) if sd and sd > 0 else float("nan")
    hit = float((v > 0).mean()) if v.size else float("nan")
    return ICSummary(horizon, mean, t, ir, hit, n)
