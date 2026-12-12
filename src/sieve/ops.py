"""Causal operators over (days x securities) float arrays.

Every operator here is causal: its value on day t depends only on rows 0..t of its inputs.
tests/test_ops.py checks this for every operator by truncating the inputs after t.
Missing values are NaN. A rolling window containing any NaN yields NaN (strict windows), so a
gap in the data can never be silently bridged with values from another period.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numba as nb
import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

MAX_WINDOW = 252  # one trading year: longer windows leave too few independent observations
MIN_CS_NAMES = 5  # cross-sectional statistics need a handful of names to mean anything
EPS = 1e-12  # guards divisions by an exactly-zero dispersion


# ---------------------------------------------------------------------------------------------
# Rolling kernels (per column, parallel over columns)
# ---------------------------------------------------------------------------------------------


@nb.njit(parallel=True, cache=True)
def _rolling_moments(x: Array, d: int, order: int) -> Array:
    """order 1: mean, 2: sample variance, 3: skewness. NaN unless the window is complete."""
    t_len, n = x.shape
    out = np.full((t_len, n), np.nan)
    for j in nb.prange(n):
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        nans = 0
        for t in range(t_len):
            v = x[t, j]
            if np.isnan(v):
                nans += 1
            else:
                s1 += v
                s2 += v * v
                s3 += v * v * v
            if t >= d:
                u = x[t - d, j]
                if np.isnan(u):
                    nans -= 1
                else:
                    s1 -= u
                    s2 -= u * u
                    s3 -= u * u * u
            if t >= d - 1 and nans == 0:
                m = s1 / d
                if order == 1:
                    out[t, j] = m
                    continue
                var_p = max(s2 / d - m * m, 0.0)
                if order == 2:
                    out[t, j] = var_p * d / (d - 1) if d > 1 else 0.0
                    continue
                if var_p > EPS:
                    m3 = s3 / d - 3.0 * m * s2 / d + 2.0 * m * m * m
                    out[t, j] = m3 / var_p**1.5
    return out


@nb.njit(parallel=True, cache=True)
def _rolling_comoment(x: Array, y: Array, d: int, corr: bool) -> Array:
    t_len, n = x.shape
    out = np.full((t_len, n), np.nan)
    for j in nb.prange(n):
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        nans = 0
        for t in range(t_len):
            a = x[t, j]
            b = y[t, j]
            if np.isnan(a) or np.isnan(b):
                nans += 1
            else:
                sx += a
                sy += b
                sxx += a * a
                syy += b * b
                sxy += a * b
            if t >= d:
                a0 = x[t - d, j]
                b0 = y[t - d, j]
                if np.isnan(a0) or np.isnan(b0):
                    nans -= 1
                else:
                    sx -= a0
                    sy -= b0
                    sxx -= a0 * a0
                    syy -= b0 * b0
                    sxy -= a0 * b0
            if t >= d - 1 and nans == 0:
                cov = sxy / d - (sx / d) * (sy / d)
                if not corr:
                    out[t, j] = cov * d / (d - 1) if d > 1 else 0.0
                else:
                    vx = sxx / d - (sx / d) ** 2
                    vy = syy / d - (sy / d) ** 2
                    if vx > EPS and vy > EPS:
                        out[t, j] = min(max(cov / np.sqrt(vx * vy), -1.0), 1.0)
    return out


@nb.njit(parallel=True, cache=True)
def _rolling_window_op(x: Array, d: int, kind: int) -> Array:
    """kind 0 min, 1 max, 2 days since min, 3 days since max, 4 rank of today, 5 linear decay."""
    t_len, n = x.shape
    out = np.full((t_len, n), np.nan)
    wsum = d * (d + 1) / 2.0
    for j in nb.prange(n):
        last_nan = -1
        for t in range(t_len):
            if np.isnan(x[t, j]):
                last_nan = t
            if t < d - 1 or last_nan > t - d:
                continue
            lo = t - d + 1
            if kind <= 3:
                best = x[lo, j]
                arg = lo
                for k in range(lo + 1, t + 1):
                    v = x[k, j]
                    if (kind % 2 == 0 and v <= best) or (kind % 2 == 1 and v >= best):
                        best = v
                        arg = k
                out[t, j] = best if kind <= 1 else float(t - arg)
            elif kind == 4:
                cur = x[t, j]
                below = 0.0
                for k in range(lo, t + 1):
                    v = x[k, j]
                    if v < cur:
                        below += 1.0
                    elif v == cur:
                        below += 0.5
                out[t, j] = below / d
            else:
                acc = 0.0
                for k in range(lo, t + 1):
                    acc += x[k, j] * (k - lo + 1)
                out[t, j] = acc / wsum
    return out


@nb.njit(parallel=True, cache=True)
def _ema(x: Array, alpha: float) -> Array:
    t_len, n = x.shape
    out = np.full((t_len, n), np.nan)
    for j in nb.prange(n):
        state = np.nan
        for t in range(t_len):
            v = x[t, j]
            if np.isnan(v):
                continue
            state = v if np.isnan(state) else alpha * v + (1.0 - alpha) * state
            out[t, j] = state
    return out


@nb.njit(parallel=True, cache=True)
def _cs_rank(x: Array, mask: Mask) -> Array:
    """Cross-sectional percentile rank in (0, 1] among valid names; ties get the average rank."""
    t_len, n = x.shape
    out = np.full((t_len, n), np.nan)
    for t in nb.prange(t_len):
        idx = np.empty(n, dtype=np.int64)
        m = 0
        for j in range(n):
            if mask[t, j] and not np.isnan(x[t, j]):
                idx[m] = j
                m += 1
        if m < MIN_CS_NAMES:
            continue
        vals = np.empty(m)
        for k in range(m):
            vals[k] = x[t, idx[k]]
        order = np.argsort(vals, kind="mergesort")
        k = 0
        while k < m:
            k2 = k
            while k2 + 1 < m and vals[order[k2 + 1]] == vals[order[k]]:
                k2 += 1
            r = (k + k2) / 2.0 + 1.0
            for q in range(k, k2 + 1):
                out[t, idx[order[q]]] = r / m
            k = k2 + 1
    return out


# ---------------------------------------------------------------------------------------------
# Operator library
# ---------------------------------------------------------------------------------------------


def _window(d: float) -> int:
    w = int(d)
    if w != d or not 1 <= w <= MAX_WINDOW:
        raise ValueError(f"window must be an integer in [1, {MAX_WINDOW}], got {d}")
    return w


def _f(x: Array) -> Array:
    return np.ascontiguousarray(x, dtype=np.float64)


def _safe_div(a: Array, b: Array) -> Array:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def _cs_valid(x: Array, mask: Mask) -> Mask:
    return mask & np.isfinite(x)


def _cs_stat(x: Array, mask: Mask) -> tuple[Array, Array, Mask]:
    valid = _cs_valid(x, mask)
    xv = np.where(valid, x, np.nan)
    count = valid.sum(axis=1)
    ok = count >= MIN_CS_NAMES
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(np.where(ok[:, None], xv, 0.0), axis=1)
        std = np.nanstd(np.where(ok[:, None], xv, 0.0), axis=1, ddof=1)
    return mean, std, valid & ok[:, None]


def cs_zscore(x: Array, mask: Mask) -> Array:
    mean, std, valid = _cs_stat(x, mask)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (x - mean[:, None]) / np.where(std > EPS, std, np.nan)[:, None]
    return np.where(valid, z, np.nan)


def cs_demean(x: Array, mask: Mask) -> Array:
    mean, _, valid = _cs_stat(x, mask)
    return np.where(valid, x - mean[:, None], np.nan)


def cs_winsorize(x: Array, mask: Mask, k: float) -> Array:
    """Clip each day's values to mean +/- k cross-sectional standard deviations."""
    if not 1.0 <= k <= 10.0:
        raise ValueError("winsorize k must be in [1, 10] standard deviations")
    mean, std, valid = _cs_stat(x, mask)
    lo = (mean - k * std)[:, None]
    hi = (mean + k * std)[:, None]
    return np.where(valid, np.clip(x, lo, hi), np.nan)


def cs_scale(x: Array, mask: Mask) -> Array:
    """Scale each day so that absolute values sum to one (a unit-gross portfolio)."""
    valid = _cs_valid(x, mask)
    gross = np.where(valid, np.abs(x), 0.0).sum(axis=1)
    return np.where(valid, _safe_div(x, np.where(gross > EPS, gross, np.nan)[:, None]), np.nan)


def ts_delay(x: Array, d: float) -> Array:
    w = _window(d)
    out = np.full_like(x, np.nan)
    out[w:] = x[:-w]
    return out


def ts_zscore(x: Array, d: float) -> Array:
    w = _window(d)
    if w < 2:
        raise ValueError("TS_Zscore needs a window of at least 2")
    mean = _rolling_moments(_f(x), w, 1)
    std = np.sqrt(_rolling_moments(_f(x), w, 2))
    return _safe_div(x - mean, std)


def ts_beta(y: Array, x: Array, d: float) -> Array:
    """Rolling OLS slope of y on x."""
    w = _window(d)
    if w < 3:
        raise ValueError("TS_Beta needs a window of at least 3")
    cov = _rolling_comoment(_f(y), _f(x), w, False)
    var = _rolling_moments(_f(x), w, 2)
    return _safe_div(cov, var)


def _signed_log(x: Array) -> Array:
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass(frozen=True)
class Operator:
    name: str
    n_arrays: int  # leading array arguments
    n_scalars: int  # trailing scalar arguments (windows or constants)
    fn: Callable[..., Array]
    needs_mask: bool
    doc: str


def _ts(kernel_kind: int) -> Callable[[Array, float], Array]:
    return lambda x, d: _rolling_window_op(_f(x), _window(d), kernel_kind)


OPERATORS: dict[str, Operator] = {
    op.name.upper(): op
    for op in [
        # elementwise
        Operator("Abs", 1, 0, np.abs, False, "absolute value"),
        Operator("Sign", 1, 0, np.sign, False, "sign: -1, 0 or 1"),
        Operator("Log", 1, 0, _signed_log, False, "sign(x)*log(1+|x|), defined for all x"),
        Operator("Sqrt", 1, 0, lambda x: np.sign(x) * np.sqrt(np.abs(x)), False, "signed sqrt"),
        Operator("Inv", 1, 0, lambda x: _safe_div(np.ones_like(x), x), False, "1/x"),
        Operator("Power", 1, 1, lambda x, p: np.sign(x) * np.abs(x) ** p, False, "signed |x|^p"),
        Operator("Clip", 1, 2, np.clip, False, "clip to [lo, hi]"),
        Operator("Max", 2, 0, np.fmax, False, "elementwise max"),
        Operator("Min", 2, 0, np.fmin, False, "elementwise min"),
        Operator(
            "If_Then_Else",
            3,
            0,
            lambda c, a, b: np.where(np.isnan(c), np.nan, np.where(c > 0, a, b)),
            False,
            "a where cond > 0 else b",
        ),
        # time series
        Operator("Delay", 1, 1, ts_delay, False, "value d days ago (d >= 1)"),
        Operator("TS_Delta", 1, 1, lambda x, d: x - ts_delay(x, d), False, "x - Delay(x, d)"),
        Operator(
            "TS_Return",
            1,
            1,
            lambda x, d: _safe_div(x, ts_delay(x, d)) - 1.0,
            False,
            "x / Delay(x, d) - 1",
        ),
        Operator(
            "TS_Mean", 1, 1, lambda x, d: _rolling_moments(_f(x), _window(d), 1), False, "mean"
        ),
        Operator(
            "TS_Sum",
            1,
            1,
            lambda x, d: _rolling_moments(_f(x), _window(d), 1) * _window(d),
            False,
            "sum over the window",
        ),
        Operator(
            "TS_Std",
            1,
            1,
            lambda x, d: np.sqrt(_rolling_moments(_f(x), _window(d), 2)),
            False,
            "sample standard deviation",
        ),
        Operator(
            "TS_Skew", 1, 1, lambda x, d: _rolling_moments(_f(x), _window(d), 3), False, "skewness"
        ),
        Operator("TS_Zscore", 1, 1, ts_zscore, False, "(x - TS_Mean) / TS_Std"),
        Operator("TS_Min", 1, 1, _ts(0), False, "rolling minimum"),
        Operator("TS_Max", 1, 1, _ts(1), False, "rolling maximum"),
        Operator("TS_Argmin", 1, 1, _ts(2), False, "days since the window minimum"),
        Operator("TS_Argmax", 1, 1, _ts(3), False, "days since the window maximum"),
        Operator("TS_Rank", 1, 1, _ts(4), False, "percentile of today within the window"),
        Operator("Decay_Linear", 1, 1, _ts(5), False, "linearly weighted mean, newest heaviest"),
        Operator(
            "EMA",
            1,
            1,
            lambda x, d: _ema(_f(x), 2.0 / (_window(d) + 1.0)),
            False,
            "exponential moving average with span d",
        ),
        Operator(
            "TS_Corr",
            2,
            1,
            lambda x, y, d: _rolling_comoment(_f(x), _f(y), _window(d), True),
            False,
            "rolling correlation",
        ),
        Operator(
            "TS_Cov",
            2,
            1,
            lambda x, y, d: _rolling_comoment(_f(x), _f(y), _window(d), False),
            False,
            "rolling covariance",
        ),
        Operator("TS_Beta", 2, 1, ts_beta, False, "rolling OLS slope of x on y"),
        # cross-sectional (computed among the day's universe members only)
        Operator("Rank", 1, 0, lambda x, m: _cs_rank(_f(x), m), True, "cross-sectional rank"),
        Operator("CS_Zscore", 1, 0, cs_zscore, True, "cross-sectional z-score"),
        Operator("CS_Demean", 1, 0, cs_demean, True, "subtract the cross-sectional mean"),
        Operator("Winsorize", 1, 1, cs_winsorize, True, "clip to mean +/- k cross-sectional sd"),
        Operator("Scale", 1, 0, cs_scale, True, "scale to unit gross exposure"),
    ]
}

BINARY: dict[str, Callable[..., Array]] = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": _safe_div,
    ">": lambda a, b: np.where(np.isnan(a) | np.isnan(b), np.nan, (a > b).astype(np.float64)),
    "<": lambda a, b: np.where(np.isnan(a) | np.isnan(b), np.nan, (a < b).astype(np.float64)),
}


def describe_operators() -> str:
    """Operator reference for the LLM prompt: signatures and one-line meanings, no data."""
    lines = []
    for op in OPERATORS.values():
        args = ", ".join(["x", "y", "z"][: op.n_arrays] + ["d", "k", "j"][: op.n_scalars])
        lines.append(f"{op.name}({args}): {op.doc}")
    return "\n".join(lines)
