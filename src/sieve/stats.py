"""Multiple-testing control: the defence against an agent that mines until something passes.

- Benjamini, Y. and Hochberg, Y. (1995), JRSS B 57(1), 289-300: false discovery rate.
- Holm, S. (1979), Scand. J. Statistics 6(2), 65-70: family-wise error rate.
- Bailey, D. and Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio", J. Portfolio
  Management 40(5), 94-107.
- White, H. (2000), "A Reality Check for Data Snooping", Econometrica 68(5), 1097-1126, with the
  stationary bootstrap of Politis, D. and Romano, J. (1994), JASA 89(428), 1303-1313.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

from sieve.ops import Array

EULER_GAMMA = 0.5772156649015329


def benjamini_hochberg(pvalues: Array, q: float = 0.10) -> np.ndarray:
    """Boolean mask of discoveries at false discovery rate q (NaN p-values never pass)."""
    p = np.asarray(pvalues, dtype=np.float64)
    finite = np.isfinite(p)
    m = int(finite.sum())
    out = np.zeros(p.shape, dtype=bool)
    if m == 0:
        return out
    idx = np.flatnonzero(finite)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    thresh = q * np.arange(1, m + 1) / m
    below = p[order] <= thresh
    if below.any():
        k = int(np.flatnonzero(below).max())
        out[order[: k + 1]] = True
    return out


def holm(pvalues: Array, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(pvalues, dtype=np.float64)
    finite = np.isfinite(p)
    m = int(finite.sum())
    out = np.zeros(p.shape, dtype=bool)
    idx = np.flatnonzero(finite)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    for rank, i in enumerate(order):
        if p[i] > alpha / (m - rank):
            break
        out[i] = True
    return out


def two_sided_p(t: float) -> float:
    """Normal two-sided p-value of a (HAC) t-statistic."""
    return float(2.0 * sps.norm.sf(abs(t))) if math.isfinite(t) else float("nan")


def one_sided_p(t: float) -> float:
    """P-value for a positive effect: the formula fixes the sign, so the test is one-sided."""
    return float(sps.norm.sf(t)) if math.isfinite(t) else float("nan")


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum of n_trials Sharpe ratios under the null (per-period units)."""
    if n_trials < 2:
        return 0.0
    z1 = sps.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = sps.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(max(sharpe_variance, 0.0)) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def probabilistic_sharpe(returns: Array, benchmark_sr: float = 0.0) -> float:
    """P(true per-period Sharpe > benchmark_sr), adjusting for skew and kurtosis."""
    r = returns[np.isfinite(returns)]
    n = r.size
    if n < 30:
        return float("nan")
    sd = float(r.std(ddof=1))
    if sd <= 0:
        return float("nan")
    sr = float(r.mean()) / sd
    skew = float(sps.skew(r))
    kurt = float(sps.kurtosis(r, fisher=False))
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        return float("nan")
    return float(sps.norm.cdf((sr - benchmark_sr) * math.sqrt(n - 1) / math.sqrt(denom)))


def deflated_sharpe(returns: Array, n_trials: int, trial_sharpes: Array) -> float:
    """Probabilistic Sharpe against the expected best of n_trials noise strategies.

    trial_sharpes are the per-period Sharpe ratios of every strategy tried (including this one);
    their variance sets the scale of the expected maximum.
    """
    s = np.asarray(trial_sharpes, dtype=np.float64)
    s = s[np.isfinite(s)]
    var = float(s.var(ddof=1)) if s.size > 1 else 0.0
    return probabilistic_sharpe(returns, expected_max_sharpe(n_trials, var))


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of 0..n-1 in blocks of geometric length (wrapping around)."""
    if n < 1 or mean_block < 1:
        raise ValueError("need n >= 1 and mean_block >= 1")
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    restart = rng.random(n) < p
    fresh = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = fresh[i] if restart[i] else (idx[i - 1] + 1) % n
    return idx


def reality_check(
    excess: Array, n_boot: int = 1000, mean_block: float = 10.0, seed: int = 0
) -> float:
    """White's reality check p-value that the best of K strategies beats zero.

    excess: (days x strategies) daily returns in excess of the benchmark (zero for long-short).
    """
    x = np.where(np.isfinite(excess), excess, 0.0)
    n, k = x.shape
    if n < 30 or k < 1:
        return float("nan")
    means = x.mean(axis=0)
    stat = math.sqrt(n) * float(means.max())
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_boot):
        idx = stationary_bootstrap_indices(n, mean_block, rng)
        boot = math.sqrt(n) * float((x[idx].mean(axis=0) - means).max())
        exceed += boot >= stat
    return (exceed + 1) / (n_boot + 1)
