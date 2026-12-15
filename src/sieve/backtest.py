"""Daily long-short backtest of a cross-sectional signal, net of trading costs.

Portfolio: each day, go long the top quantile and short the bottom quantile of the signal among
universe names, equal weight, dollar neutral, gross exposure 2 (1 long, 1 short). To hold for
`holding` days without trading the whole book daily, the target is the average of the last
`holding` daily books (overlapping portfolios, Jegadeesh and Titman 1993).

Timing: the book built from the signal on day t is traded at the close of t+1 and earns returns
from day t+2. Costs are charged on the traded weight change.

Cost model (from drift.costs, same sources): half the estimated proportional spread (floor 2 bp,
50 bp when unknown), square-root impact Y * sigma * sqrt(traded dollars / ADV), and the SEC fee
on sales. Weight drift between trades is ignored, which slightly understates turnover. The cost
of a trade is capped at its full notional (MAX_UNIT_COST): when a delisting contract's dollar
volume collapses, the square-root law would otherwise charge many times the position's value.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from sieve.ops import Array, Mask, _cs_rank

TRADING_DAYS = 252
MIN_HALF_SPREAD = 0.0002  # 2 bp: typical large-cap quoted half-spread (drift.costs)
MISSING_HALF_SPREAD = 0.0050  # 50 bp: conservative charge when no estimate exists (drift.costs)
IMPACT_COEFFICIENT = 1.0  # Y in the square-root law; Toth et al. (2011) report order-one values
SEC_FEE_RATE = 0.0000278  # Section 31 fee on sales, FY2025 rate (drift.costs)
MAX_UNIT_COST = 1.0  # a trade can cost at most its own notional (decision 26)
MIN_LEG_NAMES = 10  # a leg with fewer names is a stock bet, not a signal test


@dataclass(frozen=True)
class CostInputs:
    spread: Array  # proportional spread estimate, known at the close of each day
    volatility: Array  # daily return volatility estimate
    adv: Array  # average daily dollar volume
    commission: float = 0.0  # per unit traded (Alpaca equities: 0; Binance taker: 0.001)
    short_fee_annual: float = 0.0  # financing on short notional (perp funding / borrow)
    sell_fee: float = SEC_FEE_RATE  # regulatory fee on sales (SEC for US equities)
    fixed_half_spread: float | None = None  # overrides the estimate where it is unreliable
    half_spread_at_ref: float | None = None  # liquidity model: half-spread at REF_ADV dollars


@dataclass(frozen=True)
class BacktestResult:
    gross: Array  # daily portfolio return before costs (dates aligned with the panel)
    net: Array  # daily return after costs
    turnover: Array  # daily one-way traded weight, sum |dw| / 2
    weights: Array  # held weights by day
    periods_per_year: int = TRADING_DAYS

    def summary(self) -> BacktestSummary:
        return summarize(self)


@dataclass(frozen=True)
class BacktestSummary:
    ann_return_gross: float
    ann_return_net: float
    ann_vol: float
    sharpe_gross: float
    sharpe_net: float
    max_drawdown_net: float
    turnover_daily: float
    cost_drag_annual: float
    n_days: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def quantile_book(signal: Array, mask: Mask, quantile: float = 0.1) -> Array:
    """Equal-weight long top / short bottom quantile; rows with too few names are flat."""
    if not 0.0 < quantile <= 0.5:
        raise ValueError("quantile must be in (0, 0.5]")
    r = _cs_rank(np.ascontiguousarray(signal, dtype=np.float64), mask & np.isfinite(signal))
    long_ = r > 1.0 - quantile
    short = r <= quantile
    n_long = long_.sum(axis=1, keepdims=True)
    n_short = short.sum(axis=1, keepdims=True)
    ok = (n_long >= MIN_LEG_NAMES) & (n_short >= MIN_LEG_NAMES)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(long_, 1.0 / n_long, 0.0) - np.where(short, 1.0 / n_short, 0.0)
    return np.where(ok, w, 0.0)


def smooth(book: Array, holding: int) -> Array:
    """Average of the last `holding` daily books (causal)."""
    if holding < 1:
        raise ValueError("holding must be at least 1")
    c = np.cumsum(np.vstack([np.zeros((1, book.shape[1])), book]), axis=0)
    out = np.empty_like(book)
    for t in range(book.shape[0]):
        lo = max(0, t + 1 - holding)
        out[t] = (c[t + 1] - c[lo]) / holding
    return out


REF_ADV = 1e8  # $100M a day
HALF_SPREAD_BOUNDS = (0.0001, 0.0025)  # 1 bp to 25 bp


def liquidity_half_spread(adv: Array, at_ref: float) -> Array:
    """Half-spread falling with the square root of dollar volume, clipped to sane bounds.

    Used instead of range-based estimators where those mostly measure volatility (they read
    AAPL's 2019 spread as ~40 bp against a quoted spread near 1 bp).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        h = at_ref * np.sqrt(REF_ADV / np.where(adv > 0, adv, np.nan))
    return np.where(np.isfinite(h), np.clip(h, *HALF_SPREAD_BOUNDS), MISSING_HALF_SPREAD)


def _estimated_half_spread(costs: CostInputs) -> Array:
    return np.where(
        np.isfinite(costs.spread),
        np.maximum(0.5 * costs.spread, MIN_HALF_SPREAD),
        MISSING_HALF_SPREAD,
    )


def trade_costs(dw: Array, aum: float, costs: CostInputs) -> Array:
    """Daily cost as a fraction of AUM for traded weights dw (days x securities)."""
    q = np.abs(dw)
    half = (
        np.full(dw.shape, costs.fixed_half_spread)
        if costs.fixed_half_spread is not None
        else liquidity_half_spread(costs.adv, costs.half_spread_at_ref)
        if costs.half_spread_at_ref is not None
        else _estimated_half_spread(costs)
    )
    has_liq = np.isfinite(costs.volatility) & np.isfinite(costs.adv) & (costs.adv > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        impact = np.where(
            has_liq,
            IMPACT_COEFFICIENT
            * costs.volatility
            * np.sqrt(q * aum / np.where(has_liq, costs.adv, 1.0)),
            MISSING_HALF_SPREAD,
        )
    fee = np.where(dw < 0, costs.sell_fee, 0.0)
    unit = np.minimum(half + impact + fee + costs.commission, MAX_UNIT_COST)
    return np.nansum(q * unit, axis=1)


def run(
    signal: Array,
    ret: Array,
    mask: Mask,
    costs: CostInputs,
    *,
    holding: int = 5,
    quantile: float = 0.1,
    aum: float = 50e6,
    periods_per_year: int = TRADING_DAYS,
) -> BacktestResult:
    """Backtest; `aum` sets the dollar size used by the impact term."""
    target = smooth(quantile_book(signal, mask, quantile), holding)
    held = np.zeros_like(target)
    held[1:] = target[:-1]  # trade at the close of t+1
    dw = np.diff(np.vstack([np.zeros((1, held.shape[1])), held]), axis=0)
    # Cost inputs are read on the trade day, which is known at that close.
    cost = trade_costs(dw, aum, costs)
    if costs.short_fee_annual > 0:
        cost = cost + np.maximum(-held, 0.0).sum(axis=1) * costs.short_fee_annual / periods_per_year
    r = np.where(np.isfinite(ret), ret, 0.0)
    gross = np.zeros(held.shape[0])
    gross[1:] = (held[:-1] * r[1:]).sum(axis=1)  # weights held from close t earn day t+1
    net = gross - cost
    return BacktestResult(gross, net, 0.5 * np.abs(dw).sum(axis=1), held, periods_per_year)


def _max_drawdown(r: Array) -> float:
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(wealth)
    return float((wealth / peak - 1.0).min()) if r.size else float("nan")


def summarize(res: BacktestResult) -> BacktestSummary:
    active = np.flatnonzero(np.abs(res.weights).sum(axis=1) > 0)
    if active.size < 2:
        nan = float("nan")
        return BacktestSummary(nan, nan, nan, nan, nan, nan, nan, nan, 0)
    sl = slice(active[0] + 1, None)  # first return day after the first held book
    g, n = res.gross[sl], res.net[sl]
    vol = float(n.std(ddof=1)) * math.sqrt(res.periods_per_year)

    def sharpe(x: Array) -> float:
        sd = float(x.std(ddof=1))
        return float(x.mean()) / sd * math.sqrt(res.periods_per_year) if sd > 0 else float("nan")

    return BacktestSummary(
        ann_return_gross=float(g.mean()) * res.periods_per_year,
        ann_return_net=float(n.mean()) * res.periods_per_year,
        ann_vol=vol,
        sharpe_gross=sharpe(g),
        sharpe_net=sharpe(n),
        max_drawdown_net=_max_drawdown(n),
        turnover_daily=float(res.turnover[sl].mean()),
        cost_drag_annual=float((g - n).mean()) * res.periods_per_year,
        n_days=int(g.size),
    )
