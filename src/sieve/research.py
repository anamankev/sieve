"""Score a formula on one research period, and gate it.

`Score` is what the harness knows about a signal. `Score.for_prompt()` is the only view that
may reach the language model: a handful of rounded dev-period aggregates, nothing per-day and
nothing per-stock (WRDS data must not be loaded into AI tools).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sieve import backtest, dsl, metrics, stats
from sieve.ops import Array, _cs_rank
from sieve.panel import Panel
from sieve.registry import Period

HORIZONS = (1, 5, 21)  # days: next-day, weekly and monthly predictability
PRIMARY_HORIZON = 5  # the backtest holding period and the gating horizon
NOVELTY_MAX_CORR = 0.7  # reject signals this correlated with an accepted one: same bet twice
DEV_MIN_T = 2.0  # dev gate on the HAC t of the primary-horizon IC
DEV_MIN_NET_SHARPE = 0.0  # a signal must at least cover its costs in dev
PROMPT_DECIMALS = 3


@dataclass(frozen=True)
class Score:
    formula: str  # canonical spelling
    formula_id: str
    period: str
    ic: dict[int, metrics.ICSummary]
    backtest: backtest.BacktestSummary
    rank_autocorr: float
    p_value: float  # one-sided, primary horizon, HAC
    net_returns: Array = field(repr=False, compare=False)  # daily net, scored rows only

    def record(self) -> dict[str, object]:
        return {
            "formula": self.formula,
            "formula_id": self.formula_id,
            "period": self.period,
            "ic": {str(h): s.as_dict() for h, s in self.ic.items()},
            "backtest": self.backtest.as_dict(),
            "rank_autocorr": self.rank_autocorr,
            "p_value": self.p_value,
            "sharpe_daily_net": _daily_sharpe(self.net_returns),
        }

    def for_prompt(self) -> dict[str, float | str]:
        """Rounded dev aggregates for the agent. Refuses any other period."""
        if self.period != Period.DEV.value:
            raise PermissionError("only dev-period results may be shown to the model")
        p = self.ic[PRIMARY_HORIZON]
        r = round
        return {
            "formula": self.formula,
            "mean_ic_5d": r(p.mean_ic, PROMPT_DECIMALS + 1),
            "hac_t_5d": r(p.nw_t, 2),
            "mean_ic_1d": r(self.ic[1].mean_ic, PROMPT_DECIMALS + 1),
            "mean_ic_21d": r(self.ic[21].mean_ic, PROMPT_DECIMALS + 1),
            "net_sharpe": r(self.backtest.sharpe_net, 2),
            "gross_sharpe": r(self.backtest.sharpe_gross, 2),
            "daily_turnover": r(self.backtest.turnover_daily, PROMPT_DECIMALS),
        }


def _daily_sharpe(r: Array) -> float:
    sd = float(r.std(ddof=1)) if r.size > 1 else 0.0
    return float(r.mean()) / sd if sd > 0 else float("nan")


def compute_signal(node: dsl.Node, panel: Panel) -> Array:
    data = {f: panel.field(f) for f in dsl.fields_used(node)}
    sig = dsl.evaluate(node, data, np.asarray(panel.universe, dtype=bool))
    return np.where(panel.scored_mask(), sig, np.nan)


def score(node: dsl.Node, panel: Panel, period: Period) -> tuple[Score, Array]:
    sig = compute_signal(node, panel)
    mask = panel.scored_mask()
    ret = panel.field("returns")
    ppy = panel.periods_per_year
    ic = {h: metrics.ic_summary(sig, ret, mask, h, ppy) for h in HORIZONS}
    res = backtest.run(
        sig,
        ret,
        mask,
        panel.cost_inputs(),
        holding=PRIMARY_HORIZON,
        quantile=panel.quantile,
        aum=panel.aum,
        periods_per_year=ppy,
    )
    net = res.net[panel.first_scored + 1 :]
    s = Score(
        formula=dsl.canonical(node),
        formula_id=dsl.formula_id(node),
        period=period.value,
        ic=ic,
        backtest=res.summary(),
        rank_autocorr=metrics.rank_autocorrelation(sig, mask),
        p_value=stats.one_sided_p(ic[PRIMARY_HORIZON].nw_t),
        net_returns=net,
    )
    return s, sig


def daily_ranks(signal: Array, mask: np.ndarray) -> Array:
    """Cross-sectional ranks stored as float16 (rank precision 1e-3 is plenty for correlation)."""
    r = _cs_rank(np.ascontiguousarray(signal, dtype=np.float64), mask & np.isfinite(signal))
    return r.astype(np.float16)


def rank_correlation(ra: Array, rb: Array) -> float:
    """Mean daily correlation between two rank arrays."""
    c = metrics._row_pearson(
        np.asarray(ra, dtype=np.float64), np.asarray(rb, dtype=np.float64), metrics.MIN_IC_NAMES
    )
    return float(np.nanmean(c)) if np.isfinite(c).any() else float("nan")


def passes_dev(s: Score) -> bool:
    t = s.ic[PRIMARY_HORIZON].nw_t
    sr = s.backtest.sharpe_net
    return math.isfinite(t) and t >= DEV_MIN_T and math.isfinite(sr) and sr > DEV_MIN_NET_SHARPE
