"""After discovery: validate once, control false discoveries, combine, and test the holdout once.

Validation is fresh data for every candidate, because the agent only ever saw dev scores.
A candidate survives when it is a Benjamini-Hochberg discovery among all candidates promoted to
validation and is profitable after costs there. Survivors are combined with weights fitted on
validation; the combination is then tested exactly once on the holdout.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sieve import backtest, dsl, metrics, research, stats
from sieve.factors import FactorAlpha, factor_alpha
from sieve.ops import Array, cs_zscore
from sieve.panel import Panel
from sieve.registry import Period, Registry, Splits

FDR_Q = 0.10  # expected share of false discoveries we accept among survivors
DSR_LEVEL = 0.95  # deflated Sharpe probability a combined strategy must reach


@dataclass(frozen=True)
class Candidate:
    formula: str
    hypothesis: str


@dataclass(frozen=True)
class ValidationResult:
    candidate: Candidate
    score: research.Score
    bh_discovery: bool
    survives: bool


@dataclass(frozen=True)
class Combination:
    """Weighted average of cross-sectionally z-scored component signals."""

    formulas: tuple[str, ...]
    weights: tuple[float, ...]

    @property
    def id(self) -> str:
        blob = json.dumps([self.formulas, [round(w, 6) for w in self.weights]])
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def signal(self, p: Panel) -> Array:
        mask = np.asarray(p.universe, dtype=bool)
        total = np.zeros((p.dates.size, p.permnos.size))
        count = np.zeros_like(total)
        for f, w in zip(self.formulas, self.weights, strict=True):
            z = cs_zscore(research.compute_signal(dsl.parse(f), p), mask)
            ok = np.isfinite(z)
            total[ok] += w * z[ok]
            count[ok] += w
        with np.errstate(invalid="ignore", divide="ignore"):
            out = total / count
        return np.where(count > 0, out, np.nan)


def dev_trial_sharpes(registry: Registry) -> Array:
    return np.array(
        [t.get("sharpe_daily_net", np.nan) for t in registry.trials() if t.get("period") == "dev"],
        dtype=np.float64,
    )


def validate(
    candidates: Sequence[Candidate], val: Panel, registry: Registry
) -> list[ValidationResult]:
    """Score each candidate once on validation.

    Validation can be revisited after more discovery, so the FDR family is every validation
    test ever logged, not just this batch: re-running cannot launder a lucky draw.
    """
    prior = {
        t["formula_id"]: float(t["p_value"])
        for t in registry.trials()
        if t.get("period") == "validation" and "formula_id" in t
    }
    scores = []
    for c in candidates:
        s, _ = research.score(dsl.parse(c.formula), val, Period.VALIDATION)
        if s.formula_id not in prior:
            registry.log_trial({**s.record(), "hypothesis": c.hypothesis})
        prior.pop(s.formula_id, None)
        scores.append(s)
    family = np.array([s.p_value for s in scores] + list(prior.values()))
    found = stats.benjamini_hochberg(family, FDR_Q)[: len(scores)]
    out = []
    for c, s, d in zip(candidates, scores, found, strict=True):
        sr = s.backtest.sharpe_net
        out.append(ValidationResult(c, s, bool(d), bool(d) and math.isfinite(sr) and sr > 0))
    return out


def combine(results: Sequence[ValidationResult]) -> Combination | None:
    """Weights proportional to each survivor's validation HAC t-stat (all positive by survival)."""
    surv = [r for r in results if r.survives]
    if not surv:
        return None
    t = np.array([r.score.ic[research.PRIMARY_HORIZON].nw_t for r in surv])
    w = np.clip(t, 0.0, None)
    w = w / w.sum()
    return Combination(tuple(r.score.formula for r in surv), tuple(float(x) for x in w))


@dataclass(frozen=True)
class StrategyReport:
    period: str
    ic: metrics.ICSummary
    backtest: backtest.BacktestSummary
    deflated_sharpe: float  # against the expected best of all dev trials
    capacity: dict[str, float]  # net Sharpe at each AUM
    alpha: FactorAlpha | None  # net returns on FF5 + UMD

    def as_dict(self) -> dict[str, object]:
        return {
            "period": self.period,
            "ic": self.ic.as_dict(),
            "backtest": self.backtest.as_dict(),
            "deflated_sharpe": self.deflated_sharpe,
            "capacity_net_sharpe": self.capacity,
            "factor_alpha": None if self.alpha is None else self.alpha.as_dict(),
        }


CAPACITY_AUM = (1e7, 5e7, 2.5e8, 1e9)  # dollars


def evaluate_combination(
    combo: Combination, p: Panel, period: Period, registry: Registry
) -> StrategyReport:
    sig = combo.signal(p)
    sig = np.where(p.scored_mask(), sig, np.nan)
    mask, ret = p.scored_mask(), p.field("returns")
    costs = p.cost_inputs()
    cap = {}
    main = None
    for aum in CAPACITY_AUM:
        res = backtest.run(
            sig,
            ret,
            mask,
            costs,
            holding=research.PRIMARY_HORIZON,
            aum=aum,
            periods_per_year=p.periods_per_year,
        )
        cap[f"{aum:.0e}"] = res.summary().sharpe_net
        if aum == 5e7:
            main = res
    if main is None:  # pragma: no cover - 5e7 is in CAPACITY_AUM
        raise RuntimeError("reference AUM missing from CAPACITY_AUM")
    net = main.net[p.first_scored + 1 :]
    trials = dev_trial_sharpes(registry)
    dsr = stats.deflated_sharpe(net, max(len(trials), 1), trials)
    ic = metrics.ic_summary(sig, ret, mask, research.PRIMARY_HORIZON, p.periods_per_year)
    alpha = (
        None
        if p.factors is None
        else factor_alpha(
            net,
            np.asarray(p.factors)[p.first_scored + 1 :],
            p.factor_names,
            p.periods_per_year,
        )
    )
    return StrategyReport(period.value, ic, main.summary(), dsr, cap, alpha)


def run_holdout(
    combo: Combination, full: Panel, splits: Splits, registry: Registry, description: str
) -> StrategyReport:
    """Break the seal (once, ever) and evaluate the frozen combination on the holdout."""
    token = registry.open_holdout(combo.id, description)
    hold = full.window(Period.HOLDOUT, splits, token)
    report = evaluate_combination(combo, hold, Period.HOLDOUT, registry)
    registry.log_trial(
        {
            "period": "holdout",
            "combination_id": combo.id,
            "formulas": combo.formulas,
            "weights": combo.weights,
            **report.as_dict(),
        }
    )
    return report
