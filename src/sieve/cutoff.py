"""Decision 28: does an LLM agent's alpha depend on months its model saw in training?

Every formula an arm logged in dev, selected or not, is scored on each holdout window, oriented
by the sign of its dev IC. An arm's daily mean rank IC across its formulas is its signal
quality that day. Models with different training cutoffs are compared on the same days: if
memorized history helps, a model's edge over another is larger in months only it saw than in
months neither saw (a difference-in-differences, immune to a regime change at one date).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sieve import backtest, dsl, metrics, research
from sieve.metrics import hac_lags, newey_west_t
from sieve.ops import Array
from sieve.panel import Panel
from sieve.stats import one_sided_p, stationary_bootstrap_indices

D = dt.date
WINDOWS: dict[str, tuple[dt.date, dt.date]] = {
    "W1": (D(2024, 2, 1), D(2025, 1, 31)),  # seen by both models (decision 29)
    "W3": (D(2025, 2, 1), D(2025, 9, 30)),  # Nemotron only
    "gap": (D(2025, 10, 1), D(2026, 5, 31)),  # Nemotron post-training overlap: reported only
    "W4": (D(2026, 6, 1), D(2026, 11, 30)),  # seen by neither
}
TESTED = ("W1", "W3", "W4")
CUTOFF: dict[str, dt.date] = {
    "gemma4": D(2025, 1, 31),
    "nemotron": D(2025, 9, 30),
}
ARM_DIRS: dict[str, str] = {
    "gemma4": "runs/stocks-llm-rerun-cutoff-gemma4-26b",
    "nemotron": "runs/stocks-llm-rerun-cutoff-nemotron",
    "random-uniform": "runs/stocks-random-uniform",
    "random-matched": "runs/stocks-random-matched",
}
RANDOM_ARMS = ("random-uniform", "random-matched")
HORIZON = 5
BOOT = 2000
BLOCK = 21  # mean stationary-bootstrap block, in sessions


def seen(arm: str, window: str) -> bool:
    """Whether the arm's model was trained on text covering the whole window."""
    c = CUTOFF.get(arm)
    return c is not None and WINDOWS[window][1] <= c


@dataclass(frozen=True)
class Formula:
    node: dsl.Node
    sign: float  # +1 or -1: the direction its dev IC pointed
    passed: bool  # cleared the dev gate


def formulas(registry_dir: Path) -> list[Formula]:
    """Unique parsable dev formulas of a run, oriented by their dev 5-day mean IC."""
    out: dict[str, Formula] = {}
    path = registry_dir / "trials.jsonl"
    if not path.exists():
        return []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("period") != "dev" or t.get("formula_id") in out:
            continue
        ic = (t.get("ic") or {}).get(str(HORIZON)) or {}
        m = ic.get("mean_ic")
        if m is None or not math.isfinite(m) or m == 0:
            continue
        try:
            node = dsl.parse(t["formula"])
        except dsl.FormulaError:
            continue
        nw_t = ic.get("nw_t", float("nan"))
        sr = (t.get("backtest") or {}).get("sharpe_net", float("nan"))
        passed = bool(
            math.isfinite(nw_t) and nw_t >= research.DEV_MIN_T
            and math.isfinite(sr) and sr > research.DEV_MIN_NET_SHARPE
        )  # fmt: skip
        out[t["formula_id"]] = Formula(node, math.copysign(1.0, m), passed)
    return list(out.values())


def arm_daily_ic(panel: Panel, forms: list[Formula]) -> Array:
    """Mean oriented daily rank IC across an arm's formulas (NaN where none is scored)."""
    fwd = metrics.forward_returns(panel.field("returns"), HORIZON)
    mask = panel.scored_mask()
    total = np.zeros(panel.dates.size)
    count = np.zeros(panel.dates.size)
    for f in forms:
        ic = metrics.rank_ic(research.compute_signal(f.node, panel), fwd, mask) * f.sign
        ok = np.isfinite(ic)
        total[ok] += ic[ok]
        count[ok] += 1
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / count, np.nan)


def window_masks(dates: np.ndarray) -> dict[str, np.ndarray]:
    d = dates.astype("datetime64[D]")
    return {
        k: (d >= np.datetime64(a, "D")) & (d <= np.datetime64(b, "D"))
        for k, (a, b) in WINDOWS.items()
    }


def _mean_se(x: Array) -> tuple[float, float, int]:
    v = x[np.isfinite(x)]
    mean, t, n = newey_west_t(v, hac_lags(HORIZON, max(v.size, 1)))
    se = abs(mean / t) if math.isfinite(t) and t != 0 else float("nan")
    return mean, se, n


def did(
    gap: Array, masks: dict[str, np.ndarray], treated: tuple[str, ...], control: str
) -> dict[str, Any]:
    """Mean of a daily gap series over the treated windows minus its mean over the control
    window; windows do not overlap, so their Newey-West variances add."""
    tm = np.zeros(gap.size, dtype=bool)
    for w in treated:
        tm |= masks[w]
    m1, s1, n1 = _mean_se(gap[tm])
    m0, s0, n0 = _mean_se(gap[masks[control]])
    est = m1 - m0
    se = math.hypot(s1, s0)
    t = est / se if se > 0 else float("nan")
    return {
        "treated": list(treated), "control": control, "treated_mean": m1, "control_mean": m0,
        "estimate": est, "se": se, "t": t, "p_one_sided": one_sided_p(t) if math.isfinite(t)
        else 1.0, "days": [n1, n0],
    }  # fmt: skip


def _twfe_beta(cell: np.ndarray, seen_cell: np.ndarray) -> float:
    """OLS coefficient on `seen` with arm and window fixed effects over arm x window cells."""
    n_arm, n_win = cell.shape
    rows, y = [], []
    for i in range(n_arm):
        for j in range(n_win):
            if not math.isfinite(cell[i, j]):
                continue
            x = np.zeros(n_arm + n_win)  # arm dummies, window dummies but the first
            x[i] = 1.0
            if j > 0:
                x[n_arm + j] = 1.0
            rows.append(np.append(x[: n_arm + n_win], float(seen_cell[i, j])))
            y.append(cell[i, j])
    xm = np.array(rows)
    keep = np.flatnonzero(np.abs(xm).sum(axis=0) > 0)
    b = np.linalg.lstsq(xm[:, keep], np.array(y), rcond=None)[0]
    return float(b[-1]) if keep[-1] == xm.shape[1] - 1 else float("nan")


def twfe(ics: dict[str, Array], masks: dict[str, np.ndarray], seed: int = 0) -> dict[str, Any]:
    """Two-way fixed effects estimate of the seen-month premium with a stationary block
    bootstrap over days (all arms resampled on the same days)."""
    arms = list(ics)
    days = np.zeros(next(iter(ics.values())).size, dtype=bool)
    for w in TESTED:
        days |= masks[w]
    idx_days = np.flatnonzero(days)
    mat = np.column_stack([ics[a][idx_days] for a in arms])  # days x arms
    lab = np.full(idx_days.size, -1)
    for j, w in enumerate(TESTED):
        lab[masks[w][idx_days]] = j
    seen_cell = np.array([[seen(a, w) for w in TESTED] for a in arms])

    def cells(m: np.ndarray, labels: np.ndarray) -> np.ndarray:
        out = np.full((len(arms), len(TESTED)), np.nan)
        for j in range(len(TESTED)):
            rows = m[labels == j]
            if rows.size:
                with np.errstate(invalid="ignore"):
                    out[:, j] = np.nanmean(rows, axis=0)
        return out

    beta = _twfe_beta(cells(mat, lab), seen_cell)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(BOOT):
        ix = stationary_bootstrap_indices(idx_days.size, BLOCK, rng)
        boots.append(_twfe_beta(cells(mat[ix], lab[ix]), seen_cell))
    b = np.array(boots)
    se = float(np.nanstd(b))
    t = beta / se if se > 0 else float("nan")
    return {"beta_seen": beta, "se": se, "t": t,
            "p_one_sided": one_sided_p(t) if math.isfinite(t) else 1.0,
            "cells": {a: dict(zip(TESTED, map(float, row), strict=True))
                      for a, row in zip(arms, cells(mat, lab), strict=True)}}  # fmt: skip


def passer_sharpes(
    panel: Panel, forms: list[Formula], masks: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Annualised net Sharpe per window of the equal-weighted, dev-oriented dev-gate passers."""
    chosen = [f for f in forms if f.passed]
    if not chosen:
        return {"passers": 0}
    mask = panel.scored_mask()
    combo = np.zeros(mask.shape)
    for f in chosen:
        ranks = research.daily_ranks(research.compute_signal(f.node, panel) * f.sign, mask)
        combo += np.nan_to_num(ranks)
    combo = np.where(mask, combo / len(chosen), np.nan)
    res = backtest.run(
        combo, panel.field("returns"), mask, panel.cost_inputs(), holding=research.PRIMARY_HORIZON,
        quantile=panel.quantile, aum=panel.aum, periods_per_year=panel.periods_per_year,
    )  # fmt: skip
    out: dict[str, object] = {"passers": len(chosen)}
    for w, m in masks.items():
        r = res.net[m]
        sd = r.std(ddof=1) if r.size > 1 else float("nan")
        out[w] = float(r.mean() / sd * math.sqrt(panel.periods_per_year)) if sd > 0 else None
    return out


def evaluate(panel: Panel, forms: dict[str, list[Formula]]) -> dict[str, object]:
    """Decision 28's primary, secondary and placebo tests on a holdout panel."""
    masks = window_masks(panel.dates)
    ics = {a: arm_daily_ic(panel, f) for a, f in forms.items() if f}
    out: dict[str, object] = {
        "formulas": {a: len(f) for a, f in forms.items()},
        "window_means": {
            a: {w: _mean_se(ic[m])[0] for w, m in masks.items()} for a, ic in ics.items()
        },
    }
    if {"nemotron", "gemma4"} <= ics.keys():
        gap = ics["nemotron"] - ics["gemma4"]
        out["primary"] = did(gap, masks, ("W3",), "W4")
        out["both_seen_w1"] = did(gap, masks, ("W1",), "W4")
    rand = [ics[a] for a in RANDOM_ARMS if a in ics]
    if rand:
        with np.errstate(invalid="ignore"):
            null = np.nanmean(np.vstack(rand), axis=0)
        out["vs_random"] = {
            a: did(ics[a] - null, masks, tuple(w for w in TESTED if seen(a, w)), "W4")
            for a in CUTOFF
            if a in ics
        }
    if len(ics) >= 2:
        out["twfe"] = twfe(ics, masks)
    out["passers"] = {a: passer_sharpes(panel, f, masks) for a, f in forms.items() if f}
    return out


def dry_run(panel: Panel, forms: dict[str, list[Formula]]) -> dict[str, object]:
    """The same scoring on a non-holdout panel (validation): checks every arm end to end
    before the one-shot holdout read, without any window test."""
    out: dict[str, object] = {"formulas": {a: len(f) for a, f in forms.items()}}
    for a, f in forms.items():
        if f:
            mean, se, n = _mean_se(arm_daily_ic(panel, f))
            out[a] = {"mean_ic": mean, "se": se, "days": n}
    return out
