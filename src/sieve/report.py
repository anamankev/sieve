"""Render a run directory into one Markdown research report (aggregates only)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sieve.registry import Registry

CAVEATS = (
    "Costs are modeled (spread estimates and square-root impact), not measured fills.",
    "Short borrow fees and locate failures are not charged.",
    "Weights drift between trades is ignored, which slightly understates turnover.",
    "Validation weights are in-sample for the combination; only the holdout is out of sample.",
)


def _f(x: Any, nd: int = 2, pct: bool = False) -> str:
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        return "–"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def _load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _strategy_table(rep: dict[str, Any]) -> list[str]:
    b, ic = rep["backtest"], rep["ic"]
    rows = [
        ("Mean 5-day rank IC", _f(ic["mean_ic"], 4)),
        ("HAC t-stat", _f(ic["nw_t"])),
        ("Net Sharpe ($50M)", _f(b["sharpe_net"])),
        ("Gross Sharpe", _f(b["sharpe_gross"])),
        ("Net annual return", _f(b["ann_return_net"], 1, pct=True)),
        ("Annual cost drag", _f(b["cost_drag_annual"], 1, pct=True)),
        ("Daily turnover", _f(b["turnover_daily"], 1, pct=True)),
        ("Max drawdown", _f(b["max_drawdown_net"], 1, pct=True)),
        ("Deflated Sharpe probability", _f(rep["deflated_sharpe"], 3)),
    ]
    fa = rep.get("factor_alpha")
    if fa:
        rows += [
            ("FF5 + UMD alpha (annual)", _f(fa["annual_alpha"], 1, pct=True)),
            ("Alpha HAC t-stat", _f(fa["alpha_t"])),
            ("Factor R²", _f(fa["r_squared"], 3)),
        ]
    out = ["| Metric | Value |", "| --- | --- |", *[f"| {k} | {v} |" for k, v in rows]]
    cap = rep.get("capacity_net_sharpe") or {}
    if cap:
        out += [
            "",
            "Capacity (net Sharpe by AUM): " + ", ".join(f"{k} → {_f(v)}" for k, v in cap.items()),
        ]
    return out


def render(runs: Path) -> str:
    reg = Registry(runs / "registry")
    trials = list(reg.trials())
    dev = [t for t in trials if t.get("period") == "dev"]
    cands = _load(runs / "candidates.json") or []
    val = _load(runs / "validation.json") or []
    combo = _load(runs / "combination.json")
    hold = _load(runs / "holdout.json")
    survivors = [v for v in val if v.get("survives")]

    lines = ["# sieve research report", ""]
    head = f"{len(dev)} formulas tried on dev, {len(cands)} passed the dev gate"
    head += f", {len(survivors)} of {len(val)} survived validation." if val else "."
    if hold:
        b = hold["backtest"]
        head += (
            f" Holdout: net Sharpe {_f(b['sharpe_net'])}, deflated Sharpe probability "
            f"{_f(hold['deflated_sharpe'], 3)}."
        )
    else:
        head += " Holdout still sealed."
    lines += [head, ""]

    lines += [
        "## Search (dev period)",
        "",
        "| Formula | IC 5d | HAC t | Net Sharpe |",
        "| --- | --- | --- | --- |",
    ]
    top = sorted(
        dev,
        key=lambda t: (
            t["backtest"]["sharpe_net"]
            if isinstance(t["backtest"]["sharpe_net"], float)
            and math.isfinite(t["backtest"]["sharpe_net"])
            else -1e9
        ),
        reverse=True,
    )[:10]
    for t in top:
        ic = t["ic"]["5"]
        lines.append(
            f"| `{t['formula']}` | {_f(ic['mean_ic'], 4)} | {_f(ic['nw_t'])} | "
            f"{_f(t['backtest']['sharpe_net'])} |"
        )
    lines.append("")

    if val:
        lines += [
            "## Validation (scored once; Benjamini–Hochberg q = 0.10 over all validation tests)",
            "",
            "| Formula | IC 5d | HAC t | p | BH | Net Sharpe | Survives |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for v in val:
            ic = v["ic"]["5"]
            lines.append(
                f"| `{v['formula']}` | {_f(ic['mean_ic'], 4)} | {_f(ic['nw_t'])} | "
                f"{_f(v['p_value'], 4)} | {'yes' if v['bh_discovery'] else 'no'} | "
                f"{_f(v['backtest']['sharpe_net'])} | {'**yes**' if v['survives'] else 'no'} |"
            )
        lines.append("")

    if combo:
        lines += ["## Frozen combination", "", f"Id `{combo['id']}`.", ""]
        lines += [
            f"- {w:.2f} × `{f}`" for f, w in zip(combo["formulas"], combo["weights"], strict=True)
        ]
        lines += ["", "Validation (in sample for the weights):", ""]
        lines += _strategy_table(combo["validation_in_sample"])
        lines.append("")

    if hold:
        lines += ["## Holdout (opened once)", "", *_strategy_table(hold), ""]

    lines += ["## Caveats", "", *[f"- {c}" for c in CAVEATS], ""]
    return "\n".join(lines)
