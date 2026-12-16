from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sieve import cutoff, panel


def _days() -> np.ndarray:
    d = np.arange(np.datetime64("2024-01-02"), np.datetime64("2026-12-01"), dtype="datetime64[D]")
    return d[np.is_busday(d)]


def test_seen_follows_each_models_cutoff() -> None:
    assert [cutoff.seen("gemma3", w) for w in cutoff.TESTED] == [True, False, False, False]
    assert [cutoff.seen("gemma4", w) for w in cutoff.TESTED] == [True, True, False, False]
    assert [cutoff.seen("nemotron", w) for w in cutoff.TESTED] == [True, True, True, False]
    assert not any(cutoff.seen("random-uniform", w) for w in cutoff.TESTED)


def _trial(fid: str, formula: str, ic: float, t: float = 1.0, sr: float = 0.1) -> dict:
    return {
        "period": "dev", "formula_id": fid, "formula": formula,
        "ic": {"5": {"mean_ic": ic, "nw_t": t}}, "backtest": {"sharpe_net": sr},
    }  # fmt: skip


def test_formulas_are_unique_parsable_and_oriented(tmp_path: Path) -> None:
    rows = [
        _trial("a", "turnover", -0.01, t=-2.5),
        _trial("a", "turnover", -0.01),  # logged twice: counted once
        _trial("b", "CS_Zscore(close)", 0.02, t=2.4, sr=0.3),  # passes the dev gate
        _trial("c", "not a formula ((", 0.02),
        _trial("d", "close", 0.0),  # no direction
        {**_trial("e", "close", 0.01), "period": "validation"},
    ]
    (tmp_path / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    got = cutoff.formulas(tmp_path)
    assert [(f.sign, f.passed) for f in got] == [(-1.0, False), (1.0, True)]


def test_arm_ic_sees_a_planted_signal_in_its_oriented_direction() -> None:
    p = panel.synthetic(n_days=400, n_names=150, planted_ic=0.1, seed=3)
    node = cutoff.dsl.parse("turnover")
    up = cutoff.arm_daily_ic(p, [cutoff.Formula(node, 1.0, False)])
    down = cutoff.arm_daily_ic(p, [cutoff.Formula(node, -1.0, False)])
    assert np.nanmean(up) > 0.03 and np.nanmean(down) < -0.03


def test_did_recovers_a_premium_confined_to_treated_windows() -> None:
    days = _days()
    masks = cutoff.window_masks(days)
    rng = np.random.default_rng(0)
    gap = rng.normal(0, 0.02, days.size)
    gap[masks["W2"] | masks["W3"]] += 0.03
    r = cutoff.did(gap, masks, ("W2", "W3"), "W4")
    assert abs(r["estimate"] - 0.03) < 0.01 and r["t"] > 3
    flat = cutoff.did(rng.normal(0, 0.02, days.size), masks, ("W2", "W3"), "W4")
    assert abs(flat["t"]) < 3


def test_twfe_finds_the_seen_premium_and_ignores_arm_levels(monkeypatch) -> None:
    monkeypatch.setattr(cutoff, "BOOT", 200)
    days = _days()
    masks = cutoff.window_masks(days)
    rng = np.random.default_rng(1)
    level = {"gemma3": 0.01, "gemma4": -0.005, "nemotron": 0.02, "random-uniform": 0.0}
    ics = {}
    for arm, lv in level.items():
        x = lv + rng.normal(0, 0.02, days.size)
        for w in cutoff.TESTED:
            if cutoff.seen(arm, w):
                x[masks[w]] += 0.015
        ics[arm] = x
    r = cutoff.twfe(ics, masks)
    assert abs(r["beta_seen"] - 0.015) < 0.006 and r["t"] > 2.5
