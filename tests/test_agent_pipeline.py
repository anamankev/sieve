"""Agent loop with a scripted model, prompt boundary, and the validate -> holdout pipeline."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from sieve import panel, pipeline, report
from sieve.agent import loop, prompts
from sieve.factors import factor_alpha
from sieve.registry import HoldoutAlreadyUsedError, Period, Registry, Splits

SPLITS = Splits(
    dev=(dt.date(2010, 1, 1), dt.date(2011, 12, 31)),
    validation=(dt.date(2012, 2, 1), dt.date(2013, 6, 30)),
    holdout=(dt.date(2013, 8, 1), dt.date(2014, 6, 30)),
)

REPLY = """Here are ideas:
```json
[{"name": "liquidity", "formula": "Rank(turnover)", "hypothesis": "planted"},
 {"name": "dup", "formula": "rank( TURNOVER )", "hypothesis": "same formula"},
 {"name": "near_dup", "formula": "Rank(Log(turnover))", "hypothesis": "same ranks"},
 {"name": "bad", "formula": "Delay(close, -1)", "hypothesis": "peek"},
 {"name": "noise", "formula": "-TS_Return(close, 5)", "hypothesis": "reversal"}]
```"""


def _panel() -> panel.Panel:
    return panel.synthetic(n_days=1200, n_names=250, seed=9, planted_ic=0.05, persistence=0.95)


class Scripted:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def __call__(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return REPLY


async def test_loop_scores_logs_and_gates(tmp_path: Path) -> None:
    p = _panel()
    reg = Registry(tmp_path)
    llm = Scripted()
    st = await loop.discover(llm, p.window(Period.DEV, SPLITS), reg, iterations=2)
    assert [a.score.formula for a in st.accepted] == ["Rank(turnover)"]
    assert any(f == "Delay(close, -1)" and "window" in r for f, r in st.rejected)
    assert any(
        f == "Rank(Log(turnover))" and r == "duplicate of Rank(turnover)" for f, r in st.rejected
    )
    assert reg.n_trials(Period.DEV) == 3  # three distinct valid formulas, each logged once
    # Second prompt carries feedback, and every prompt passes the data boundary check.
    assert "Rank(turnover)" in llm.prompts[1]
    for text in llm.prompts:
        prompts.assert_prompt_safe(text)


def test_prompt_guard_rejects_data() -> None:
    with pytest.raises(prompts.UnsafePromptError):
        prompts.assert_prompt_safe("returns: " + ", ".join(f"{x:.6f}" for x in np.ones(5)))
    with pytest.raises(prompts.UnsafePromptError):
        prompts.assert_prompt_safe(" ".join(str(i) for i in range(1000)))
    prompts.assert_prompt_safe(prompts.build_prompt(5, [], [], "momentum"))


def test_parse_proposals_tolerates_prose_and_bad_items() -> None:
    got = prompts.parse_proposals('blah [{"formula": "Rank(close)"}, {"nope": 1}, 3] tail')
    assert [g.formula for g in got] == ["Rank(close)"]
    assert prompts.parse_proposals("no json here") == []
    reasoning = 'Format: [{"name": "x", "formula": "...", "hypothesis": "..."}] then [1, 2]'
    assert prompts.parse_proposals(reasoning) == []
    two = '[{"formula": "Rank(close)"}] draft ... final: [{"formula": "Rank(turnover)"}]'
    assert [g.formula for g in prompts.parse_proposals(two)] == ["Rank(turnover)"]


async def test_validate_combine_and_one_shot_holdout(tmp_path: Path) -> None:
    p = _panel()
    reg = Registry(tmp_path)
    cands = [
        pipeline.Candidate("Rank(turnover)", "planted"),
        pipeline.Candidate("Rank(TS_Mean(high, 20))", "noise"),
    ]
    res = pipeline.validate(cands, p.window(Period.VALIDATION, SPLITS), reg)
    assert [r.survives for r in res] == [True, False]
    combo = pipeline.combine(res)
    assert combo is not None and combo.formulas == ("Rank(turnover)",)
    rep = pipeline.run_holdout(combo, p, SPLITS, reg, "test")
    assert rep.period == "holdout" and rep.backtest.sharpe_net > 0
    assert json.loads((tmp_path / "holdout_seal.json").read_text())["signal_id"] == combo.id
    with pytest.raises(HoldoutAlreadyUsedError):
        pipeline.run_holdout(combo, p, SPLITS, reg, "again")


def test_validation_family_includes_past_tests(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    for i in range(50):  # fifty earlier validation tests that found nothing
        reg.log_trial({"period": "validation", "formula_id": f"old{i}", "p_value": 0.5})
    p = _panel()
    res = pipeline.validate(
        [pipeline.Candidate("Rank(turnover)", "planted")], p.window(Period.VALIDATION, SPLITS), reg
    )
    assert res[0].bh_discovery  # a strong signal still survives a larger family


def test_factor_alpha_separates_beta_from_alpha() -> None:
    rng = np.random.default_rng(0)
    f = rng.normal(0.0, 0.01, (2000, 6))
    pure_beta = 1.5 * f[:, 0] + rng.normal(0.0, 0.002, 2000)
    with_alpha = pure_beta + 0.0004
    a0, a1 = factor_alpha(pure_beta, f), factor_alpha(with_alpha, f)
    assert abs(a0.alpha_t) < 3 and abs(a0.betas["mktrf"] - 1.5) < 0.05
    assert a1.alpha_t > 5 and abs(a1.annual_alpha - 0.0004 * 252) < 0.02


async def test_report_renders_full_run(tmp_path: Path) -> None:
    p = _panel()
    reg = Registry(tmp_path / "registry")
    st = await loop.discover(Scripted(), p.window(Period.DEV, SPLITS), reg, iterations=1)
    cands = [pipeline.Candidate(a.score.formula, a.hypothesis) for a in st.accepted]
    (tmp_path / "candidates.json").write_text(json.dumps([c.__dict__ for c in cands]))
    res = pipeline.validate(cands, p.window(Period.VALIDATION, SPLITS), reg)
    (tmp_path / "validation.json").write_text(
        json.dumps(
            [
                {**r.score.record(), "bh_discovery": r.bh_discovery, "survives": r.survives}
                for r in res
            ]
        )
    )
    combo = pipeline.combine(res)
    assert combo is not None
    val_rep = pipeline.evaluate_combination(
        combo, p.window(Period.VALIDATION, SPLITS), Period.VALIDATION, reg
    )
    (tmp_path / "combination.json").write_text(
        json.dumps(
            {
                "id": combo.id,
                "formulas": combo.formulas,
                "weights": combo.weights,
                "validation_in_sample": val_rep.as_dict(),
            }
        )
    )
    hold = pipeline.run_holdout(combo, p, SPLITS, reg, "test")
    (tmp_path / "holdout.json").write_text(json.dumps(hold.as_dict()))
    md = report.render(tmp_path)
    assert "3 formulas tried on dev" in md
    assert "## Holdout (opened once)" in md and "FF5 + UMD alpha" in md
    assert "`Rank(turnover)`" in md


def test_rejected_model_constants_are_masked_not_fatal() -> None:
    text = prompts.build_prompt(
        5, [], [("Log(volume + 1e-6)", "constant 0.000001 has too many decimals")], "any"
    )
    prompts.assert_prompt_safe(text)
    assert "<const>" in text and "1e-6" not in text


def test_prompt_states_gate_and_leg_size() -> None:
    text = prompts.build_prompt(5, [], [], "any", quantile=0.2)
    prompts.assert_prompt_safe(text)
    assert "hac_t_5d >= 2.0" in text and "top 20%" in text


class Flaky(Scripted):
    """Fails like an overloaded provider on the first call, then answers."""

    async def __call__(self, system: str, user: str) -> str:
        if not self.prompts:
            self.prompts.append(user)
            raise httpx.ReadTimeout("overloaded")
        return await super().__call__(system, user)


async def test_provider_outage_pauses_instead_of_ending_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "OUTAGE_PAUSE_S", 0.0)
    reg = Registry(tmp_path)
    st = await loop.discover(Flaky(), _panel().window(Period.DEV, SPLITS), reg, iterations=2)
    assert [a.score.formula for a in st.accepted] == ["Rank(turnover)"]
    assert reg.n_trials(Period.DEV) == 3


async def test_persistent_outage_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "OUTAGE_PAUSE_S", 0.0)

    async def down(system: str, user: str) -> str:
        raise httpx.ConnectError("down")

    with pytest.raises(httpx.ConnectError):
        await loop.discover(
            down, _panel().window(Period.DEV, SPLITS), Registry(tmp_path), iterations=10
        )


async def test_spent_time_budget_stops_before_any_call(tmp_path: Path) -> None:
    llm = Scripted()
    reg = Registry(tmp_path)
    await loop.discover(llm, _panel().window(Period.DEV, SPLITS), reg, iterations=3, deadline=0.0)
    assert llm.prompts == [] and reg.n_trials(Period.DEV) == 0
