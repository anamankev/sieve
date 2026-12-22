"""Holdout seal, period windows, scoring and the model data boundary."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from sieve import dsl, etfgap, gaps, panel, research
from sieve.cli import load_env
from sieve.registry import (
    OPENED,
    HoldoutAlreadyUsedError,
    Period,
    Registry,
    Splits,
    refuse_if_opened,
)

SPLITS = Splits(
    dev=(dt.date(2010, 1, 1), dt.date(2011, 12, 31)),
    validation=(dt.date(2012, 2, 1), dt.date(2012, 12, 31)),
    holdout=(dt.date(2013, 2, 1), dt.date(2013, 12, 31)),
)


def test_holdout_opens_once(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    reg.open_holdout("abc", "combined signal v1")
    with pytest.raises(HoldoutAlreadyUsedError):
        Registry(tmp_path).open_holdout("def", "try again")


def test_embargo_is_enforced() -> None:
    with pytest.raises(ValueError):
        Splits(
            dev=(dt.date(2010, 1, 1), dt.date(2011, 12, 31)),
            validation=(dt.date(2012, 1, 2), dt.date(2012, 12, 31)),
        )


def test_windows_and_holdout_token(tmp_path: Path) -> None:
    p = panel.synthetic(n_days=1100, n_names=60, seed=0)
    dev = p.window(Period.DEV, SPLITS)
    assert dev.first_scored == 0  # the synthetic panel starts on the dev start date
    val = p.window(Period.VALIDATION, SPLITS)
    assert val.first_scored == panel.WARMUP_DAYS
    assert val.dates[val.first_scored] >= np.datetime64("2012-02-01")
    assert val.dates[-1] <= np.datetime64("2012-12-31")
    with pytest.raises(PermissionError):
        p.window(Period.HOLDOUT, SPLITS)
    token = Registry(tmp_path).open_holdout("x", "test")
    assert p.window(Period.HOLDOUT, SPLITS, token).dates[-1] <= np.datetime64("2013-12-31")


def test_score_planted_vs_noise() -> None:
    p = panel.synthetic(n_days=700, n_names=300, seed=6, planted_ic=0.05, persistence=0.95)
    good, _ = research.score(dsl.parse("Rank(turnover)"), p, Period.DEV)
    bad, _ = research.score(dsl.parse("Rank(TS_Mean(high, 20))"), p, Period.DEV)
    assert research.passes_dev(good)
    assert not research.passes_dev(bad)
    assert good.p_value < 1e-6


def test_prompt_view_is_dev_only_and_scalar() -> None:
    p = panel.synthetic(n_days=300, n_names=100, seed=7)
    s, _ = research.score(dsl.parse("-TS_Return(close, 5)"), p, Period.DEV)
    view = s.for_prompt()
    assert all(isinstance(v, (int, float, str)) for v in view.values())
    assert len(json.dumps(view)) < 400  # a few aggregates, never a data dump
    val, _ = research.score(dsl.parse("-TS_Return(close, 5)"), p, Period.VALIDATION)
    with pytest.raises(PermissionError):
        val.for_prompt()


def test_trial_log_counts(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    for i in range(3):
        reg.log_trial({"period": "dev", "formula_id": str(i)})
    reg.log_trial({"period": "validation", "formula_id": "0"})
    assert reg.n_trials(Period.DEV) == 3
    assert reg.n_trials(Period.VALIDATION) == 1


def test_load_env_sets_missing_keys_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\nSIEVE_TEST_A='one'\nSIEVE_TEST_B=two\n")
    monkeypatch.delenv("SIEVE_TEST_A", raising=False)
    monkeypatch.setenv("SIEVE_TEST_B", "kept")
    load_env(env)
    assert os.environ["SIEVE_TEST_A"] == "one"
    assert os.environ["SIEVE_TEST_B"] == "kept"


def test_a_used_holdout_is_refused_whatever_the_run_directory() -> None:
    assert {"crypto", "perp", "stocks", "gaps"} <= set(OPENED)
    for dataset in OPENED:
        with pytest.raises(HoldoutAlreadyUsedError):
            refuse_if_opened(dataset)
    refuse_if_opened("never-opened")


def test_gap_studies_need_a_token_for_the_holdout() -> None:
    with pytest.raises(PermissionError):
        gaps.evaluate({}, "holdout")
    with pytest.raises(PermissionError):
        etfgap.evaluate(pl.DataFrame(), "holdout")
