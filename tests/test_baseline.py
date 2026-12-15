"""Random baseline: valid samples, determinism, matched fields, shared gate, separate run dir."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path

import pytest

from sieve import baseline, dsl, panel
from sieve.agent import loop
from sieve.registry import Period, Registry, Splits

SPLITS = Splits(
    dev=(dt.date(2010, 1, 1), dt.date(2011, 12, 31)),
    validation=(dt.date(2012, 2, 1), dt.date(2013, 6, 30)),
    holdout=(dt.date(2013, 8, 1), dt.date(2014, 6, 30)),
)


def _dev() -> panel.Panel:
    p = panel.synthetic(n_days=1000, n_names=120, seed=3, planted_ic=0.05, persistence=0.95)
    return p.window(Period.DEV, SPLITS)


def test_all_samples_parse_and_respect_depth() -> None:
    fields = panel.synthetic(n_days=50, n_names=20).available_fields
    for mode, w in (("uniform", None), ("matched", {"close": 0.5, "turnover": 0.5})):
        gen = baseline.RandomGenerator(fields, mode=mode, seed=1, weights=w)
        for _ in range(400):
            text = gen.sample()
            node = dsl.parse(text, fields)
            assert dsl.fields_used(node)
        assert dsl.parse(text, fields)


def test_deterministic_for_seed_and_differs_across_seeds() -> None:
    fields = panel.synthetic(n_days=50, n_names=20).available_fields
    a = baseline.RandomGenerator(fields, seed=7).sample_distinct(30)
    b = baseline.RandomGenerator(fields, seed=7).sample_distinct(30)
    c = baseline.RandomGenerator(fields, seed=8).sample_distinct(30)
    assert a == b
    assert a != c
    assert len({dsl.formula_id(dsl.parse(f, fields)) for f in a}) == 30


def test_matched_mode_draws_only_weighted_fields() -> None:
    fields = panel.synthetic(n_days=50, n_names=20).available_fields
    gen = baseline.RandomGenerator(fields, mode="matched", seed=2, weights={"turnover": 1.0})
    used = set().union(*(dsl.fields_used(dsl.parse(gen.sample(), fields)) for _ in range(100)))
    assert used == {"turnover"}
    with pytest.raises(ValueError):
        baseline.RandomGenerator(fields, mode="matched", seed=2, weights={"not_a_field": 1.0})


def test_field_weights_count_leaves() -> None:
    fields = panel.synthetic(n_days=50, n_names=20).available_fields
    w = baseline.field_weights(["Rank(turnover)", "TS_Mean(turnover, 5) - close", "junk("], fields)
    assert w == {"turnover": pytest.approx(2 / 3), "close": pytest.approx(1 / 3)}


def test_run_dir_is_separate_from_llm_family(tmp_path: Path) -> None:
    base = tmp_path / "stocks"
    assert baseline.run_dir(base, "llm") == base
    u = baseline.run_dir(base, "random-uniform")
    m = baseline.run_dir(base, "random-matched")
    assert u == tmp_path / "stocks-random-uniform"
    assert m == tmp_path / "stocks-random-matched"
    r = baseline.run_dir(base, "llm-rerun")
    assert r == tmp_path / "stocks-llm-rerun"
    assert len({base, u, m, r}) == 4
    with pytest.raises(ValueError):
        baseline.run_dir(base, "bogus")


async def test_random_proposer_runs_through_shared_loop_and_logs(tmp_path: Path) -> None:
    dev = _dev()
    reg = Registry(baseline.run_dir(tmp_path / "stocks", "random-uniform") / "registry")
    gen = baseline.RandomGenerator(dev.available_fields, seed=5)
    prop = baseline.random_proposer(gen, trials=12, per_iteration=5)
    st = await loop.discover_with(prop, dev, reg, iterations=baseline.iterations_for(12, 5))
    logged = list(reg.trials())
    assert len(logged) == len(st.scored) <= 12
    assert len(logged) >= 8  # a few may fail evaluation
    assert all(t["period"] == "dev" for t in logged)
    assert not (tmp_path / "stocks" / "registry").exists()  # the LLM's log is untouched


def test_compare_script_table(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "compare_generators", Path(__file__).parents[1] / "scripts" / "compare_generators.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lo, hi = mod.wilson(5, 20)
    assert 0.1 < lo < 0.25 < hi < 0.5
    d = tmp_path / "stocks-random-uniform" / "registry"
    d.mkdir(parents=True)
    rows = [
        {
            "period": "dev",
            "formula": f"f{i}",
            "ic": {"5": {"nw_t": t}},
            "backtest": {"sharpe_net": s, "n_days": 1000},
            "sharpe_daily_net": s / 16,
        }
        for i, (t, s) in enumerate([(3.0, 1.0), (0.5, -0.2), (-1.0, 0.1), (2.5, 0.4)])
    ]
    rows.append({"period": "validation", "formula": "v"})
    (d / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    line = mod.row_for(tmp_path / "stocks-random-uniform")
    assert "| 4 | 50.0%" in line  # 2 of 4 pass the dev gate; the validation row is ignored


async def test_max_trials_caps_the_logged_budget(tmp_path: Path) -> None:
    dev = _dev()
    reg = Registry(tmp_path / "capped" / "registry")
    gen = baseline.RandomGenerator(dev.available_fields, seed=7)
    prop = baseline.random_proposer(gen, trials=40, per_iteration=5)
    await loop.discover_with(prop, dev, reg, iterations=20, max_trials=6)
    assert len(list(reg.trials())) == 6
    st = await loop.discover_with(prop, dev, reg, iterations=20, max_trials=6)
    assert not st.scored  # an existing log already at the budget scores nothing more


def test_tagged_replications_get_their_own_family(tmp_path: Path) -> None:
    base = tmp_path / "stocks"
    assert baseline.run_dir(base, "random-uniform", "s2") == tmp_path / "stocks-random-uniform-s2"
    assert baseline.run_dir(base, "llm-rerun", "llama") == tmp_path / "stocks-llm-rerun-llama"
    assert baseline.run_dir(base, "llm", "") == base
    with pytest.raises(ValueError):
        baseline.run_dir(base, "random-uniform", "../x")
