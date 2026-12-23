"""Decision 46's test statistic and blinding."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "generator_confirm", Path(__file__).parents[1] / "scripts" / "generator_confirm.py"
)
assert SPEC and SPEC.loader
gc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gc)


def test_detects_a_real_difference_and_its_sign() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.poisson(2.0, 40).astype(float), rng.poisson(5.0, 200).astype(float)
    r = gc.compare(a, b)
    assert r["difference"] < 0
    assert r["p_permutation"] < 0.001
    assert r["ci95"][1] < 0


def test_size_is_near_nominal_with_unequal_variance_and_n() -> None:
    rng = np.random.default_rng(2)
    p = [
        gc.permutation_p(rng.normal(0, 3, 40), rng.normal(0, 1, 200), n=199, seed=i)
        for i in range(300)
    ]
    assert np.mean(np.array(p) <= 0.05) < 0.09


def test_constant_arms_give_no_evidence() -> None:
    assert gc.permutation_p(np.zeros(5), np.zeros(8), n=50) == 1.0


def test_analysis_refuses_until_every_run_is_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gc, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="not finished"):
        gc.analyze(1)
