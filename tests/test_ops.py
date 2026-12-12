"""Operator correctness and causality."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps

from sieve import dsl
from sieve.ops import OPERATORS, _cs_rank, _rolling_moments

RNG = np.random.default_rng(7)
T, N = 80, 30


def _data() -> tuple[dict[str, np.ndarray], np.ndarray]:
    data = {f: RNG.standard_normal((T, N)) * 0.02 + 1.0 for f in dsl.FIELDS}
    for f in data.values():
        f[RNG.random((T, N)) < 0.03] = np.nan  # sprinkle gaps
    mask = RNG.random((T, N)) > 0.1
    return data, mask


def _example(op_key: str) -> str:
    op = OPERATORS[op_key]
    arrays = ["close", "turnover", "returns"][: op.n_arrays]
    scalars = {
        "POWER": ["2"],
        "CLIP": ["0.9", "1.1"],
        "WINSORIZE": ["3"],
    }.get(op_key, ["5"] * op.n_scalars)
    return f"{op.name}({', '.join(arrays + scalars[: op.n_scalars])})"


@pytest.mark.parametrize("op_key", sorted(OPERATORS))
def test_every_operator_is_causal(op_key: str) -> None:
    """The value on day t must not change when rows after t are removed."""
    data, mask = _data()
    node = dsl.parse(_example(op_key))
    full = dsl.evaluate(node, data, mask)
    for t in (10, 37, 61, T - 2):
        cut = {k: v[: t + 1] for k, v in data.items()}
        part = dsl.evaluate(node, cut, mask[: t + 1])
        np.testing.assert_allclose(part[t], full[t], rtol=1e-9, atol=1e-12, equal_nan=True)


def test_rolling_mean_matches_reference() -> None:
    x = RNG.standard_normal((50, 4))
    x[20, 1] = np.nan
    got = _rolling_moments(x, 5, 1)
    for t in range(50):
        for j in range(4):
            w = x[max(0, t - 4) : t + 1, j]
            want = w.mean() if t >= 4 and not np.isnan(w).any() else np.nan
            np.testing.assert_allclose(got[t, j], want, equal_nan=True)


def test_rolling_std_and_corr_match_numpy() -> None:
    data, _ = _data()
    x = np.nan_to_num(data["close"], nan=1.0)
    y = np.nan_to_num(data["turnover"], nan=1.0)
    m = np.ones_like(x, dtype=bool)
    sd = dsl.evaluate(dsl.parse("TS_Std(close, 10)"), {"close": x}, m)
    corr = dsl.evaluate(dsl.parse("TS_Corr(close, turnover, 10)"), {"close": x, "turnover": y}, m)
    t, j = 40, 3
    np.testing.assert_allclose(sd[t, j], x[t - 9 : t + 1, j].std(ddof=1), rtol=1e-9)
    np.testing.assert_allclose(
        corr[t, j], np.corrcoef(x[t - 9 : t + 1, j], y[t - 9 : t + 1, j])[0, 1], rtol=1e-9
    )


def test_cs_rank_matches_scipy_with_ties_and_mask() -> None:
    x = RNG.integers(0, 6, size=(3, 25)).astype(float)
    mask = np.ones_like(x, dtype=bool)
    mask[1, :5] = False
    r = _cs_rank(x, mask)
    for t in range(3):
        sel = mask[t]
        np.testing.assert_allclose(r[t, sel], sps.rankdata(x[t, sel]) / sel.sum())
        assert np.isnan(r[t, ~sel]).all()


def test_delay_shifts_forward_only() -> None:
    x = np.arange(20, dtype=float).reshape(10, 2)
    out = dsl.evaluate(dsl.parse("Delay(close, 3)"), {"close": x}, np.ones_like(x, dtype=bool))
    assert np.isnan(out[:3]).all()
    np.testing.assert_array_equal(out[3:], x[:-3])


def test_ts_argmax_and_rank() -> None:
    x = np.array([[1.0], [3.0], [2.0], [5.0], [4.0]])
    m = np.ones_like(x, dtype=bool)
    arg = dsl.evaluate(dsl.parse("TS_Argmax(close, 3)"), {"close": x}, m)
    rk = dsl.evaluate(dsl.parse("TS_Rank(close, 3)"), {"close": x}, m)
    np.testing.assert_array_equal(arg[2:, 0], [1.0, 0.0, 1.0])
    np.testing.assert_allclose(rk[2:, 0], [0.5 / 3 + 1 / 3, 2.5 / 3, 1.5 / 3])
