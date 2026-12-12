"""Parser limits: model output is data, and malformed or unsafe formulas are rejected."""

from __future__ import annotations

import numpy as np
import pytest

from sieve import dsl


def test_parse_and_canonical_are_stable() -> None:
    a = dsl.parse("-ts_return(CLOSE, 5) * rank(turnover)")
    b = dsl.parse("  -TS_Return(close,5)*Rank( turnover )")
    assert dsl.canonical(a) == dsl.canonical(b)
    assert dsl.formula_id(a) == dsl.formula_id(b)
    assert dsl.fields_used(a) == {"close", "turnover"}


def test_precedence() -> None:
    assert dsl.canonical(dsl.parse("close + turnover * 2")) == "(close + (turnover * 2))"
    assert dsl.canonical(dsl.parse("(close + turnover) * 2")) == "((close + turnover) * 2)"


@pytest.mark.parametrize(
    "text",
    [
        "Delay(close, -1)",  # negative lag would read the future
        "Delay(close, 0.5)",
        "TS_Mean(close, 400)",
        "TS_Mean(close, TS_Mean(close, 5))",  # windows must be literals
        "TS_Mean(5, 10)",
        "__import__('os')",
        "close.shift(-1)",
        "open('x')",
        "Unknown(close)",
        "price",
        "3 + 4",
        "TS_Mean(close)",
        "Rank(close",
        "close close",
        "Rank(" * 9 + "close" + ")" * 9,
        "close" + " + close" * 50,
    ],
)
def test_rejects(text: str) -> None:
    with pytest.raises(dsl.FormulaError):
        dsl.parse(text)


def test_evaluate_turns_infinities_into_nan() -> None:
    x = np.array([[0.0, 1.0], [2.0, 0.0]])
    out = dsl.evaluate(
        dsl.parse("Inv(close) + close / turnover"),
        {"close": x, "turnover": x},
        np.ones_like(x, dtype=bool),
    )
    assert not np.isinf(out).any()
    assert np.isnan(out[0, 0])


def test_constants_allowed_in_floors_and_indicators() -> None:
    x = np.array([[0.0005, 0.01]])
    m = np.ones_like(x, dtype=bool)
    out = dsl.evaluate(dsl.parse("Max(close, 0.001)"), {"close": x}, m)
    np.testing.assert_array_equal(out, [[0.001, 0.01]])
    ind = dsl.evaluate(dsl.parse("If_Then_Else(close > 0.005, 1, 0)"), {"close": x}, m)
    np.testing.assert_array_equal(ind, [[0.0, 1.0]])
    with pytest.raises(dsl.FormulaError):
        dsl.parse("Max(0.001, close)")


def test_comparison_and_if_then_else() -> None:
    x = np.array([[1.0, -1.0]])
    m = np.ones_like(x, dtype=bool)
    out = dsl.evaluate(dsl.parse("If_Then_Else(close > 0, close, -close)"), {"close": x}, m)
    np.testing.assert_array_equal(out, [[1.0, 1.0]])


def test_minimum_windows_checked_at_parse() -> None:
    for bad in ("TS_Zscore(close, 1)", "TS_Corr(close, returns, 2)", "TS_Beta(close, returns, 2)"):
        with pytest.raises(dsl.FormulaError):
            dsl.parse(bad)
    dsl.parse("TS_Zscore(close, 2)")


def test_canonical_constants_print_plainly() -> None:
    assert (
        dsl.canonical(dsl.parse("Clip(adv, 1000000, 100000000)")) == "Clip(adv, 1000000, 100000000)"
    )
    assert dsl.canonical(dsl.parse("close + 0.0001")) == "(close + 0.0001)"
