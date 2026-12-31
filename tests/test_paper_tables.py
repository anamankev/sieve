"""The paper's tables: constant formulas are left out, and costs scale as decision 55 says."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import paper_assets
import paper_tables


def trial(t: float, gross: float, cost: float, vol: float) -> dict[str, object]:
    net = (gross - cost) / vol if vol else math.nan
    return {
        "ic": {"5": {"nw_t": t}},
        "backtest": {
            "ann_return_gross": gross,
            "cost_drag_annual": cost,
            "ann_vol": vol,
            "sharpe_net": net,
        },
    }


def test_constant_formula_has_no_t_statistic() -> None:
    rows = [trial(575.6, math.nan, math.nan, 0.0), trial(2.5, 0.2, 0.1, 0.1)]
    assert paper_assets.ranked_t(rows) == [2.5]


def test_net_sharpe_is_linear_in_costs() -> None:
    assert paper_tables.net_sharpe(0.2, 0.1, 0.1, 1.0) == pytest.approx(1.0)
    assert paper_tables.net_sharpe(0.2, 0.1, 0.1, 0.0) == pytest.approx(2.0)
    assert paper_tables.net_sharpe(0.2, 0.1, 0.1, 2.0) == pytest.approx(0.0)


def test_gate_share_at_published_cost_matches_the_gate() -> None:
    rows = [trial(2.5, 0.2, 0.1, 0.1), trial(2.5, 0.2, 0.3, 0.1), trial(1.0, 0.2, 0.1, 0.1)]
    assert paper_tables.dev_share(rows, 1.0) == pytest.approx(1 / 3)
    assert paper_tables.dev_share(rows, 0.5) == pytest.approx(2 / 3)
    assert sum(paper_assets.passes(r) for r in rows) == 1


def test_depth_counts_nested_operators_and_ignores_signs() -> None:
    assert paper_tables.depth("-(funding)") == 0
    assert paper_tables.depth("Rank(TS_Mean(close * volatility, 5))") == 3
