"""Decision 49: the forward score's arithmetic, interval and date lock."""

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import forward_test as ft

from sieve import panel


def test_yield_sums_candidates_and_empty_searches_count_as_zero() -> None:
    ic = np.array([[0.01, np.nan], [0.02, 0.04]])
    y = ft.yields({"a": ["f", "g"], "b": []}, {"f": 0, "g": 1}, ic)
    assert y == pytest.approx(np.array([[3.0, 4.0], [0.0, 0.0]]))


def test_interval_covers_shared_market_moves() -> None:
    """Searches that agree with each other still leave the market period uncertain."""
    rng = np.random.default_rng(0)
    day = rng.normal(0, 1, 400)
    a, b = np.tile(day, (40, 1)), np.zeros((200, 400))
    se = ft.crossed_bootstrap(a, b, draws=1500)
    assert se == pytest.approx(1 / np.sqrt(400), rel=0.2)


def test_score_runs_end_to_end_once_and_only_after_its_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = panel.load(Path("cache/perp")) if Path("cache/perp/done.json").exists() else None
    if p is None:
        pytest.skip("needs the local perpetual panel")
    frozen = {
        k: {"r1": ["TS_Mean(funding, 7)"], "r2": []} for k in ("llm", "uniform", "own", "pilot")
    }
    src = tmp_path / "c.json"
    src.write_text(json.dumps({"perp": frozen}))
    (tmp_path / "docs/forward").mkdir(parents=True)
    cache = str(Path("cache/perp").resolve())
    monkeypatch.setattr(ft, "FROZEN", src)
    monkeypatch.setattr(ft, "DRAWS", 50)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="opens on"):
        ft.score(cache, "confirmatory")
    monkeypatch.setitem(ft.READ_FROM, "preliminary", dt.date(2020, 1, 1))
    with pytest.raises(SystemExit, match="panel ends"):
        ft.score(cache, "preliminary")
    monkeypatch.setitem(ft.WINDOWS, "preliminary", ft.VALIDATION)
    ft.score(cache, "preliminary")
    out = json.loads((tmp_path / "docs/forward/preliminary.json").read_text())
    assert out["uniform"]["difference"] == 0.0
    with pytest.raises(SystemExit, match="already taken"):
        ft.score(cache, "preliminary")


@pytest.mark.parametrize("reading", ["preliminary", "confirmatory"])
def test_windows_are_valid_and_after_the_freeze(reading: str) -> None:
    start, end = ft.WINDOWS[reading]
    assert dt.date(2026, 12, 24) < start < end < ft.READ_FROM[reading]
    later = end + dt.timedelta(days=60)
    ft.Splits(dev=ft.Splits.perp().dev, validation=(start, end), holdout=(later, later))
