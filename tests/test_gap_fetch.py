"""The exchange fetch: a day the exchange did not deliver is a hole, never a quiet success."""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gap_fetch.py"
FIRST = dt.date(2026, 11, 2)
END = dt.date(2026, 11, 20)
CALENDAR = [d.strftime("%Y%m%d") for d in pd.bdate_range(FIRST, "2026-12-31")]


def _bars(days: list[dt.date]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": "SC2701",
            "date": [d.strftime("%Y%m%d") for d in days],
            "variety": "SC",
            "settle": 500.0,
            "close": 500.0,
            "volume": 1.0,
            "open_interest": 1.0,
        }
    )


@pytest.fixture
def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., ModuleType]:
    """The script with a fake akshare that delivers every session except those in `drop`."""

    def build(drop: set[dt.date], calendar: list[str] = CALENDAR) -> ModuleType:
        def futures_daily(start_date: str, end_date: str, market: str) -> pd.DataFrame:
            days = [dt.datetime.strptime(d, "%Y%m%d").date() for d in calendar]
            a, b = (dt.datetime.strptime(x, "%Y%m%d").date() for x in (start_date, end_date))
            got = [d for d in days if a <= d <= b and d not in drop]
            return _bars(got) if got else pd.DataFrame()

        ak, futures, cons = (
            ModuleType(n) for n in ("akshare", "akshare.futures", "akshare.futures.cons")
        )
        ak.futures_daily = futures_daily  # type: ignore[attr-defined]
        cons.get_calendar = lambda: calendar  # type: ignore[attr-defined]
        futures.cons = cons  # type: ignore[attr-defined]
        for m in (ak, futures, cons):
            monkeypatch.setitem(sys.modules, m.__name__, m)
        spec = importlib.util.spec_from_file_location("gap_fetch", SCRIPT)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        monkeypatch.setattr(mod, "OUT", tmp_path)
        monkeypatch.setattr(mod, "FIRST", {"INE": FIRST})
        monkeypatch.setattr(mod.time, "sleep", lambda s: None)
        return mod

    return build


def _stored(folder: Path) -> set[dt.date]:
    return set(pd.to_datetime(pd.read_parquet(folder / "ine.parquet")["date"]).dt.date)


def test_complete_delivery_is_a_success(load: Callable[..., ModuleType], tmp_path: Path) -> None:
    assert load(set()).exchange("INE", END, 60, FIRST) is True
    assert len(_stored(tmp_path)) == 15


@pytest.mark.parametrize(
    "drop", [{dt.date(2026, 11, 4)}, {d.date() for d in pd.bdate_range(FIRST, "2026-11-11")}]
)
def test_an_empty_day_or_window_is_reported_and_filled_later(
    load: Callable[..., ModuleType], tmp_path: Path, drop: set[dt.date]
) -> None:
    assert load(drop).exchange("INE", END, 60, FIRST) is False
    assert not drop & _stored(tmp_path)
    assert load(set()).exchange("INE", END, 60, FIRST) is True
    assert drop <= _stored(tmp_path)


def test_a_calendar_that_has_run_out_stops_the_run(load: Callable[..., ModuleType]) -> None:
    with pytest.raises(SystemExit, match="calendar ends"):
        load(set()).exchange("INE", dt.date(2027, 1, 8), 60, FIRST)
