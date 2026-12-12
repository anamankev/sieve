"""Earnings-event fields (sue, days_since_filing) and FINRA short volume: point in time."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_sec import _filing
from test_stocks import _write_raw

from sieve import finra, panel, sec, stocks

SUB = (
    "adsh\tcik\tname\tsic\tform\tperiod\tfiled\tinstance\n"
    "Q1\t1\tABC CORP\t3571\t10-Q\t20200630\t20200805\tabc-20200630.xml\n"
    "K1\t1\tABC CORP\t3571\t10-K\t20201231\t20210210\tabc-20201231.xml\n"
)
NUM = (
    "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tcoreg\tvalue\tfootnote\n"
    "Q1\tEarningsPerShareDiluted\tus-gaap/2020\t20200630\t1\tUSD/shares\t\t\t1.5\t\n"
    "Q1\tEarningsPerShareDiluted\tus-gaap/2020\t20190630\t1\tUSD/shares\t\t\t1.0\t\n"
    "Q1\tEarningsPerShareDiluted\tus-gaap/2020\t20200630\t2\tUSD/shares\t\t\t3.0\t\n"  # six months
    "Q1\tEarningsPerShareBasic\tus-gaap/2020\t20200630\t1\tUSD/shares\t\t\t1.6\t\n"
    "Q1\tEarningsPerShareBasic\tus-gaap/2020\t20190630\t1\tUSD/shares\t\t\t1.1\t\n"
    "K1\tEarningsPerShareDiluted\tus-gaap/2020\t20201231\t4\tUSD/shares\t\t\t6.0\t\n"  # annual
)


def test_parse_quarter_takes_diluted_quarterly_eps_and_year_ago_comparative() -> None:
    df = sec.parse_quarter(SUB.encode(), NUM.encode()).sort("adsh")
    k1, q1 = df.row(0, named=True), df.row(1, named=True)
    assert (q1["eps_q"], q1["eps_py"]) == (1.5, 1.0)  # diluted, not basic; not the 6-month figure
    assert k1["eps_q"] is None and k1["eps_py"] is None  # a 10-K has no stand-alone quarter


def _quarterly(changes: list[float]) -> pl.DataFrame:
    """One company filing a 10-Q each quarter; eps_chg of quarter i is changes[i]."""
    rows = []
    for i, c in enumerate(changes):
        period = dt.date(2017 + i // 4, 3 * (i % 4) + 3, 28)
        r = _filing("ABC", period + dt.timedelta(days=40))
        r.update(form="10-Q", cik=1, adsh=f"A{i}", period=period)
        r.update(eps_q=1.0 + c, eps_py=1.0)
        rows.append(r)
    return pl.DataFrame(rows)


def test_filings_sue_std_uses_only_earlier_changes(tmp_path: Path) -> None:
    changes = [float(i + 1) for i in range(10)]
    _quarterly(changes).write_parquet(tmp_path / "2017q1.parquet")
    f = sec.filings(tmp_path).sort("period")
    std = f["eps_chg_std"].to_list()
    assert f["eps_chg"].to_list() == pytest.approx(changes)
    assert all(v is None for v in std[:4])  # fewer than 4 earlier changes
    assert std[4] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert std[9] == pytest.approx(np.std(np.arange(2, 10), ddof=1))  # the 8 before it
    # Changing the last quarter, or adding quarters later, cannot move any earlier std.
    _quarterly([*changes[:9], 1000.0, 5.0]).write_parquet(tmp_path / "2017q1.parquet")
    g = sec.filings(tmp_path).sort("period")
    assert g["eps_chg_std"].to_list()[:10] == std


def _prices(symbols: list[str], dates: list[dt.date], raw: list[float]) -> pl.DataFrame:
    n = len(dates)
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "symbol": s,
                    "date": dates,
                    "raw_close": raw,
                    "close_raw_for_split": raw,
                    "_adj": np.full(n, 50.0),
                    "volume": np.full(n, 1000.0),
                }
            )
            for s in symbols
        ]
    )


def _sessions(start: dt.date, n: int) -> list[dt.date]:
    days = [start + dt.timedelta(days=i) for i in range(2 * n)]
    return [d for d in days if d.weekday() < 5][:n]


def _filings(rows: list[dict[str, object]]) -> pl.DataFrame:
    full = [{"eps_chg": None, "eps_chg_std": None, **r} for r in rows]
    schema = {"eps_chg": pl.Float64, "eps_chg_std": pl.Float64}
    return pl.DataFrame(full, schema_overrides=schema).with_columns(
        pl.lit(None).alias("asset_growth")
    )


def test_sue_and_days_since_filing_are_point_in_time() -> None:
    dates = _sessions(dt.date(2020, 2, 3), 40)  # Mon 2020-02-03 on, weekdays only
    raw = [100.0 if d < dt.date(2020, 3, 2) else 50.0 for d in dates]  # 2:1 split on 3/2
    df = _prices(["ABC", "XYZ"], dates, raw)
    q = {"form": "10-Q", "eps_chg": 0.5}
    f = _filings(
        [
            _filing("ABC", dt.date(2020, 2, 7)) | q | {"eps_chg_std": 0.25},  # Friday
            _filing("ABC", dt.date(2020, 3, 9)) | {"form": "10-K", "eps_chg": None},
            _filing("XYZ", dt.date(2020, 2, 7)) | q | {"eps_chg_std": None},  # short history
        ]
    )
    out = stocks.attach_fundamentals(df, f)
    abc = {r["date"]: r for r in out.filter(pl.col("symbol") == "ABC").to_dicts()}
    d = dt.date
    # Filed Friday 2/7: nothing is visible that day, the first usable session is Monday 2/10.
    assert abc[d(2020, 2, 7)]["sue"] is None and abc[d(2020, 2, 7)]["days_since_filing"] is None
    assert abc[d(2020, 2, 10)]["sue"] == pytest.approx(0.5 / 0.25)
    assert abc[d(2020, 2, 10)]["days_since_filing"] == 0
    assert abc[d(2020, 2, 12)]["days_since_filing"] == 2  # sessions, not calendar days
    # The 10-K filed Monday 3/9 does not show on 3/9; from 3/10 it is the latest filing, and
    # it carries no quarterly EPS, so sue is empty and the clock restarts.
    assert abc[d(2020, 3, 9)]["sue"] == pytest.approx(2.0)
    assert abc[d(2020, 3, 9)]["days_since_filing"] == 20
    assert abc[d(2020, 3, 10)]["sue"] is None and abc[d(2020, 3, 10)]["days_since_filing"] == 0
    # Short history: change over price, restated across the split (0.5 / 100 before, same after)
    xyz = {r["date"]: r["sue"] for r in out.filter(pl.col("symbol") == "XYZ").to_dicts()}
    assert xyz[d(2020, 2, 10)] == pytest.approx(0.5 / 100.0)
    assert xyz[d(2020, 3, 10)] == pytest.approx(0.5 / 100.0)


def test_sue_is_empty_once_the_filing_is_stale() -> None:
    dates = [dt.date(2020, 2, 11), dt.date(2021, 6, 1), dt.date(2021, 6, 2)]
    f = _filings(
        [
            _filing("ABC", dt.date(2020, 2, 10))
            | {"form": "10-Q", "eps_chg": 1.0, "eps_chg_std": 1.0}
        ]
    )
    out = stocks.attach_fundamentals(_prices(["ABC"], dates, [10.0] * 3), f)
    assert out["sue"].to_list()[0] == pytest.approx(1.0)
    assert all(v is None for v in out["sue"].to_list()[1:])  # older than STALE_DAYS


RAW = (
    "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
    "20200110|AAA|40|0|100|B,Q,N\n"
    "20200110|BBB|5|0|0|Q\n"  # no volume: dropped
    "20200110|CCC|x|0|10|Q\n"  # unparsable: dropped
    "1234\n"  # trailer
)


def test_finra_parse_keeps_good_rows() -> None:
    df = finra.parse(RAW.encode())
    assert df.to_dicts() == [
        {"date": dt.date(2020, 1, 10), "symbol": "AAA", "short_volume": 40.0, "total_volume": 100.0}
    ]


def test_finra_ratio_is_usable_from_the_next_session() -> None:
    sessions = pl.Series("date", _sessions(dt.date(2020, 1, 6), 10))  # Jan 6-17
    daily = pl.DataFrame(
        {
            "date": [dt.date(2020, 1, 10), dt.date(2020, 1, 11)],  # Friday, and a Saturday file
            "symbol": ["AAA", "BBB"],
            "short_volume": [40.0, 10.0],
            "total_volume": [100.0, 100.0],
        }
    )
    out = finra.lagged_ratio(daily, sessions)
    got = {(r["symbol"], r["date"]): r["short_volume_ratio"] for r in out.to_dicts()}
    assert got == {("AAA", dt.date(2020, 1, 13)): 0.4, ("BBB", dt.date(2020, 1, 13)): 0.1}
    assert out["date"].min() > dt.date(2020, 1, 10)  # nothing on or before the file's own day


def test_finra_panel_lags_one_session_and_fills_at_most_five(tmp_path: Path) -> None:
    dates = _write_raw(tmp_path / "raw")
    fin = tmp_path / "finra"
    fin.mkdir()
    for i, d in enumerate(dates):
        rows = [("S0006", 30.0 + (i % 50), 100.0)]  # S0006: every day, ratio varies by day
        if i == 100:
            rows.append(("S0005", 60.0, 100.0))  # S0005: one file only
        pl.DataFrame(
            {
                "date": d,
                "symbol": [r[0] for r in rows],
                "short_volume": [r[1] for r in rows],
                "total_volume": [r[2] for r in rows],
            }
        ).write_parquet(fin / f"{d:%Y%m%d}.parquet")
    out = stocks.build_panel(tmp_path / "raw", tmp_path / "cache", None, fin)
    syms = json.loads((out / "meta.json").read_text())["symbols"]
    p = panel.load(out)
    v = np.asarray(p.fields["short_volume_ratio"], dtype=float)
    a = v[:, syms.index("S0005")]
    assert np.isnan(a[:101]).all()  # not visible on the day of the file or before
    assert a[101 : 106 + 1] == pytest.approx(0.6)  # next session, then five carried sessions
    assert np.isnan(a[107:]).all()  # never beyond the fill limit
    b = v[:, syms.index("S0006")]
    assert np.isnan(b[0])
    assert b[1:] == pytest.approx([(30.0 + (i % 50)) / 100.0 for i in range(len(dates) - 1)])
    assert "short_volume_ratio" in p.available_fields
