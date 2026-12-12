"""SEC fundamentals: parsing, point-in-time availability, split carry, filer-only universe."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_stocks import _write_raw

from sieve import panel, sec, stocks

SUB = (
    "adsh\tcik\tname\tsic\tform\tperiod\tfiled\tinstance\n"
    "A1\t1\tABC CORP\t3571\t10-K\t20191231\t20200210\tabc-20191231_htm.xml\n"
    "A2\t2\tXYZ INC\t2834\t10-Q\t20200331\t20200505\txyz-20200331.xml\n"
    "A3\t3\tOLD CO\t2834\t10-K\t20191231\t20200301\tR9999.xml\n"
    "A4\t4\tNEWS CO\t2834\t8-K\t20200101\t20200102\tnws-20200101.xml\n"
)
NUM = (
    "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tcoreg\tvalue\tfootnote\n"
    "A1\tAssets\tus-gaap/2019\t20191231\t0\tUSD\t\t\t1000\t\n"
    "A1\tAssets\tus-gaap/2019\t20181231\t0\tUSD\t\t\t800\t\n"  # comparative: ignored
    "A1\tNetIncomeLoss\tus-gaap/2019\t20191231\t4\tUSD\t\t\t50\t\n"
    "A1\tRevenues\tus-gaap/2019\t20191231\t4\tUSD\tProductOrService=X;\t\t70\t\n"  # segment
    "A1\tRevenues\tus-gaap/2019\t20191231\t4\tUSD\t\t\t300\t\n"
    "A1\tStockholdersEquity\tus-gaap/2019\t20191231\t0\tUSD\t\tSubsidiary\t9\t\n"  # coreg
    "A1\tEntityCommonStockSharesOutstanding\tdei/2019\t20200201\t0\tshares\tClass=A;\t\t60\t\n"
    "A1\tEntityCommonStockSharesOutstanding\tdei/2019\t20200201\t0\tshares\tClass=B;\t\t40\t\n"
    "A2\tAssets\tus-gaap/2020\t20200331\t0\tUSD\t\t\t500\t\n"
    "A2\tNetIncomeLoss\tus-gaap/2020\t20200331\t1\tUSD\t\t\t5\t\n"  # quarterly flow: not annual
    "A2\tEntityCommonStockSharesOutstanding\tdei/2020\t20200501\t0\tshares\t\t\t10\t\n"
)


def test_parse_quarter_keeps_current_totals_and_ticker_filings() -> None:
    df = sec.parse_quarter(SUB.encode(), NUM.encode()).sort("ticker")
    assert df["ticker"].to_list() == ["ABC", "XYZ"]  # no ticker instance and 8-K dropped
    abc, xyz = df.row(0, named=True), df.row(1, named=True)
    assert abc["assets"] == 1000 and abc["net_income"] == 50 and abc["revenue"] == 300
    assert abc["equity"] is None  # only a co-registrant value was reported
    assert abc["shares"] == 100  # two classes summed when no total is given
    assert xyz["net_income"] is None and xyz["shares"] == 10
    assert abc["filed"] == dt.date(2020, 2, 10)


def _filing(ticker: str, filed: dt.date, **v: float) -> dict[str, object]:
    row: dict[str, object] = {
        "adsh": f"{ticker}{filed}", "cik": hash(ticker) % 10**6, "ticker": ticker,
        "form": "10-K", "sic": 3571, "period": filed - dt.timedelta(days=40), "filed": filed,
    }  # fmt: skip
    row.update({f: v.get(f) for f in sec.TAGS})
    return row


def test_point_in_time_and_split_carry() -> None:
    dates = [dt.date(2020, 2, 7) + dt.timedelta(days=i) for i in range(40)]
    raw = np.where(np.array(dates) >= dt.date(2020, 3, 2), 50.0, 100.0)  # 2:1 split
    df = pl.DataFrame(
        {
            "symbol": "ABC",
            "date": dates,
            "raw_close": raw,
            "close_raw_for_split": raw,
            "_adj": np.full(40, 50.0),
            "volume": np.full(40, 1000.0),
        }  # fmt: skip
    )
    f = pl.DataFrame([_filing("ABC", dt.date(2020, 2, 10), shares=100, equity=500, assets=900)])
    out = stocks.attach_fundamentals(df, f.with_columns(pl.lit(None).alias("asset_growth")))
    m = dict(zip(out["date"].to_list(), out["mktcap"].to_list(), strict=True))
    assert m[dt.date(2020, 2, 10)] is None  # filed that day: usable from the next
    assert m[dt.date(2020, 2, 11)] == pytest.approx(100.0 * 100)
    assert m[dt.date(2020, 3, 5)] == pytest.approx(50.0 * 200)  # shares doubled with the split
    bm = dict(zip(out["date"].to_list(), out["book_to_market"].to_list(), strict=True))
    assert bm[dt.date(2020, 3, 5)] == pytest.approx(500 / 10000)


def test_stale_filings_expire() -> None:
    dates = [dt.date(2021, 6, 1)]
    df = pl.DataFrame(
        {
            "symbol": "ABC",
            "date": dates,
            "raw_close": [10.0],
            "close_raw_for_split": [10.0],
            "_adj": [10.0],
            "volume": [1.0],
        }  # fmt: skip
    )
    f = pl.DataFrame([_filing("ABC", dt.date(2020, 2, 10), shares=100)])
    out = stocks.attach_fundamentals(df, f.with_columns(pl.lit(None).alias("asset_growth")))
    assert out["mktcap"][0] is None and not out["_filer"][0]


def test_panel_universe_needs_an_operating_filer(tmp_path: Path) -> None:
    _write_raw(tmp_path / "raw")
    rows = []
    for j in range(1100):
        if j % 10 == 3:
            continue  # never files: an ETF or fund
        r = _filing(f"S{j:04d}", dt.date(2015, 12, 1), shares=1e6, equity=1e7, assets=2e7)
        if j % 10 == 7:
            r["sic"] = sec.BLANK_CHECK_SIC
        rows.append(r)
    (tmp_path / "sec").mkdir()
    pl.DataFrame(rows).write_parquet(tmp_path / "sec" / "2015q4.parquet")
    out = stocks.build_panel(tmp_path / "raw", tmp_path / "cache", tmp_path / "sec")
    p = panel.load(out)
    syms = json.loads((out / "meta.json").read_text())["symbols"]
    uni = np.asarray(p.universe)
    for j in (3, 7, 13, 17):
        assert not uni[:, syms.index(f"S{j:04d}")].any()
    assert {"mktcap", "book_to_market", "turnover"} <= p.available_fields
    assert "SEC" in p.universe_note
