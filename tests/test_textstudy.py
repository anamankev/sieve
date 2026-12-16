from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from sieve import panel, textstudy


def test_event_rows_follow_the_new_york_close() -> None:
    dates = np.array(["2024-05-01", "2024-05-02", "2024-05-03", "2024-05-06"], "datetime64[D]")
    acc = pl.Series(
        [
            "2024-05-01T19:59:00.000Z",  # 15:59 New York: that day's close
            "2024-05-01T20:05:00.000Z",  # 16:05: next session
            "2024-05-03T21:00:00.000Z",  # Friday evening: Monday
            "2024-05-06T22:00:00.000Z",  # past the last session
        ]
    )
    assert textstudy.event_rows(acc, dates).tolist() == [0, 1, 3, -1]


def test_link_uses_the_ticker_of_the_time_and_universe_members_only() -> None:
    p = panel.synthetic(n_days=30, n_names=3)
    uni = np.ones((30, 3), dtype=bool)
    uni[:, 2] = False
    p = panel.Panel(dates=p.dates, permnos=p.permnos, fields=p.fields, universe=uni)
    d = [str(x) for x in p.dates]
    events = pl.DataFrame(
        {
            "cik": [1, 1, 2],
            "accession": ["a", "b", "c"],
            "accepted": [f"{d[5]}T12:00:00.000Z", f"{d[20]}T12:00:00.000Z", f"{d[5]}T12:00:00Z"],
        }
    )
    links = pl.DataFrame(
        {
            "cik": [1, 1, 2],
            "ticker": ["OLD", "NEW", "GONE"],
            "filed": [p.dates[0], p.dates[10], p.dates[0]],
        }
    ).with_columns(pl.col("filed").cast(pl.Date))
    out = textstudy.link(events, links, ["OLD", "NEW", "GONE"], p).sort("accession")
    assert out["accession"].to_list() == ["a", "b"]  # GONE is never a universe member
    assert out["col"].to_list() == [0, 1]
    assert out["row"].to_list() == [5, 20]


def _events(n_weeks: int, per_week: int, beta: float, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_weeks * per_week
    day = [dt.date(2020, 1, 6) + dt.timedelta(weeks=i // per_week) for i in range(n)]
    s = rng.integers(-5, 6, n).astype(float)
    y = beta * s / 10 + rng.normal(0, 0.05, n)
    return pl.DataFrame(
        {
            "day": day,
            "primary": s,
            "xret_21": y,
            "sue": rng.normal(size=n),
            "lm_tone": rng.normal(size=n),
            "size": rng.normal(size=n),
            "momentum": rng.normal(size=n),
            "adv": np.full(n, 5e8),
            "volatility": np.full(n, 0.02),
        }
    )


def test_fama_macbeth_finds_a_planted_effect_and_not_a_missing_one() -> None:
    hit = textstudy.fama_macbeth(_events(120, 40, beta=0.05), "primary", 21)[0]
    assert hit.name == "primary" and hit.mean > 0 and hit.t > 3
    null = textstudy.fama_macbeth(_events(120, 40, beta=0.0, seed=1), "primary", 21)[0]
    assert abs(null.t) < 3


def test_weeks_with_too_few_events_are_skipped() -> None:
    few = _events(30, textstudy.MIN_EVENTS_PER_WEEK - 1, beta=0.05)
    assert textstudy.fama_macbeth(few, "primary", 21) == []


def test_long_short_pays_costs() -> None:
    p = panel.synthetic(n_days=10, n_names=2)
    r = textstudy.long_short(_events(120, 40, beta=0.05), "primary", 21, p)
    assert r["gross_mean"] > r["net_mean"] > 0


def test_lm_tone_and_loader(tmp_path: Path) -> None:
    f = tmp_path / "lm.csv"
    f.write_text("Word,Seq_num,Negative,Positive\nGAIN,1,0,2009\nLOSS,2,2009,0\nTABLE,3,0,0\n")
    pos, neg = textstudy.load_lm(f)
    assert pos == {"gain"} and neg == {"loss"}
    assert textstudy.lm_tone("Gain, gain and a loss on the table.", pos, neg) == (2 - 1) / 8
