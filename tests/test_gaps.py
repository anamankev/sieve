"""Shanghai-COMEX gaps: conversions, alignment without look-ahead, planted predictability."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from sieve import gaps


def test_vat_steps() -> None:
    assert gaps.vat_rate(dt.date(2017, 6, 1)) == 0.17
    assert gaps.vat_rate(dt.date(2018, 5, 1)) == 0.16
    assert gaps.vat_rate(dt.date(2019, 4, 1)) == 0.13


def test_dominant_contract_is_highest_open_interest() -> None:
    d = dt.date(2020, 1, 2)
    shfe = pl.DataFrame(
        {
            "symbol": ["AU2002", "AU2006", "AG2006"],
            "date": [d, d, d],
            "variety": ["AU", "AU", "AG"],
            "settle": [340.0, 342.0, 4300.0],
            "open_interest": [100.0, 900.0, 50.0],
        }
    )
    assert gaps.dominant(shfe, "AU")["settle"].to_list() == [342.0]


def test_copper_conversion_strips_vat() -> None:
    day = dt.date(2020, 6, 1)
    usd_per_lb = 2.5
    usdcny = 7.0
    settle = usd_per_lb * gaps.LB_PER_TONNE * usdcny * 1.13
    df = pl.DataFrame({"s": [settle], "fx": [usdcny], "d": [day]})
    got = df.select(gaps.shanghai_usd("copper", pl.col("s"), pl.col("fx"), pl.col("d")))
    assert math.isclose(got.item(), usd_per_lb, rel_tol=1e-9)


def _market(
    lead: bool, seed: int, n: int = 1600
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Synthetic gold: COMEX random walk; Shanghai either leads COMEX by 3 days or is noise."""
    rng = np.random.default_rng(seed)
    days = [dt.date(2015, 1, 5) + dt.timedelta(days=k) for k in range(n)]
    days = [d for d in days if d.weekday() < 5]
    logp = np.cumsum(rng.normal(0, 0.01, len(days))) + math.log(1300)
    comex = pl.DataFrame({"date": days, "close": np.exp(logp)})
    usdcny = 6.8
    noise = rng.normal(0, 0.004, len(days))
    if lead:
        ahead = np.concatenate([logp[3:], np.repeat(logp[-1], 3)])
        sh_usd = np.exp(ahead + noise)
    else:
        sh_usd = np.exp(np.concatenate([[logp[0]], logp[:-1]]) + noise)
    shfe = pl.DataFrame(
        {
            "symbol": ["AU0000"] * len(days),
            "date": days,
            "variety": ["AU"] * len(days),
            "settle": sh_usd * usdcny / gaps.GRAMS_PER_OZ,
            "open_interest": [1.0] * len(days),
        }
    )
    fx = pl.DataFrame({"date": days, "usdcny": [usdcny] * len(days)})
    return shfe, comex, fx


def test_premium_uses_only_earlier_comex_and_fx() -> None:
    shfe, comex, fx = _market(lead=False, seed=1)
    f = gaps.gap_frame("gold", shfe, comex, fx)
    row = f.row(300, named=True)
    prev = comex.filter(pl.col("date") < row["date"]).sort("date")["close"][-1]
    assert math.isclose(row["cx_prev"], prev)
    assert row["entry_date"] >= row["date"]


def test_planted_lead_is_found_and_noise_is_not() -> None:
    lead = gaps.gap_frame("gold", *_market(lead=True, seed=2))
    flat = gaps.gap_frame("gold", *_market(lead=False, seed=3))
    t_lead = gaps._nw((lead["z"] * lead["fwd"]).to_numpy()).t
    t_flat = gaps._nw((flat["z"] * flat["fwd"]).to_numpy()).t
    assert t_lead > 4
    assert abs(t_flat) < 3
    assert gaps.strategy(lead)["sharpe_net"] > 1


def test_evaluate_reports_every_metal_and_the_pooled_test() -> None:
    shfe, comex, fx = _market(lead=True, seed=4)
    f = gaps.gap_frame("gold", shfe, comex, fx)
    out = gaps.evaluate({"gold": f, "silver": f}, "dev")
    assert set(out["metals"]) == {"gold", "silver"}
    assert out["primary"]["n"] > 100


def test_crude_is_reported_but_kept_out_of_the_pooled_metals_test() -> None:
    shfe, comex, fx = _market(lead=True, seed=5)
    gold = gaps.gap_frame("gold", shfe, comex, fx)
    noise = gaps.gap_frame("gold", *_market(lead=False, seed=6))
    out = gaps.evaluate({"gold": gold, "crude": noise}, "dev")
    alone = gaps.evaluate({"gold": gold}, "dev")
    assert "crude" in out["metals"]
    assert out["primary"] == alone["primary"]
    assert gaps.TO_COMEX_UNIT["crude"] == 1.0 and not gaps.VAT_INCLUSIVE["crude"]


def test_event_windows_only_cover_events_inside_the_frame() -> None:
    days = [dt.date(2016, 11, 1) + dt.timedelta(days=k) for k in range(60)]
    f = pl.DataFrame({"date": days, "z": [0.0] * 30 + [2.0] * 30})
    out = gaps.event_windows(f)
    assert list(out) == ["China gold import quota tightened"]
    ev = out["China gold import quota tightened"]
    assert ev["z_before"] == 0.0 and ev["z_after"] == 2.0


def test_by_year_reports_level_and_dispersion() -> None:
    f = pl.DataFrame(
        {
            "date": [dt.date(2020, 1, 2), dt.date(2020, 6, 1), dt.date(2021, 1, 4)],
            "premium": [0.01, 0.03, 0.05],
        }
    )
    out = gaps.by_year(f)
    assert abs(out["2020"]["mean"] - 0.02) < 1e-12 and abs(out["2021"]["mean"] - 0.05) < 1e-12


def test_forward_logs_each_day_once_and_scores_the_logged_signal() -> None:
    days = [gaps.FORWARD_START + dt.timedelta(days=k) for k in range(-2, 40)]
    n = len(days)
    frame = pl.DataFrame(
        {"date": days, "z": [1.0] * n, "premium": [0.0] * n, "fwd": [0.01] * (n - 5) + [None] * 5}
    )
    first = gaps.forward_signals(frame, set())
    assert first[0]["date"] == gaps.FORWARD_START.isoformat() and len(first) == 40
    assert gaps.forward_signals(frame, {r["date"] for r in first}) == []
    revised = frame.with_columns(pl.col("z") + 0.5)
    out = gaps.forward_status(revised, first)
    assert out["signals"] == 40 and out["scored"] == 35
    assert math.isclose(out["max_z_revision"], 0.5)
    assert math.isclose(out["running"]["mean"], 0.01)
    assert out["status"].startswith("tracking")
    assert gaps.forward_status(frame, [])["scored"] == 0


def test_forward_verdict_is_read_only_at_the_registered_counts() -> None:
    rng = np.random.default_rng(11)
    n = gaps.FORWARD_FINAL + 20
    days = [gaps.FORWARD_START + dt.timedelta(days=k) for k in range(n)]
    up = pl.DataFrame({"date": days, "z": [1.0] * n, "fwd": rng.normal(0.01, 0.01, n)})
    log = [{"date": d.isoformat(), "z": 1.0} for d in days]
    assert gaps.forward_status(up, log)["status"] == "passed"
    assert gaps.forward_status(up, log[:300])["status"].startswith("tracking")
    down = up.with_columns(-pl.col("fwd"))
    assert gaps.forward_status(down, log)["status"] == "failed"
    assert gaps.forward_status(down, log[:300])["status"] == "stopped for futility"
    assert gaps.forward_status(down, log[:200])["status"].startswith("tracking")
