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


def _drift(n: int, step: float) -> tuple[pl.DataFrame, pl.DataFrame, list[dict[str, object]]]:
    """A price rising by `step` a day, a frame with z = 1 daily, and the full signal log."""
    days = [gaps.FORWARD_START + dt.timedelta(days=k) for k in range(n)]
    rng = np.random.default_rng(11)
    path = np.exp(np.cumsum(step + rng.normal(0, abs(step), n)))
    frame = pl.DataFrame({"date": days, "z": [1.0] * n, "premium": [0.0] * n})
    log = [dict(r) for r in gaps.forward_signals(frame, set())]
    return pl.DataFrame({"date": days, "close": 60 * path}), frame, log


def test_forward_logs_each_day_once_and_scores_the_logged_signal() -> None:
    wti, frame, log = _drift(40, 0.002)
    assert log[0]["date"] == gaps.FORWARD_START.isoformat() and len(log) == 40
    assert gaps.forward_signals(frame, {str(r["date"]) for r in log}) == []
    out = gaps.forward_status(wti, frame.with_columns(pl.col("z") + 0.5), log)
    assert out["signals"] == 40 and out["scored"] == 35
    assert math.isclose(out["max_z_revision"], 0.5)
    c = wti["close"].to_numpy()
    assert math.isclose(out["running"]["mean"], float(np.log(c[5:] / c[:-5]).mean()))
    assert out["status"].startswith("tracking")
    assert gaps.forward_status(wti, frame, [])["scored"] == 0


def test_forward_scores_signals_older_than_the_downloaded_shanghai_window() -> None:
    wti, frame, log = _drift(gaps.FORWARD_FINAL + 20, 0.002)
    out = gaps.forward_status(wti, frame.tail(300), log)
    assert out["scored"] == gaps.FORWARD_FINAL + 15 and out["status"] == "passed"


def test_forward_verdict_and_futility_follow_the_registered_counts() -> None:
    wti, frame, log = _drift(gaps.FORWARD_FINAL + 20, 0.002)
    assert gaps.forward_status(wti, frame, log[:300])["status"].startswith("tracking")
    wti, frame, log = _drift(gaps.FORWARD_FINAL + 20, -0.002)
    assert gaps.forward_status(wti, frame, log[:200])["status"].startswith("tracking")
    early = gaps.forward_status(wti, frame, log[:300])["status"]
    assert early == "stopped for futility at 250 scored days"
    assert gaps.forward_status(wti, frame, log)["status"] == early


def test_sharpe_of_a_steady_position_matches_the_daily_series() -> None:
    """A constant position must earn the asset's own Sharpe, not one inflated by overlap."""
    rng = np.random.default_rng(7)
    days = [dt.date(2016, 1, 1) + dt.timedelta(days=k) for k in range(1500)]
    r = rng.normal(0.0008, 0.01, 1500)
    comex = pl.DataFrame({"date": days, "close": 100 * np.cumprod(1 + r)})
    f = gaps.outcomes(days, comex).with_columns(pl.lit(2.0).alias("z"))
    want = r[1:].mean() / r[1:].std(ddof=1) * math.sqrt(252)
    assert math.isclose(gaps.strategy(f)["sharpe_gross"], want, rel_tol=0.02)
