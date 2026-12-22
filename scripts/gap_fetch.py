"""Fetch free daily data for the Shanghai-COMEX gap study (decision 32) into data/gaps/raw.

Run with `uv run --with akshare python scripts/gap_fetch.py [minutes] [spot,yahoo,INE,SHFE] [days]`.
SHFE per-contract daily data come from akshare (which reads the exchange's daily files), SGE
spot from akshare, COMEX front-month closes and USD/CNY from Yahoo. Raw data stay in the
Actions cache or the gitignored data folder and are never committed. A rerun fetches only the
windows not already on disk.
"""

from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import akshare as ak
import pandas as pd
import yfinance as yf

OUT = Path("data/gaps/raw")
START = dt.date(2015, 1, 5)
SAVE_EVERY = 10  # windows between checkpoints
VARIETIES = {"SHFE": {"AU", "AG", "CU"}, "INE": {"SC"}}
FIRST = {"SHFE": START, "INE": dt.date(2018, 3, 26)}  # INE crude listed 26 March 2018


def save(parts: list[pd.DataFrame], path: Path) -> pd.DataFrame | None:
    """Merge the pieces and replace the file in one step, so a stop never leaves half a file."""
    parts = [p for p in parts if len(p)]
    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"].astype(str), format="mixed").dt.date
    out = out.drop_duplicates(["symbol", "date"]).sort_values(["date", "symbol"])
    tmp = path.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(path)
    return out


def exchange(market: str, end: dt.date, budget_s: float, first: dt.date = START) -> bool:
    """Fill every 10-day window from START that has no rows yet, retrying with back-off.

    The exchange resets connections under load, so each window gets four attempts and calls are
    spaced out; windows already on disk (from earlier runs) are skipped, so holes anywhere in the
    range are filled on the next run.
    """
    path = OUT / f"{market.lower()}.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    done = set(pd.to_datetime(have["date"]).dt.date) if len(have) else set()
    # Windows sit on one fixed grid, and the newest stored window is always fetched again;
    # otherwise a window that an earlier run had only partly filled would pass as complete.
    skip = max((first - FIRST[market]).days, 0) // 10 * 10
    latest = max(done) if done else FIRST[market]
    t0, parts, failed = time.monotonic(), [have], 0
    day = FIRST[market] + dt.timedelta(days=skip)
    while day <= end and time.monotonic() - t0 < budget_s:
        stop = min(day + dt.timedelta(days=9), end)
        if stop < latest and any(day <= d <= stop for d in done):
            day = stop + dt.timedelta(days=1)
            continue
        df = None
        for attempt in range(4):
            try:
                df = ak.futures_daily(
                    start_date=day.strftime("%Y%m%d"),
                    end_date=stop.strftime("%Y%m%d"),
                    market=market,
                )
                break
            except IndexError:  # akshare raises this on a window with no trading days
                df = pd.DataFrame()
                break
            except Exception as e:  # connection resets and parser hiccups: back off and retry
                print(f"{market} {day}..{stop} try {attempt + 1}: {type(e).__name__}", flush=True)
                time.sleep(15 * (attempt + 1))
        if df is None:
            failed += 1
        elif len(df):
            df = df[df["variety"].astype(str).str.upper().isin(VARIETIES[market])]
            df = df[
                ["symbol", "date", "variety", "settle", "close", "volume", "open_interest"]
            ].copy()
            df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d").dt.date
            for c in ("settle", "close", "volume", "open_interest"):
                df[c] = pd.to_numeric(df[c], errors="coerce")  # the exchange sends '' for no trade
            df[["symbol", "variety"]] = df[["symbol", "variety"]].astype(str)
            parts.append(df)
            if len(parts) % SAVE_EVERY == 0:
                save(parts, path)
            print(f"{market} {day}..{stop}: {len(df)} rows", flush=True)
        time.sleep(2)
        day = stop + dt.timedelta(days=1)
    out = save(parts, path)
    if out is None:
        print(f"{market}: no rows fetched")
        return False
    days = out["date"].nunique()
    print(
        f"{market} total {len(out)} rows, {days} days, {out['date'].min()} to {out['date'].max()}, "
        f"{failed} windows still missing"
    )
    return failed == 0 and day > end


def sge() -> None:
    frames = []
    for sym in ("Au99.99", "Ag(T+D)"):
        df = ak.spot_hist_sge(symbol=sym)
        df["symbol"] = sym
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(OUT / "sge.parquet", index=False)
    print(f"SGE {len(out)} rows")


def yahoo() -> None:
    rows = []
    for t in ("GC=F", "SI=F", "HG=F", "CL=F", "CNY=X"):
        df = yf.download(
            t, start=str(START - dt.timedelta(days=400)), progress=False, auto_adjust=False
        )
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df = df.reset_index()[["Date", "Close"]].rename(columns={"Date": "date", "Close": "close"})
        df["ticker"] = t
        rows.append(df.dropna())
        print(f"Yahoo {t}: {len(df)} rows from {df['date'].min()}")
    out = pd.concat(rows, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out.to_parquet(OUT / "yahoo.parquet", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    budget = float(sys.argv[1]) * 60 if len(sys.argv) > 1 else 3 * 3600
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else ["spot", "INE", "SHFE"]
    first = dt.date.today() - dt.timedelta(days=int(sys.argv[3])) if len(sys.argv) > 3 else START
    if "yahoo" in only or "spot" in only:
        yahoo()
    if "spot" in only:
        sge()
    if "INE" in only:  # crude since March 2018: small
        share = budget / 4 if "SHFE" in only else budget
        whole = exchange("INE", dt.date.today(), share, first)
        if len(sys.argv) > 3 and not whole:  # tracking logs signals for good: refuse holes
            raise SystemExit("INE: windows are missing, so no signal may be logged")
    if "SHFE" in only:
        exchange("SHFE", dt.date.today(), budget, first)


if __name__ == "__main__":
    main()
