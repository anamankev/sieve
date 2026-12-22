"""Fetch daily bars for the EWJ gap study (decision 38) from Yahoo into data/etfgap/raw.

Run with `uv run python scripts/etf_fetch.py`. Raw data are gitignored and never committed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from sieve.etfgap import TICKERS

OUT = Path("data/etfgap/raw")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for t in TICKERS:
        df = yf.download(t, start="2007-01-01", progress=False, auto_adjust=False)
        if df.empty:  # yfinance reports a failed download as an empty frame
            raise SystemExit(f"Yahoo returned no rows for {t}")
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df = df.reset_index()[["Date", "Open", "High", "Low", "Close", "Adj Close"]].dropna()
        df.columns = ["date", "open", "high", "low", "close", "adj"]
        df.insert(0, "ticker", t)
        parts.append(df)
        print(f"{t}: {len(df)} rows, {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}")
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out.to_parquet(OUT / "yahoo.parquet", index=False)
    splits = yf.Ticker("EWJ").splits
    print("EWJ splits:", {f"{d:%Y-%m-%d}": float(v) for d, v in splits.items()})


if __name__ == "__main__":
    main()
