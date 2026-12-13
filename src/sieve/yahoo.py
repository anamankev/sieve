"""NVIDIA's evaluation setup on Yahoo Finance data: a comparison arm, not a sieve dataset.

NVIDIA's Quantitative Signal Discovery Agent scores signals on today's S&P 500 constituents
(survivorship-biased), Yahoo Finance adjusted prices, 2012-01-01 to 2025-12-31, in one period with
no train/test split and no costs. This module rebuilds that data as a sieve Panel so the same
formulas can be scored both ways (scripts/nvidia_eval.py). It is never used for discovery.

Differences from sieve's own stock data, on purpose:
- The ticker list is a fixed list of today's index members (survivors only).
- Prices are Yahoo's `auto_adjust=True` series, which anchor adjustment at the latest date; they
  are the same series NVIDIA's code reads, not a causal total-return index.
- The universe on a day is every ticker with a price that day (no ranking, no price filter).
- Only fields derivable from OHLCV bars exist: no fundamentals, no short volume, no trades.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from sieve.crypto import symbol_features
from sieve.panel import WARMUP_DAYS

log = logging.getLogger("sieve.yahoo")

START = dt.date(2012, 1, 1)  # NVIDIA's defaults (download_data.py, download_sp500_data)
END = dt.date(2025, 12, 31)
DATASET = "sp500yf"
AUM = 50e6
UNIVERSE_NOTE = (
    "every ticker in a fixed list of today's S&P 500 members that has a price that day "
    "(NVIDIA's survivorship-biased universe), Yahoo Finance adjusted prices"
)
YAHOO_FIELDS = ("open", "high", "low", "close", "returns", "dollar_volume", "spread",
                "volatility", "adv")  # fmt: skip
BATCH = 25  # tickers per Yahoo request
RETRIES = 4
BACKOFF_S = 5.0

# Copied verbatim from NVIDIA-AI-Blueprints/quantitative-signal-discovery-agent,
# src/signal_discovery_workflow/download_data.py lines 46-81 (SP500_TICKERS).
# Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES, Apache License 2.0 (see NOTICE).
# fmt: off
SP500_TICKERS = [
    'A', 'AAPL', 'ABT', 'ACGL', 'ACN', 'ADBE', 'ADI', 'ADM', 'ADP', 'ADSK', 'AEE', 'AEP', 'AES', 'AFL', 'AIG',
    'AIZ', 'AJG', 'AKAM', 'ALB', 'ALGN', 'ALL', 'AMAT', 'AMD', 'AME', 'AMGN', 'AMT', 'AMZN', 'AON', 'AOS', 'APA',
    'APD', 'APH', 'ARE', 'ATO', 'AVB', 'AVY', 'AXON', 'AXP', 'AZO',
    'BA', 'BAC', 'BALL', 'BAX', 'BBWI', 'BBY', 'BDX', 'BEN', 'BG', 'BIIB', 'BIO', 'BK', 'BKNG', 'BKR', 'BLK',
    'BMY', 'BRO', 'BSX', 'BWA', 'BXP',
    'C', 'CAG', 'CAH', 'CAT', 'CB', 'CBRE', 'CCI', 'CCL', 'CDNS', 'CHD', 'CHRW', 'CI', 'CINF', 'CL', 'CLX', 'CMA',
    'CMCSA', 'CME', 'CMI', 'CMS', 'CNC', 'CNP', 'COF', 'COO', 'COP', 'COR', 'COST', 'CPB', 'CPRT', 'CPT', 'CRL',
    'CRM', 'CSCO', 'CSGP', 'CSX', 'CTAS', 'CTRA', 'CTSH', 'CVS', 'CVX',
    'D', 'DD', 'DE', 'DECK', 'DGX', 'DHI', 'DHR', 'DIS', 'DLR', 'DLTR', 'DOC', 'DOV', 'DPZ', 'DRI', 'DTE', 'DUK',
    'DVA', 'DVN',
    'EA', 'EBAY', 'ECL', 'ED', 'EFX', 'EG', 'EIX', 'EL', 'ELV', 'EMN', 'EMR', 'EOG', 'EQIX', 'EQR', 'EQT', 'ES',
    'ESS', 'ETN', 'ETR', 'EVRG', 'EW', 'EXC', 'EXPD', 'EXR',
    'F', 'FAST', 'FCX', 'FDS', 'FDX', 'FE', 'FFIV', 'FI', 'FICO', 'FIS', 'FITB', 'FMC', 'FRT',
    'GD', 'GE', 'GEN', 'GILD', 'GIS', 'GL', 'GLW', 'GOOG', 'GOOGL', 'GPC', 'GPN', 'GRMN', 'GS', 'GWW',
    'HAL', 'HAS', 'HBAN', 'HD', 'HIG', 'HOLX', 'HON', 'HPQ', 'HRL', 'HSIC', 'HST', 'HSY', 'HUBB', 'HUM',
    'IBM', 'IDXX', 'IEX', 'IFF', 'ILMN', 'INCY', 'INTC', 'INTU', 'IP', 'IPG', 'IRM', 'ISRG', 'IT', 'ITW', 'IVZ',
    'J', 'JBHT', 'JBL', 'JCI', 'JKHY', 'JNJ', 'JPM',
    'K', 'KEY', 'KIM', 'KLAC', 'KMB', 'KMX', 'KO', 'KR',
    'L', 'LEN', 'LH', 'LHX', 'LIN', 'LKQ', 'LLY', 'LMT', 'LNT', 'LOW', 'LRCX', 'LUV', 'LVS',
    'MAA', 'MAR', 'MAS', 'MCD', 'MCHP', 'MCK', 'MCO', 'MDLZ', 'MDT', 'MET', 'MGM', 'MHK', 'MKC', 'MKTX', 'MLM',
    'MMC', 'MMM', 'MNST', 'MO', 'MOH', 'MOS', 'MPWR', 'MRK', 'MS', 'MSFT', 'MSI', 'MTB', 'MTCH', 'MTD', 'MU',
    'NDAQ', 'NDSN', 'NEE', 'NEM', 'NFLX', 'NI', 'NKE', 'NOC', 'NRG', 'NSC', 'NTAP', 'NTRS', 'NUE', 'NVDA', 'NVR',
    'O', 'ODFL', 'OKE', 'OMC', 'ON', 'ORCL', 'ORLY', 'OXY',
    'PAYX', 'PCAR', 'PCG', 'PEG', 'PEP', 'PFE', 'PFG', 'PG', 'PGR', 'PH', 'PHM', 'PKG', 'PLD', 'PNC', 'PNR',
    'PNW', 'POOL', 'PPG', 'PPL', 'PRU', 'PSA', 'PTC', 'PWR', 'QCOM',
    'RCL', 'REG', 'REGN', 'RF', 'RHI', 'RJF', 'RL', 'RMD', 'ROK', 'ROL', 'ROP', 'ROST', 'RSG', 'RTX', 'RVTY',
    'SBAC', 'SBUX', 'SCHW', 'SHW', 'SJM', 'SLB', 'SNA', 'SNPS', 'SO', 'SPG', 'SPGI', 'SRE', 'STE', 'STLD', 'STT',
    'STX', 'STZ', 'SWK', 'SWKS', 'SYK', 'SYY',
    'T', 'TAP', 'TDY', 'TECH', 'TER', 'TFC', 'TFX', 'TGT', 'TJX', 'TMO', 'TPR', 'TRMB', 'TROW', 'TRV', 'TSCO',
    'TSN', 'TT', 'TTWO', 'TXN', 'TXT', 'TYL',
    'UDR', 'UHS', 'UNH', 'UNP', 'UPS', 'URI', 'USB',
    'VLO', 'VMC', 'VRSN', 'VRTX', 'VTR', 'VTRS', 'VZ',
    'WAB', 'WAT', 'WDC', 'WEC', 'WELL', 'WFC', 'WM', 'WMB', 'WMT', 'WRB', 'WST', 'WTW', 'WY', 'WYNN',
    'XEL', 'XOM', 'YUM', 'ZBH', 'ZBRA',
]
# fmt: on


# ---------------------------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------------------------

Fetch = Callable[[list[str], dt.date, dt.date], dict[str, pl.DataFrame]]
BAR_COLUMNS = ("date", "open", "high", "low", "close", "volume")


def frames_from_download(raw: Any, tickers: list[str]) -> dict[str, pl.DataFrame]:
    """Split a yfinance `download(group_by="column")` result into one bar frame per ticker.

    `raw` is a pandas frame indexed by date; with several tickers its columns are a
    (field, ticker) MultiIndex, with one ticker they may be flat. Tickers with no rows are
    omitted. Written against pandas' public API only so tests can pass a synthetic frame.
    """
    out: dict[str, pl.DataFrame] = {}
    if raw is None or len(raw) == 0:
        return out
    multi = getattr(raw.columns, "nlevels", 1) > 1
    dates = [d.date() if hasattr(d, "date") else d for d in raw.index]
    for t in tickers:
        cols: dict[str, Any] = {}
        for name in ("Open", "High", "Low", "Close", "Volume"):
            try:
                series = raw[(name, t)] if multi else raw[name]
            except KeyError:
                break
            cols[name.lower()] = np.asarray(series, dtype=np.float64)
        else:
            df = pl.DataFrame({"date": dates, **cols}).with_columns(pl.col("date").cast(pl.Date))
            df = df.filter(pl.col("close").is_not_null() & pl.col("close").is_not_nan())
            if df.height:
                out[t] = df.select(BAR_COLUMNS).sort("date")
    return out


def fetch_yahoo(tickers: list[str], start: dt.date, end: dt.date) -> dict[str, pl.DataFrame]:
    """One yfinance request for a batch of tickers, `auto_adjust=True` as in NVIDIA's code."""
    import yfinance as yf  # noqa: PLC0415  (keeps the rest of the module importable without it)

    raw = yf.download(
        tickers,
        start=start.isoformat(),
        end=(end + dt.timedelta(days=1)).isoformat(),  # yfinance's end date is exclusive
        group_by="column",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    return frames_from_download(raw, tickers)


def download(
    out_dir: Path,
    tickers: list[str] | None = None,
    start: dt.date = START,
    end: dt.date = END,
    *,
    fetch: Fetch = fetch_yahoo,
    batch: int = BATCH,
    retries: int = RETRIES,
    backoff: float = BACKOFF_S,
) -> int:
    """Cache daily bars as <out_dir>/<TICKER>.parquet; cached tickers are skipped.

    Each batch is retried with growing waits; a ticker Yahoo returns nothing for after the
    retries is logged and left uncached (it is retried on the next run). Returns the number of
    tickers newly cached.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in (tickers or SP500_TICKERS) if not (out_dir / f"{t}.parquet").exists()]
    done = 0
    for k in range(0, len(todo), batch):
        want = todo[k : k + batch]
        got: dict[str, pl.DataFrame] = {}
        for attempt in range(retries):
            try:
                got = fetch(want, start, end)
            except Exception as e:  # network and rate-limit errors vary by yfinance version
                log.warning("yahoo batch %d attempt %d failed: %r", k // batch, attempt + 1, e)
                got = {}
            if got:
                break
            if attempt + 1 < retries:
                time.sleep(backoff * (attempt + 1))
        for t, df in got.items():
            tmp = out_dir / f"{t}.parquet.tmp"
            df.write_parquet(tmp)
            tmp.replace(out_dir / f"{t}.parquet")
            done += 1
        missing = [t for t in want if t not in got]
        if missing:
            log.warning("no Yahoo data for %d tickers: %s", len(missing), ", ".join(missing))
    return done


# ---------------------------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------------------------


def build_panel(raw_dir: Path, cache_dir: Path) -> Path:
    """Wide panel in the shared cache format (cache/sp500yf, with meta.json).

    The universe on day t is every ticker with a close on day t. Fields come from the bars
    alone: close, open, high, low are Yahoo's adjusted series; returns are close-to-close;
    dollar_volume is close x volume; spread, volatility and adv come from the same estimators
    as the other equity panels (sieve.crypto.symbol_features).
    """
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no bars under {raw_dir}; run `sieve yahoo-download` first")
    frames = []
    for f in files:
        df = pl.read_parquet(f)
        frames.append(df.with_columns(pl.lit(f.stem).alias("symbol")))
    raw = pl.concat(frames).filter(pl.col("close") > 0)
    raw = raw.with_columns(
        pl.col("volume").fill_null(0.0), (pl.col("close") * pl.col("volume")).alias("quote_volume")
    )
    sessions = pl.Series("date", sorted(raw["date"].unique().to_list()), dtype=pl.Date)
    syms = sorted(raw["symbol"].unique().to_list())
    grid = pl.DataFrame({"symbol": syms}).join(pl.DataFrame({"date": sessions}), how="cross")
    full = grid.join(raw, on=["symbol", "date"], how="left").sort("symbol", "date")
    feat = symbol_features(full)
    n, t_len = len(syms), sessions.len()
    fields = YAHOO_FIELDS

    out = cache_dir / DATASET
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dates.npy", sessions.to_numpy().astype("datetime64[D]"))
    np.save(out / "permnos.npy", np.arange(n, dtype=np.int64))

    def wide(col: pl.Expr | str) -> np.ndarray:
        """Rows are sorted (symbol, date) on a complete grid, so a reshape gives (N, T)."""
        s = feat.select(col).to_series()
        return s.cast(pl.Float32).fill_null(np.nan).to_numpy().reshape(n, t_len).T

    np.save(out / "universe.npy", feat["close"].is_not_null().to_numpy().reshape(n, t_len).T)
    for name in fields:
        np.save(out / f"{name}.npy", np.ascontiguousarray(wide(name)))
    meta = {
        "fields": list(fields),
        "symbols": syms,
        "factor_names": [],
        "periods_per_year": 252,
        "commission": 0.0,
        "short_fee_annual": 0.0,
        "sell_fee": 0.0000278,
        "fixed_half_spread": None,
        "half_spread_at_ref": 0.0005,
        "aum": AUM,
        "quantile": 0.1,
        "capacity_aum": [1e7, 5e7, 2.5e8, 1e9],
        "universe_note": UNIVERSE_NOTE,
        "warmup_days": WARMUP_DAYS,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out
