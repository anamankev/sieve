"""Crypto cross-section from Binance's public data archive (free, includes delisted coins).

Source: https://data.binance.vision (S3 bucket data.binance.vision), spot monthly 1d klines.
Column layout per https://github.com/binance/binance-public-data (accessed 2026-12-12):
open_time, open, high, low, close, volume, close_time, quote_volume, trades,
taker_buy_base_volume, taker_buy_quote_volume, ignore. Spot timestamps switched from
milliseconds to microseconds on 2025-01-01; both are handled.

Survivorship: the archive keeps every pair that ever traded (LUNA, FTT, ...), so coins that
died stay in the sample. Unlike WRDS, this data has no AI-tool restriction.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from sieve.panel import WARMUP_DAYS

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision"
PREFIX = "data/spot/monthly/klines/"
QUOTE = "USDT"
CONCURRENCY = 16  # polite to a public bucket
UNIVERSE_SIZE = 100  # most traded pairs: deep enough books that costs are estimable
MIN_HISTORY = 90  # days of trading before a coin can enter the universe
DV_WINDOW = 30  # days of dollar volume used to rank the universe
COMMISSION = 0.001  # Binance spot taker fee, regular tier (0.1%)
# Range-based spread estimators (Corwin-Schultz, Abdi-Ranaldo) assume a market that closes;
# on 24/7 crypto they mostly measure volatility (BTC reads ~70 bp against a quoted spread under
# 1 bp). Costs therefore charge a fixed half-spread that is conservative for top-100 USDT pairs,
# on top of the taker fee and square-root impact on volume. The estimate stays a signal field.
FIXED_HALF_SPREAD = 0.0005  # 5 bp
AUM = 1e6  # the 100th member trades ~$2.6M a day (2026 median); size the book to that
CAPACITY_AUM = (2.5e5, 1e6, 5e6, 2e7)
# Quintiles (20 names a leg) as in Liu, Tsyvinski and Wu (2022, J. Finance) for crypto factor
# portfolios; deciles of a 100-name universe are 10-coin bets dominated by single moonshots.
QUANTILE = 0.2
SHORT_FEE_ANNUAL = 0.10  # conservative financing for shorts (margin borrow or perp funding)
SPREAD_WINDOW, SPREAD_MIN = 21, 10
VOL_WINDOW, VOL_MIN = 60, 20
ADV_WINDOW, ADV_MIN = 30, 10
UNIVERSE_NOTE = (
    "the 100 most traded Binance USDT spot pairs by prior 30-day dollar volume, "
    "including coins that were later delisted"
)
# Pegged or non-crypto bases: their "returns" are not a risk premium.
EXCLUDED_BASES = frozenset(
    [
        "USDC",
        "BUSD",
        "TUSD",
        "USDP",
        "PAX",
        "DAI",
        "FDUSD",
        "UST",
        "USTC",
        "USDS",
        "USDSB",
        "SUSD",
        "EUR",
        "GBP",
        "AUD",
        "TRY",
        "BRL",
        "RUB",
        "UAH",
        "NGN",
        "ZAR",
        "IDRT",
        "BIDR",
        "BKRW",
        "BVND",
        "PAXG",
        "XUSD",
        "USD1",
        "AEUR",
        "EURI",
        "RLUSD",
        "USDE",
        "BFUSD",
    ]
)
# Decision 41: instruments that follow a stock, fund, commodity or currency. Binance listed the
# first in December 2025. Their prices barely move at weekends, which real coins do not show.
OUTSIDE_FROM = dt.date(2025, 12, 1)
OUTSIDE_WEEKEND = 0.55  # median |return| on weekend days over that on weekdays
OUTSIDE_NAMED = frozenset(  # pegged coins, and funds or shares the weekend test cannot settle
    ["U", "RWUSD", "KGST", "IBITB", "IBIT", "AMDL", "JNJ", "HK1888", "EWZ", "XLE", "MOONSHOT"]
)
LEVERAGED = re.compile(r"(UP|DOWN|BULL|BEAR)$")
PERP_PREFIX = "data/futures/um/monthly/klines/"
FUNDING_PREFIX = "data/futures/um/monthly/fundingRate/"
PERP_COMMISSION = 0.0005  # Binance USDT-M futures taker fee, regular tier (0.05%)
PERP_UNIVERSE_NOTE = (
    "the 100 most traded Binance USDT-margined perpetual futures by prior 30-day dollar "
    "volume, including contracts that were later delisted"
)


@dataclass(frozen=True)
class Market:
    name: str  # cache and run directory name
    prefix: str  # klines prefix in the archive
    commission: float
    short_fee_annual: float
    universe_note: str


SPOT = Market("crypto", PREFIX, COMMISSION, SHORT_FEE_ANNUAL, UNIVERSE_NOTE)
# Perps: shorting needs no borrow, and funding is charged through the returns field instead.
PERP = Market("perp", PERP_PREFIX, PERP_COMMISSION, 0.0, PERP_UNIVERSE_NOTE)
MARKETS = {m.name: m for m in (SPOT, PERP)}

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
    "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]  # fmt: skip


def eligible(symbol: str) -> bool:
    if not symbol.endswith(QUOTE):
        return False
    base = symbol[: -len(QUOTE)]
    return bool(base) and base not in EXCLUDED_BASES and not LEVERAGED.search(base)


RETRIES = 5


async def _get(client: httpx.AsyncClient, url: str, **kw: object) -> httpx.Response:
    """GET with exponential backoff on timeouts, connection errors, 429 and 5xx."""
    for attempt in range(RETRIES):
        try:
            r = await client.get(url, **kw)  # type: ignore[arg-type]
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == RETRIES - 1:
                raise
        await asyncio.sleep(2.0**attempt)
    r.raise_for_status()
    return r


async def _list(client: httpx.AsyncClient, prefix: str, delimiter: str | None) -> list[str]:
    """All CommonPrefixes (with a delimiter) or Keys under prefix, following pagination."""
    out: list[str] = []
    token: str | None = None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        r = await _get(client, BUCKET, params=params)
        root = ET.fromstring(r.text)
        tag = "s3:CommonPrefixes/s3:Prefix" if delimiter else "s3:Contents/s3:Key"
        out += [e.text or "" for e in root.findall(tag, ns)]
        nxt = root.find("s3:NextContinuationToken", ns)
        if nxt is None or not nxt.text:
            return out
        token = nxt.text


def parse_kline_csv(raw: bytes) -> pl.DataFrame:
    df = pl.read_csv(io.BytesIO(raw), has_header=False, new_columns=COLUMNS, infer_schema=False)
    df = df.filter(pl.col("open_time").str.contains(r"^\d+$"))  # drop a header row if present
    t = pl.col("open_time").cast(pl.Int64)
    ms = pl.when(t > 10**14).then(t // 1000).otherwise(t)  # microseconds since 2025
    return df.select(
        pl.from_epoch(ms, time_unit="ms").dt.date().alias("date"),
        *[pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close", "quote_volume")],
        pl.col("trades").cast(pl.Float64),
        pl.col("taker_buy_quote").cast(pl.Float64),
    )


def parse_funding_csv(raw: bytes) -> pl.DataFrame:
    """Daily sum of funding rates; an event at time t is paid by positions held at t."""
    df = pl.read_csv(io.BytesIO(raw), has_header=False, infer_schema=False)
    first, last = df.columns[0], df.columns[-1]
    df = df.filter(pl.col(first).str.contains(r"^\d+$"))  # drop the header row
    t = pl.col(first).cast(pl.Int64)
    ms = pl.when(t > 10**14).then(t // 1000).otherwise(t)
    return (
        df.select(
            pl.from_epoch(ms, time_unit="ms").dt.date().alias("date"),
            pl.col(last).cast(pl.Float64).alias("funding"),
        )
        .group_by("date")
        .agg(pl.col("funding").sum())
    )


async def _symbol(
    client: httpx.AsyncClient,
    sym: str,
    out_dir: Path,
    sem: asyncio.Semaphore,
    *,
    prefix: str = PREFIX,
    suffix: str = "1d/",
    parse: Callable[[bytes], pl.DataFrame] = parse_kline_csv,
) -> int:
    target = out_dir / f"{sym}.parquet"
    if target.exists():
        return 0
    async with sem:
        keys = [
            k for k in await _list(client, f"{prefix}{sym}/{suffix}", None) if k.endswith(".zip")
        ]
        parts = []
        for key in keys:
            r = await _get(client, f"{FILES}/{key}")
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                parts.append(parse(z.read(z.namelist()[0])))
    if not parts:
        return 0
    df = pl.concat(parts)
    if "funding" in df.columns:
        df = df.group_by("date").agg(pl.col("funding").sum())  # months can share a boundary day
    df = df.unique("date").sort("date").with_columns(pl.lit(sym).alias("symbol"))
    tmp = target.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(target)
    return df.height


async def download(out_dir: Path, market: Market = SPOT, funding_dir: Path | None = None) -> int:
    """Download every eligible USDT pair's daily klines (and perp funding); resumable."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    limits = httpx.Limits(max_connections=CONCURRENCY)
    async with httpx.AsyncClient(timeout=60.0, limits=limits) as client:
        prefixes = await _list(client, market.prefix, "/")
        syms = sorted({p[len(market.prefix) :].strip("/") for p in prefixes} - {""})
        syms = [s for s in syms if eligible(s)]
        jobs = [_symbol(client, s, out_dir, sem, prefix=market.prefix) for s in syms]
        if market is PERP and funding_dir is not None:
            funding_dir.mkdir(parents=True, exist_ok=True)
            jobs += [
                _symbol(
                    client, s, funding_dir, sem,
                    prefix=FUNDING_PREFIX, suffix="", parse=parse_funding_csv,
                )
                for s in syms
            ]  # fmt: skip
        rows = await asyncio.gather(*jobs, return_exceptions=True)
    failed = [r for r in rows if isinstance(r, BaseException)]
    if failed:
        raise RuntimeError(f"{len(failed)} symbols failed (rerun to resume): {failed[0]!r}")
    return sum(r for r in rows if isinstance(r, int))


# ---------------------------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------------------------


def rank_universe(df: pl.DataFrame, *, universe_size: int, min_history: int) -> pl.DataFrame:
    """Members on day t: the top `universe_size` by trailing dollar volume through t-1."""
    return df.with_columns(
        pl.when((pl.col("_h") >= min_history) & (pl.col("_dv1") > 0) & pl.col("_px_ok"))
        .then(pl.col("_dv1"))
        .otherwise(None)
        .rank("ordinal", descending=True)
        .over("date")
        .le(universe_size)
        .fill_null(False)
        .alias("member")
    )


def symbol_features(df: pl.DataFrame, *, min_price: float | None = None) -> pl.DataFrame:
    """The per-symbol part of _features (no cross-sectional step), for chunked builds."""
    return _features(df, min_price=min_price, rank=False)


def _features(
    df: pl.DataFrame,
    *,
    universe_size: int = UNIVERSE_SIZE,
    min_history: int = MIN_HISTORY,
    min_price: float | None = None,
    rank: bool = True,
) -> pl.DataFrame:
    """Per-symbol point-in-time features on a complete calendar (calendar days or sessions).

    With min_price, members also need the prior day's unadjusted close (`raw_close`) at or above it.
    """
    ln = pl.Expr.log
    hi, lo, cl = pl.col("high"), pl.col("low"), pl.col("close")
    hi1, lo1 = (
        hi.shift(1).over("symbol", order_by="date"),
        lo.shift(1).over("symbol", order_by="date"),
    )
    # Corwin-Schultz two-day estimator, stamped on the later day (known at its close).
    k = 3.0 - 2.0 * np.sqrt(2.0)
    beta = ln(hi / lo) ** 2 + ln(hi1 / lo1) ** 2
    gamma = ln(pl.max_horizontal(hi, hi1) / pl.min_horizontal(lo, lo1)) ** 2
    alpha = ((2.0 * beta).sqrt() - beta.sqrt()) / k - (gamma / k).sqrt()
    cs = (2.0 * (alpha.exp() - 1.0) / (1.0 + alpha.exp())).clip(lower_bound=0.0)
    # Abdi-Ranaldo two-day estimator, stamped on the later day.
    eta = (ln(hi) + ln(lo)) / 2.0
    c0 = ln(cl).shift(1).over("symbol", order_by="date")
    s2 = 4.0 * (c0 - eta.shift(1).over("symbol", order_by="date")) * (c0 - eta)
    ar = s2.clip(lower_bound=0.0).sqrt()
    ret = (cl / cl.shift(1).over("symbol", order_by="date") - 1.0).alias("returns")
    out = (
        df.with_columns(ret, cs.alias("_cs"), ar.alias("_ar"))
        .with_columns(
            (
                (
                    pl.col("_cs").rolling_mean(SPREAD_WINDOW, min_samples=SPREAD_MIN)
                    + pl.col("_ar").rolling_mean(SPREAD_WINDOW, min_samples=SPREAD_MIN)
                )
                / 2.0
            )
            .over("symbol", order_by="date")
            .alias("spread"),
            pl.col("returns")
            .rolling_std(VOL_WINDOW, min_samples=VOL_MIN)
            .over("symbol", order_by="date")
            .alias("volatility"),
            pl.col("quote_volume")
            .rolling_mean(ADV_WINDOW, min_samples=ADV_MIN)
            .over("symbol", order_by="date")
            .alias("adv"),
            (
                pl.col("taker_buy_quote") / pl.col("quote_volume")
                if "taker_buy_quote" in df.columns
                else pl.lit(None, dtype=pl.Float64)
            ).alias("taker_buy_ratio"),
            pl.col("quote_volume").alias("dollar_volume"),
            pl.col("close")
            .is_not_null()
            .cast(pl.Int32)
            .cum_sum()
            .over("symbol", order_by="date")
            .alias("_hist"),
            pl.col("quote_volume")
            .rolling_mean(DV_WINDOW, min_samples=DV_WINDOW // 2)
            .over("symbol", order_by="date")
            .alias("_dv"),
        )
        .with_columns(
            # Universe on day t uses history and dollar volume through t-1 only.
            pl.col("_hist").shift(1).over("symbol", order_by="date").alias("_h"),
            pl.col("_dv").shift(1).over("symbol", order_by="date").alias("_dv1"),
            (
                pl.col("raw_close").shift(1).over("symbol", order_by="date") >= min_price
                if min_price is not None
                else pl.lit(True)
            ).alias("_px_ok"),
        )
    )
    if not rank:
        return out
    return rank_universe(out, universe_size=universe_size, min_history=min_history)


CRYPTO_FIELDS = ("open", "high", "low", "close", "returns", "dollar_volume", "spread",
                 "volatility", "adv", "trades", "taker_buy_ratio")  # fmt: skip


def _perp_columns(df: pl.DataFrame, funding_dir: Path, spot_dir: Path | None) -> pl.DataFrame:
    """Join daily funding and spot closes; returns become what a long position earns."""
    fund = [pl.read_parquet(f) for f in sorted(funding_dir.glob("*.parquet"))]
    if fund:
        df = df.join(pl.concat(fund), on=["symbol", "date"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("funding"))
    spot = (
        [
            pl.read_parquet(f, columns=["date", "close", "symbol"])
            for f in sorted(spot_dir.glob("*.parquet"))
        ]
        if spot_dir
        else []
    )
    if spot:
        s = pl.concat(spot).rename({"close": "_spot"})
        df = df.join(s, on=["symbol", "date"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("_spot"))
    return df.with_columns(
        # Funding events on day d are paid by positions held over day d (close d-1 to close d).
        (pl.col("returns") - pl.col("funding").fill_null(0.0)).alias("returns"),
        (pl.col("close") / pl.col("_spot") - 1.0).alias("basis"),
    )


def outside_assets(raw: pl.DataFrame) -> frozenset[str]:
    """Symbols that are not crypto: named ones, or recent listings that go quiet at weekends."""
    r = (pl.col("close") / pl.col("close").shift(1)).log().abs()
    weekend = pl.col("date").dt.weekday() >= 6
    g = (
        raw.sort("symbol", "date")
        .with_columns(r.over("symbol").alias("_r"))
        .group_by("symbol")
        .agg(
            pl.col("date").min().alias("first"),
            pl.col("_r").filter(weekend).median().alias("we"),
            pl.col("_r").filter(~weekend).median().alias("wd"),
        )
        .with_columns(pl.col("symbol").str.strip_suffix(QUOTE).alias("base"))
    )
    quiet = (pl.col("first") >= OUTSIDE_FROM) & (pl.col("we") < OUTSIDE_WEEKEND * pl.col("wd"))
    hit = g.filter(quiet | pl.col("base").is_in(list(OUTSIDE_NAMED)))
    return frozenset(hit["symbol"].to_list())


def build_panel(
    raw_dir: Path,
    cache_dir: Path,
    market: Market = SPOT,
    funding_dir: Path | None = None,
    spot_dir: Path | None = None,
    *,
    crypto_only: bool = False,
) -> Path:
    """Wide panel in the same cache format as the equity panel, plus meta.json."""
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no klines under {raw_dir}; run `sieve crypto-download` first")
    raw = pl.concat([pl.read_parquet(f) for f in files]).filter(pl.col("close") > 0)
    if crypto_only:
        raw = raw.filter(~pl.col("symbol").is_in(list(outside_assets(raw))))
    first, last = raw["date"].min(), raw["date"].max()
    if not isinstance(first, dt.date) or not isinstance(last, dt.date):
        raise ValueError("kline dates did not parse")
    calendar: pl.Series = pl.Series("date", pl.date_range(first, last, "1d", eager=True))
    syms = sorted(raw["symbol"].unique().to_list())
    grid = pl.DataFrame({"symbol": syms}).join(pl.DataFrame({"date": calendar}), how="cross")
    df = _features(grid.join(raw, on=["symbol", "date"], how="left").sort("symbol", "date"))
    fields: tuple[str, ...] = CRYPTO_FIELDS
    if market is PERP:
        if funding_dir is None:
            raise ValueError("perp panels need the funding directory")
        df = _perp_columns(df, funding_dir, spot_dir)
        fields = (*CRYPTO_FIELDS, "funding", "basis")

    out = cache_dir / market.name
    out.mkdir(parents=True, exist_ok=True)
    dates = calendar.to_numpy().astype("datetime64[D]")
    t_len, n = dates.size, len(syms)
    di = np.searchsorted(dates, df["date"].to_numpy().astype("datetime64[D]"))
    pj = np.searchsorted(np.array(syms), df["symbol"].to_numpy())
    np.save(out / "dates.npy", dates)
    np.save(out / "permnos.npy", np.arange(n, dtype=np.int64))
    uni = np.zeros((t_len, n), dtype=bool)
    uni[di, pj] = df["member"].to_numpy()
    np.save(out / "universe.npy", uni)
    for f in fields:
        arr = np.full((t_len, n), np.nan, dtype=np.float32)
        arr[di, pj] = df[f].cast(pl.Float32).fill_null(np.nan).to_numpy()
        np.save(out / f"{f}.npy", arr)
    ret = np.load(out / "returns.npy").astype(np.float64)
    with np.errstate(invalid="ignore"):
        mkt = np.nanmean(np.where(uni & np.isfinite(ret), ret, np.nan), axis=1)
    btc = ret[:, syms.index("BTCUSDT")] if "BTCUSDT" in syms else np.full(t_len, np.nan)
    np.save(out / "factors.npy", np.column_stack([mkt, btc]))
    meta = {
        "fields": list(fields),
        "symbols": syms,
        "factor_names": ["mkt_ew", "btc"],
        "periods_per_year": 365,
        "commission": market.commission,
        "short_fee_annual": market.short_fee_annual,
        "sell_fee": 0.0,
        "fixed_half_spread": FIXED_HALF_SPREAD,
        "aum": AUM,
        "quantile": QUANTILE,
        "capacity_aum": list(CAPACITY_AUM),
        "universe_note": market.universe_note,
        "warmup_days": WARMUP_DAYS,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "done.json").write_text(json.dumps({"t": t_len, "n": n}))
    return out
