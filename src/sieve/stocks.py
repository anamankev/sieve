"""US equities from Alpaca's free market-data API, while WRDS/CRSP access is pending.

Sources (accessed 2026-12-12):
- Bars: GET https://data.alpaca.markets/v2/stocks/bars (symbols, timeframe=1Day, adjustment,
  feed, limit <= 10000 data points per page, next_page_token). Free Basic plan: history since
  2016, 200 requests a minute. Headers APCA-API-KEY-ID / APCA-API-SECRET-KEY.
- Assets: GET https://paper-api.alpaca.markets/v2/assets?status=all (active and inactive).
- Factors: Kenneth French data library, daily FF5 (2x3) and momentum, free CSV zips.

Known gaps against CRSP, stated so results are read correctly:
- No delisting returns: a stock's last bar is its last return (CRSP adds the delisting loss).
- Tickers are reused; a gap of more than GAP_SESSIONS sessions starts a new security.
- No shares outstanding, so no market cap or turnover; the universe ranks on dollar volume.
- ETFs and funds are excluded by name, which is approximate.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import io
import itertools
import json
import os
import re
import string
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from sieve import finra, sec
from sieve.crypto import rank_universe, symbol_features
from sieve.factors import FACTOR_COLUMNS
from sieve.panel import WARMUP_DAYS

DATA_URL = "https://data.alpaca.markets/v2/stocks/bars"
ASSETS_URL = "https://paper-api.alpaca.markets/v2/assets"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF5_ZIP = "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOM_ZIP = "F-F_Momentum_Factor_daily_CSV.zip"
START = dt.date(2016, 1, 1)
EXCHANGES = frozenset({"NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"})
FUND_NAME = re.compile(
    r"\b(ETF|ETN|Fund|Trust|Index|iShares|SPDR|ProShares|Direxion|Invesco|Vanguard|"
    r"Shares|Portfolio|Notes?|Warrants?|Units?|Rights?|Preferred|Depositary)\b",
    re.IGNORECASE,
)
DV_WINDOW = 30  # matches the universe ranking window in crypto._features
# Delisted exchange-traded products that unlisted-ticker enumeration would otherwise admit:
# they have no name in the asset list to filter on. Volatility and leveraged notes dominate
# dollar-volume ranks, so they are excluded by ticker (public symbols, no returns used).
KNOWN_ETPS = frozenset({"XIV", "TVIX", "VXX", "UVXY", "SVXY", "TVIZ", "VIIX", "ZIV", "VMAX"})
SYMBOLS_PER_REQUEST = 100
REQUESTS_PER_MINUTE = 180  # under the free plan's 200
GAP_SESSIONS = 20  # a longer gap in a ticker's bars is treated as a different security
BUILD_CHUNK = 400  # symbols per feature chunk; peak memory scales with this
UNIVERSE_SIZE = 1000
MIN_HISTORY = 60
MIN_PRICE = 5.0
AUM = 50e6
UNIVERSE_NOTE = (
    "the 1,000 most traded US common stocks by prior 30-day dollar volume, price at least $5, "
    "including stocks that were later delisted"
)
FILER_NOTE = "; members file 10-K/10-Q reports with the SEC (no ETFs, funds or SPACs)"
STOCK_FIELDS = ("open", "high", "low", "close", "returns", "dollar_volume", "spread",
                "volatility", "adv", "trades")  # fmt: skip


class AlpacaKeyError(RuntimeError):
    pass


def headers() -> dict[str, str]:
    key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise AlpacaKeyError("set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY in .env")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def common_stock(asset: dict[str, object]) -> bool:
    name = str(asset.get("name") or "")
    sym = str(asset.get("symbol") or "")
    return (
        asset.get("class") == "us_equity"
        and asset.get("exchange") in EXCHANGES
        and bool(re.fullmatch(r"[A-Z]{1,5}", sym))  # drops share classes like BRK.B and units
        and not FUND_NAME.search(name)
    )


class _Pacer:
    """Spaces request starts so the account stays under its per-minute limit."""

    def __init__(self, per_minute: int) -> None:
        self.gap = 60.0 / per_minute
        self.next = 0.0
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next - now)
            self.next = max(now, self.next) + self.gap
        if delay:
            await asyncio.sleep(delay)


async def _get(
    client: httpx.AsyncClient, pacer: _Pacer, url: str, params: dict[str, str]
) -> httpx.Response:
    for attempt in range(6):
        await pacer.wait()
        try:
            r = await client.get(url, params=params)
        except (httpx.TimeoutException, httpx.TransportError):
            await asyncio.sleep(2.0**attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(2.0**attempt)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"giving up on {url} after retries")


def bars_frame(payload: dict[str, object]) -> pl.DataFrame:
    rows = []
    bars = payload.get("bars") or {}
    if not isinstance(bars, dict):
        return pl.DataFrame()
    for sym, items in bars.items():
        for b in items:
            rows.append(
                (sym, b["t"][:10], b["o"], b["h"], b["l"], b["c"], b["v"], b.get("n"))
            )  # fmt: skip
    schema = ["symbol", "date", "open", "high", "low", "close", "volume", "trades"]
    df = pl.DataFrame(rows, schema=schema, orient="row")
    if df.is_empty():
        return df
    return df.with_columns(
        pl.col("date").str.to_date(),
        *[pl.col(c).cast(pl.Float64) for c in schema[2:]],
    )


async def _batch(
    client: httpx.AsyncClient,
    pacer: _Pacer,
    syms: list[str],
    *,
    adjustment: str,
    end: dt.date,
    out: Path,
    feed: str,
) -> int:
    target = out / f"{hashlib.sha1(','.join(syms).encode()).hexdigest()[:16]}.parquet"
    if target.exists():
        return 0
    params = {
        "symbols": ",".join(syms),
        "timeframe": "1Day",
        "start": START.isoformat(),
        "end": end.isoformat(),
        "adjustment": adjustment,
        "feed": feed,
        "limit": "10000",
    }
    parts = []
    while True:
        r = await _get(client, pacer, DATA_URL, params)
        payload = r.json()
        parts.append(bars_frame(payload))
        token = payload.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    parts = [p for p in parts if not p.is_empty()]
    df = pl.concat(parts) if parts else pl.DataFrame()
    tmp = target.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(target)
    return df.height


def candidate_symbols(assets: list[dict[str, object]]) -> list[str]:
    """Every 1-4 letter ticker plus listed common stocks, minus anything listed as a fund.

    Alpaca's asset list drops many delisted names (SIVB, TWTR) while their bars stay served,
    so enumerating tickers is what keeps dead stocks in the sample. Names the list marks as
    funds, ETFs or non-common shares are excluded; unlisted tickers have no name to check.
    """
    listed = {str(a.get("symbol")): a for a in assets}
    every = (
        "".join(p) for n in range(1, 5) for p in itertools.product(string.ascii_uppercase, repeat=n)
    )
    out = {s for s in every if s not in listed or common_stock(listed[s])}
    out |= {s for s, a in listed.items() if common_stock(a)}
    return sorted(out - KNOWN_ETPS)


def liquid_symbols(raw: pl.DataFrame, size: int = UNIVERSE_SIZE + UNIVERSE_SIZE // 4) -> set[str]:
    """Symbols whose trailing dollar volume ever reaches the lowest daily `size`-th rank at >= $5.

    The universe ranks the same trailing mean among names with enough history, so a margin of
    25% over the universe size keeps every possible member; this only shrinks the panel.
    """
    dv = (
        raw.sort("symbol", "date")
        .with_columns(
            (pl.col("close") * pl.col("volume"))
            .rolling_mean(DV_WINDOW, min_samples=DV_WINDOW // 2)
            .over("symbol")
            .alias("_dv")
        )
        .filter((pl.col("close") >= MIN_PRICE) & pl.col("_dv").is_not_null())
    )
    cut = dv.group_by("date").agg(
        pl.col("_dv").sort(descending=True).get(size - 1, null_on_oob=True).alias("_cut")
    )
    floor = cut["_cut"].drop_nulls().min()
    if floor is None:
        return set(dv["symbol"].unique().to_list())
    return set(dv.filter(pl.col("_dv") >= floor)["symbol"].unique().to_list())


async def _pass(
    client: httpx.AsyncClient,
    pacer: _Pacer,
    syms: list[str],
    *,
    adjustment: str,
    end: dt.date,
    out: Path,
    feed: str,
) -> int:
    out.mkdir(parents=True, exist_ok=True)
    batches = [syms[i : i + SYMBOLS_PER_REQUEST] for i in range(0, len(syms), SYMBOLS_PER_REQUEST)]
    rows = await asyncio.gather(
        *[
            _batch(client, pacer, b, adjustment=adjustment, end=end, out=out, feed=feed)
            for b in batches
        ],
        return_exceptions=True,
    )
    failed = [x for x in rows if isinstance(x, BaseException)]
    if failed:
        raise RuntimeError(f"{len(failed)} batches failed (rerun to resume): {failed[0]!r}")
    return sum(x for x in rows if isinstance(x, int))


async def download(raw_dir: Path, end: dt.date, feed: str = "sip") -> int:
    """Raw bars for every candidate ticker, then adjusted bars for the liquid ones; resumable."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    pacer = _Pacer(REQUESTS_PER_MINUTE)
    async with httpx.AsyncClient(timeout=120.0, headers=headers()) as client:
        r = await _get(client, pacer, ASSETS_URL, {"status": "all", "asset_class": "us_equity"})
        assets = r.json()
        syms = candidate_symbols(assets)
        total = await _pass(
            client, pacer, syms, adjustment="raw", end=end, out=raw_dir / "raw", feed=feed
        )
        raw = _read(raw_dir / "raw")
        liquid = sorted(liquid_symbols(raw))
        (raw_dir / "liquid.json").write_text(json.dumps(liquid))
        total += await _pass(
            client, pacer, liquid, adjustment="all", end=end, out=raw_dir / "all", feed=feed
        )
    _download_french(raw_dir)
    return total


def _read(d: Path, symbols: set[str] | None = None) -> pl.DataFrame:
    frames = [pl.read_parquet(f) for f in sorted(d.glob("*.parquet"))]
    df = pl.concat([f for f in frames if not f.is_empty()])
    dup = df.height - df.select("symbol", "date").n_unique()
    if dup:
        # Batch files are keyed by their symbol list; a changed asset list once re-fetched
        # overlapping batches beside the old ones. Doubled bars must never reach a panel.
        raise ValueError(f"{dup:,} duplicate (symbol, date) bars in {d}; prune newer batch files")
    return df.filter(pl.col("symbol").is_in(symbols)) if symbols is not None else df


def _french_csv(raw: bytes) -> pl.DataFrame:
    """Daily rows (YYYYMMDD, values in percent) from a French library CSV with header notes."""
    lines = raw.decode("latin-1").splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.strip().startswith(","))
    body = []
    for ln in lines[head + 1 :]:
        cells = [c.strip() for c in ln.split(",")]
        if not cells or not re.fullmatch(r"\d{8}", cells[0]):
            break
        body.append(cells)
    cols = ["date", *[c.strip() for c in lines[head].split(",")[1:]]]
    df = pl.DataFrame(body, schema=cols, orient="row")
    return df.with_columns(
        pl.col("date").str.to_date("%Y%m%d"),
        *[(pl.col(c).cast(pl.Float64) / 100.0) for c in cols[1:]],
    )


def _download_french(raw_dir: Path) -> None:
    frames = []
    with httpx.Client(timeout=60.0, follow_redirects=True) as c:
        for name in (FF5_ZIP, MOM_ZIP):
            r = c.get(FRENCH + name)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                frames.append(_french_csv(z.read(z.namelist()[0])))
    ff = frames[0].join(frames[1], on="date", how="inner")
    mom = next(c for c in ff.columns if c.lower().startswith("mom"))
    ff = ff.rename({"Mkt-RF": "mktrf", "SMB": "smb", "HML": "hml", "RMW": "rmw", "CMA": "cma"})
    ff = ff.rename({mom: "umd"}).select("date", *FACTOR_COLUMNS)
    ff.write_parquet(raw_dir / "french.parquet")


# ---------------------------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------------------------


def _securities(df: pl.DataFrame, sessions: pl.Series) -> pl.DataFrame:
    """Split each ticker at gaps longer than GAP_SESSIONS sessions (ticker reuse)."""
    idx = pl.DataFrame({"date": sessions, "_s": np.arange(sessions.len())})
    df = df.join(idx, on="date", how="inner").sort("symbol", "date")
    gap = (pl.col("_s") - pl.col("_s").shift(1).over("symbol")).fill_null(0)
    seg = (gap > GAP_SESSIONS).cast(pl.Int32).cum_sum().over("symbol")
    return df.with_columns(
        pl.when(seg > 0)
        .then(pl.col("symbol") + "#" + seg.cast(pl.Utf8))
        .otherwise(pl.col("symbol"))
        .alias("symbol")
    ).drop("_s")


FUNDAMENTAL_FIELDS = (
    "mktcap", "turnover", "book_to_market", "earnings_yield", "sales_to_price",
    "gross_profitability", "roe", "accruals", "leverage", "asset_growth",
    "sue", "days_since_filing",
)  # fmt: skip
SHORT_FIELDS = ("short_volume_ratio",)
STALE_DAYS = 460  # a filing older than this (about 15 months) no longer counts


EVENT_COLUMNS = ("eps_chg", "eps_chg_std")


def _positive(c: str) -> pl.Expr:
    return pl.when(pl.col(c) > 0).then(pl.col(c))


def attach_fundamentals(df: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """As-of join of each security-day to its ticker's latest usable filing, plus ratios.

    A filing is usable from the day after it was filed. Shares outstanding are carried through
    later splits with the ratio of adjusted to raw price moves since the filing became usable.
    """
    # Earnings-event inputs belong to one filing only (never carried to a later 10-K, which
    # has no quarterly EPS), so they are joined as-is and not forward-filled below.
    ev = filings.with_columns(
        *[
            pl.lit(None, dtype=pl.Float64).alias(c)
            for c in EVENT_COLUMNS
            if c not in filings.columns
        ]
    ).with_columns(
        (pl.col("filed") + pl.duration(days=1)).alias("avail"),
        *[pl.col(c).cast(pl.Float64) for c in EVENT_COLUMNS],
    )
    f = (
        filings.with_columns(
            (pl.col("filed") + pl.duration(days=1)).alias("avail"),
            pl.col("sic").cast(pl.Int64),
            *[
                pl.col(c).cast(pl.Float64)
                for c in (*sec.BALANCE, *sec.FLOWS, "shares", "asset_growth")
            ],
        )
        .sort("ticker", "avail")
        .with_columns(
            [
                pl.col(c).forward_fill().over("ticker")
                for c in (*sec.BALANCE, *sec.FLOWS, "shares", "asset_growth")
            ]
        )
        .select("ticker", "avail", "sic", *sec.BALANCE, *sec.FLOWS, "shares", "asset_growth")
    )
    f = f.join(
        ev.select("ticker", "avail", *EVENT_COLUMNS).unique(["ticker", "avail"], keep="last"),
        on=["ticker", "avail"],
        how="left",
    )
    df = df.with_columns(
        pl.col("symbol").str.replace(r"#\d+$", "").alias("_ticker"),
        # adjusted / raw: its ratio between two dates is the split (and dividend) factor
        # between them, independent of later events.
        (pl.col("_adj") / pl.col("close_raw_for_split")).alias("_cum"),
    ).sort("date")
    df = df.join_asof(
        f.sort("avail"),
        left_on="date",
        right_on="avail",
        by_left="_ticker",
        by_right="ticker",
        strategy="backward",
        tolerance=dt.timedelta(days=STALE_DAYS),
    )
    at = df.select("symbol", pl.col("date").alias("_d"), pl.col("_cum").alias("_cum_at")).sort("_d")
    df = df.with_columns(pl.col("avail").fill_null(dt.date(1900, 1, 1)).alias("_av"))
    df = df.sort("_av").join_asof(
        at, left_on="_av", right_on="_d", by="symbol", strategy="backward"
    )
    shares = pl.col("shares") * pl.col("_cum") / pl.col("_cum_at")  # 2:1 split doubles it
    mcap = pl.col("raw_close") * shares
    # SUE: EPS change over its trailing std; with too little history, over price. Per-share
    # amounts are restated to today's share basis (a 2:1 split halves them) before dividing.
    chg_per_price = pl.col("eps_chg") * pl.col("_cum_at") / pl.col("_cum") / pl.col("raw_close")
    sue = (
        pl.when(pl.col("eps_chg_std") > 0)
        .then(pl.col("eps_chg") / pl.col("eps_chg_std"))
        .otherwise(chg_per_price)
    )
    sessions = df["date"].unique().sort().to_numpy()
    first_use = np.searchsorted(sessions, df["avail"].fill_null(dt.date(1900, 1, 1)).to_numpy())
    since = (np.searchsorted(sessions, df["date"].to_numpy()) - first_use).astype(np.float64)
    # trading days since the latest filing's first usable session (0 on that session)
    days_since = pl.when(pl.col("avail").is_not_null()).then(pl.Series(since))
    return df.with_columns(
        sue.alias("sue"),
        days_since.alias("days_since_filing"),
        mcap.alias("mktcap"),
        (pl.col("volume") / shares).alias("turnover"),
        (pl.col("equity") / mcap).alias("book_to_market"),
        (pl.col("net_income") / mcap).alias("earnings_yield"),
        (pl.col("revenue") / mcap).alias("sales_to_price"),
        (pl.col("gross_profit") / _positive("assets")).alias("gross_profitability"),
        (pl.col("net_income") / _positive("equity")).alias("roe"),
        ((pl.col("net_income") - pl.col("cfo")) / _positive("assets")).alias("accruals"),
        (pl.col("liabilities") / _positive("assets")).alias("leverage"),
        (
            pl.col("shares").is_not_null() & (pl.col("sic").fill_null(0) != sec.BLANK_CHECK_SIC)
        ).alias("_filer"),
    ).sort("symbol", "date")


def build_panel(
    raw_dir: Path,
    cache_dir: Path,
    sec_dir: Path | None = None,
    finra_dir: Path | None = None,
) -> Path:
    """Wide equity panel in the shared cache format.

    Prices: a causal total-return series anchored at each security's first raw close, so price
    levels carry no future split or dividend information. Returns: from Alpaca's fully adjusted
    closes. Dollar volume and the $5 filter: unadjusted close times unadjusted volume.
    With SEC filings (sec_dir), fundamental fields are added and universe members must be
    operating companies with a usable 10-K/10-Q, which also removes ETFs and SPACs.
    With FINRA short-sale files (finra_dir), short_volume_ratio is added: the ratio of day d
    is visible from the next session on, and carried over missing files for at most
    finra.FILL_LIMIT sessions.
    """
    use_sec = sec_dir is not None and any(sec_dir.glob("*.parquet"))
    adj = _read(raw_dir / "all")
    raw = _read(raw_dir / "raw", set(adj["symbol"].unique().to_list()))
    raw = raw.filter((pl.col("close") > 0) & (pl.col("volume") > 0))
    sessions = pl.Series("date", sorted(raw["date"].unique().to_list()))
    df = raw.join(
        adj.select("symbol", "date", pl.col("close").alias("_adj")), on=["symbol", "date"]
    )
    df = _securities(df, sessions)
    df = df.with_columns(
        (pl.col("_adj") / pl.col("_adj").shift(1).over("symbol", order_by="date") - 1.0).alias(
            "_ret"
        )
    )
    growth = (1.0 + pl.col("_ret").fill_null(0.0)).cum_prod().over("symbol", order_by="date")
    causal = pl.col("close").first().over("symbol", order_by="date") * growth
    scale = causal / pl.col("close")
    df = df.with_columns(
        pl.col("close").alias("close_raw_for_split"),
        pl.col("close").alias("raw_close"),
        (pl.col("close") * pl.col("volume")).alias("quote_volume"),
        (pl.col("open") * scale).alias("open"),
        (pl.col("high") * scale).alias("high"),
        (pl.col("low") * scale).alias("low"),
        causal.alias("close"),
    )
    fields: tuple[str, ...] = STOCK_FIELDS
    if use_sec and sec_dir is not None:
        df = attach_fundamentals(df, sec.filings(sec_dir))
        fields = (*STOCK_FIELDS, *FUNDAMENTAL_FIELDS)
    use_finra = finra_dir is not None and any(finra_dir.glob("*.parquet"))
    if use_finra and finra_dir is not None:
        ratio = finra.lagged_ratio(finra.read(finra_dir), sessions)
        df = df.with_columns(pl.col("symbol").str.replace(r"#\d+$", "").alias("_ticker")).join(
            ratio.rename({"symbol": "_ticker"}), on=["_ticker", "date"], how="left"
        )
        fields = (*fields, *SHORT_FIELDS)
    syms = sorted(df["symbol"].unique().to_list())
    keep = ["symbol", "date", *fields, "_h", "_dv1", "_px_ok"]
    parts = []
    for k in range(0, len(syms), BUILD_CHUNK):  # per-symbol features in chunks: bounded memory
        chunk = syms[k : k + BUILD_CHUNK]
        grid = pl.DataFrame({"symbol": chunk}).join(pl.DataFrame({"date": sessions}), how="cross")
        part = df.filter(pl.col("symbol").is_in(chunk))
        full = grid.join(part, on=["symbol", "date"], how="left").sort("symbol", "date")
        if use_finra:  # the grid has every session, so the limit counts sessions
            full = full.with_columns(
                pl.col("short_volume_ratio")
                .fill_null(strategy="forward", limit=finra.FILL_LIMIT)
                .over("symbol")
            )
        sf = symbol_features(full, min_price=MIN_PRICE).with_columns(
            pl.col("_ret").alias("returns"),
            (
                pl.col("_px_ok")
                & pl.col("_filer").shift(1).over("symbol", order_by="date").fill_null(False)
                if use_sec
                else pl.col("_px_ok")
            ).alias("_px_ok"),
        )
        parts.append(sf.select(keep).with_columns([pl.col(c).cast(pl.Float32) for c in fields]))
    del df
    feat = rank_universe(pl.concat(parts), universe_size=UNIVERSE_SIZE, min_history=MIN_HISTORY)
    del parts

    out = cache_dir / "stocks"
    out.mkdir(parents=True, exist_ok=True)
    dates = sessions.to_numpy().astype("datetime64[D]")
    t_len, n = dates.size, len(syms)
    di = np.searchsorted(dates, feat["date"].to_numpy().astype("datetime64[D]"))
    pj = np.searchsorted(np.array(syms), feat["symbol"].to_numpy())
    np.save(out / "dates.npy", dates)
    np.save(out / "permnos.npy", np.arange(n, dtype=np.int64))
    uni = np.zeros((t_len, n), dtype=bool)
    uni[di, pj] = feat["member"].to_numpy()
    np.save(out / "universe.npy", uni)
    for f in fields:
        arr = np.full((t_len, n), np.nan, dtype=np.float32)
        arr[di, pj] = feat[f].cast(pl.Float32).fill_null(np.nan).to_numpy()
        np.save(out / f"{f}.npy", arr)
    french = raw_dir / "french.parquet"
    if french.exists():
        ff = pl.DataFrame({"date": sessions}).join(pl.read_parquet(french), on="date", how="left")
        np.save(out / "factors.npy", ff.select(FACTOR_COLUMNS).to_numpy().astype(np.float64))
    meta = {
        "fields": list(fields),
        "symbols": syms,
        "factor_names": list(FACTOR_COLUMNS),
        "periods_per_year": 252,
        "commission": 0.0,
        "short_fee_annual": 0.0,
        "sell_fee": 0.0000278,
        "fixed_half_spread": None,
        "half_spread_at_ref": 0.0005,
        "aum": AUM,
        "quantile": 0.1,
        "capacity_aum": [1e7, 5e7, 2.5e8, 1e9],
        "universe_note": UNIVERSE_NOTE + (FILER_NOTE if use_sec else ""),
        "warmup_days": WARMUP_DAYS,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out
