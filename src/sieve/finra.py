"""FINRA Reg SHO daily short-sale volume (free, no key).

Source: https://cdn.finra.org/equity/regsho/daily/CNMSshvolYYYYMMDD.txt, pipe-delimited
(Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market), consolidated over all
venues, one file per trading day, from 2009 onward. The file for day d is published after
the close of d, so it is usable from the next session: `lagged_ratio` shifts it that way.
Holidays have no file (the CDN answers 403 or 404); those days stay missing, never invented.
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import time
from pathlib import Path

import httpx
import polars as pl

log = logging.getLogger(__name__)

URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ymd}.txt"
START = dt.date(2016, 1, 1)  # same first day as the Alpaca bars
FILL_LIMIT = 5  # sessions a value may be carried over a missing file
PAUSE = 0.25  # seconds between requests: about four a second, polite for a public CDN
MISSING = (403, 404)  # no file for that date (holiday, or not published yet)


def parse(raw: bytes) -> pl.DataFrame:
    """One file -> date, symbol, short_volume, total_volume. Header and trailer rows dropped."""
    df = pl.read_csv(io.BytesIO(raw), separator="|", infer_schema=False, truncate_ragged_lines=True)
    df = df.select(
        pl.col("Date").str.to_date("%Y%m%d", strict=False).alias("date"),
        pl.col("Symbol").str.strip_chars().alias("symbol"),
        pl.col("ShortVolume").cast(pl.Float64, strict=False).alias("short_volume"),
        pl.col("TotalVolume").cast(pl.Float64, strict=False).alias("total_volume"),
    )
    return df.filter(
        pl.col("date").is_not_null()
        & pl.col("short_volume").is_not_null()
        & (pl.col("total_volume") > 0)
    )


def weekdays(start: dt.date, end: dt.date) -> list[dt.date]:
    n = (end - start).days + 1
    days = (start + dt.timedelta(days=i) for i in range(max(n, 0)))
    return [d for d in days if d.weekday() < 5]


def _get(client: httpx.Client, url: str) -> httpx.Response | None:
    """GET with exponential backoff on 429, 5xx and transport errors; None if no such file."""
    for attempt in range(6):
        try:
            r = client.get(url)
        except (httpx.TimeoutException, httpx.TransportError):
            time.sleep(2.0**attempt)
            continue
        if r.status_code in MISSING:
            return None
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2.0**attempt)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"giving up on {url} after retries")


def download(out_dir: Path, end: dt.date, start: dt.date = START) -> int:
    """Fetch every missing weekday file in [start, end] (resumable); returns files written.

    Each file is compacted to a parquet named YYYYMMDD.parquet. Existing files are skipped, so
    re-runs only request days that are new or had no file before (holidays: one cheap request).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with httpx.Client(timeout=60.0, headers={"User-Agent": "sieve research"}) as client:
        for d in weekdays(start, end):
            target = out_dir / f"{d:%Y%m%d}.parquet"
            if target.exists():
                continue
            r = _get(client, URL.format(ymd=f"{d:%Y%m%d}"))
            time.sleep(PAUSE)
            if r is None:
                log.info("no FINRA file for %s", d)
                continue
            df = parse(r.content)
            if df.is_empty():
                continue
            tmp = target.with_suffix(".tmp")
            df.write_parquet(tmp)
            tmp.replace(target)
            n += 1
    return n


def read(finra_dir: Path) -> pl.DataFrame:
    """All compacted days: date, symbol, short_volume, total_volume (one row per name and day)."""
    frames = [pl.read_parquet(f) for f in sorted(finra_dir.glob("*.parquet"))]
    return pl.concat(frames).unique(["date", "symbol"], keep="last")


def lagged_ratio(daily: pl.DataFrame, sessions: pl.Series) -> pl.DataFrame:
    """short_volume_ratio keyed by the session on which it first becomes usable.

    The ratio ShortVolume / TotalVolume of day d lands on the first session strictly after d
    (published after the close of d), so a value dated t only uses files from days before t.
    """
    ses = pl.DataFrame({"date": sessions.sort()}).with_columns(pl.col("date").alias("usable"))
    ratio = daily.select(
        "symbol",
        "date",
        (pl.col("short_volume") / pl.col("total_volume")).alias("short_volume_ratio"),
    ).sort("date")
    # first session on or after d + 1 calendar day = first session strictly after d
    nxt = ratio.with_columns((pl.col("date") + pl.duration(days=1)).alias("_from")).sort("_from")
    nxt = nxt.join_asof(
        ses.sort("date").rename({"date": "_s"}),
        left_on="_from",
        right_on="_s",
        strategy="forward",
    )
    return (
        nxt.filter(pl.col("usable").is_not_null())
        .sort("symbol", "usable", "date")
        .unique(["symbol", "usable"], keep="last")  # two files mapping to one session: newest
        .select("symbol", pl.col("usable").alias("date"), pl.col("short_volume_ratio"))
    )
