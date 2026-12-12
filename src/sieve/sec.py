"""Point-in-time company fundamentals from the SEC's Financial Statement Data Sets (free).

Source: https://www.sec.gov/files/dera/data/financial-statement-data-sets/{YYYY}q{N}.zip,
quarterly zips of every 10-K and 10-Q in XBRL (sub.txt: one row per filing with cik, form,
period, filed date and XBRL instance file name; num.txt: one row per reported number).
The SEC's fair-access policy requires a User-Agent with a contact address: SEC_CONTACT.

Point in time: a filing's numbers are usable from the first session after its `filed` date.
Tickers: the instance file is named after the filer's ticker at filing time ("sivb-20221231"),
which links delisted and renamed companies that no current ticker list contains.
Flows (income, cash flow) come from 10-K annual figures; balance-sheet items and shares from
the latest 10-K or 10-Q.
"""

from __future__ import annotations

import io
import os
import re
import time
import zipfile
from pathlib import Path

import httpx
import polars as pl

BASE = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/"
FIRST_QUARTER = (2015, 1)
FORMS = ("10-K", "10-Q")
BLANK_CHECK_SIC = 6770  # SPACs: shells with no operating business
TAGS = {
    "assets": ("Assets",),
    "liabilities": ("Liabilities",),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "gross_profit": ("GrossProfit",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "cfo": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "shares": ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"),
}
BALANCE = ("assets", "liabilities", "equity")
FLOWS = ("revenue", "gross_profit", "net_income", "cfo")
TICKER = re.compile(r"^([a-z]{1,5})-\d{8}")


def contact() -> str:
    c = os.environ.get("SEC_CONTACT")
    if not c:
        raise RuntimeError("set SEC_CONTACT (an email) for the SEC's fair-access User-Agent")
    return f"sieve research {c}"


def quarters(last: tuple[int, int]) -> list[tuple[int, int]]:
    out, (y, q) = [], FIRST_QUARTER
    while (y, q) <= last:
        out.append((y, q))
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def _tsv(raw: bytes) -> pl.DataFrame:
    return pl.read_csv(
        io.BytesIO(raw),
        separator="\t",
        quote_char=None,
        infer_schema=False,
        encoding="utf8-lossy",
        truncate_ragged_lines=True,
    )


def parse_quarter(sub_raw: bytes, num_raw: bytes) -> pl.DataFrame:
    """One row per 10-K/10-Q filing with a ticker-named instance: ids and the tagged values."""
    sub = _tsv(sub_raw).filter(pl.col("form").is_in(FORMS))
    sub = sub.with_columns(
        pl.col("instance").str.extract(TICKER.pattern, 1).str.to_uppercase().alias("ticker")
    ).filter(pl.col("ticker").is_not_null())
    sub = sub.select(
        "adsh",
        pl.col("cik").cast(pl.Int64),
        "ticker",
        "form",
        pl.col("sic").cast(pl.Int64, strict=False),
        pl.col("period").str.to_date("%Y%m%d"),
        pl.col("filed").str.to_date("%Y%m%d"),
    )
    tag_to_field = {t: f for f, ts in TAGS.items() for t in ts}
    num = _tsv(num_raw).filter(pl.col("tag").is_in(list(tag_to_field)))
    if "segments" not in num.columns:
        num = num.with_columns(pl.lit(None, dtype=pl.Utf8).alias("segments"))
    num = num.filter(pl.col("coreg").is_null() | (pl.col("coreg") == "")).select(
        "adsh",
        "tag",
        pl.col("ddate").str.to_date("%Y%m%d"),
        pl.col("qtrs").cast(pl.Int64),
        pl.col("value").cast(pl.Float64, strict=False),
        (pl.col("segments").is_null() | (pl.col("segments") == "")).alias("total"),
    )
    num = num.join(sub.select("adsh", "period", "form"), on="adsh").with_columns(
        pl.col("tag").replace_strict(tag_to_field).alias("field"),
        pl.col("tag")
        .replace_strict({t: i for ts in TAGS.values() for i, t in enumerate(ts)})
        .alias("pref"),
    )
    is_balance = pl.col("field").is_in(BALANCE) & (pl.col("qtrs") == 0)
    is_flow = pl.col("field").is_in(FLOWS) & (pl.col("qtrs") == 4) & (pl.col("form") == "10-K")
    current = (is_balance | is_flow) & (pl.col("ddate") == pl.col("period")) & pl.col("total")
    values = (
        num.filter(current)
        .sort("adsh", "field", "pref")
        .group_by("adsh", "field")
        .agg(pl.col("value").first())
    )
    # Shares: the cover-page count (latest date in the filing); summed over share classes
    # only when no total is reported.
    sh = num.filter((pl.col("field") == "shares") & (pl.col("qtrs") == 0))
    sh = sh.filter(pl.col("ddate") == pl.col("ddate").max().over("adsh"))
    shares = (
        sh.sort("adsh", "pref")
        .group_by("adsh")
        .agg(
            pl.when(pl.col("total").any())
            .then(pl.col("value").filter(pl.col("total")).first())
            .otherwise(pl.col("value").sum())
            .alias("value")
        )
        .with_columns(pl.lit("shares").alias("field"))
        .select("adsh", "field", "value")
    )
    wide = pl.concat([values, shares]).pivot(on="field", index="adsh", values="value")
    for f in TAGS:
        if f not in wide.columns:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(f))
    return sub.join(wide.select("adsh", *TAGS), on="adsh", how="left")


def download(out_dir: Path, last: tuple[int, int]) -> int:
    """Download and compact each quarter (resumable); returns filings written this call."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with httpx.Client(timeout=300.0, headers={"User-Agent": contact()}) as client:
        for y, q in quarters(last):
            target = out_dir / f"{y}q{q}.parquet"
            if target.exists():
                continue
            r = client.get(f"{BASE}{y}q{q}.zip")
            if r.status_code == 404:  # not published yet
                continue
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                df = parse_quarter(z.read("sub.txt"), z.read("num.txt"))
            tmp = target.with_suffix(".tmp")
            df.write_parquet(tmp)
            tmp.replace(target)
            n += df.height
            time.sleep(0.5)  # well under the SEC's 10 requests a second
    return n


def filings(sec_dir: Path) -> pl.DataFrame:
    """All compacted filings, with annual growth and the date each becomes usable."""
    df = pl.concat([pl.read_parquet(f) for f in sorted(sec_dir.glob("*.parquet"))])
    df = df.unique("adsh").sort("ticker", "filed")
    annual = (
        df.filter(pl.col("form") == "10-K")
        .sort("cik", "period")
        .with_columns(
            (pl.col("assets") / pl.col("assets").shift(1).over("cik") - 1.0).alias("asset_growth")
        )
        .select("adsh", "asset_growth")
    )
    return df.join(annual, on="adsh", how="left")
