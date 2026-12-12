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
EPS_TAGS = ("EarningsPerShareDiluted", "EarningsPerShareBasic")  # quarterly EPS, for SUE
EPS_COLUMNS = ("eps_q", "eps_py")  # this quarter's EPS and the same quarter a year earlier
SUE_HISTORY = 8  # prior quarterly changes whose std scales the surprise
SUE_MIN_HISTORY = 4  # fewer prior changes than this and the surprise is scaled by price instead
BALANCE = ("assets", "liabilities", "equity")
FLOWS = ("revenue", "gross_profit", "net_income", "cfo")
EPS_MATCH_DAYS = 15  # fiscal quarters of 52/53-week years drift a few days from calendar ones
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
    tag_to_field = {t: f for f, ts in TAGS.items() for t in ts} | {t: "eps" for t in EPS_TAGS}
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
        .replace_strict({t: i for ts in (*TAGS.values(), EPS_TAGS) for i, t in enumerate(ts)})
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
    # Quarterly EPS (10-Q only; a 10-K does not report the fourth quarter alone): this quarter
    # and, from the same filing, the comparative figure a year earlier, so both are on the
    # same per-share basis even after a split. Same tag for both; diluted preferred.
    eps = num.filter(
        (pl.col("field") == "eps") & (pl.col("qtrs") == 1) & (pl.col("form") == "10-Q")
        & pl.col("total") & pl.col("value").is_not_null()
    )  # fmt: skip
    year_ago = (pl.col("ddate") - pl.col("period").dt.offset_by("-1y")).dt.total_days().abs()
    eps_cur = eps.filter(pl.col("ddate") == pl.col("period")).select(
        "adsh", "tag", "pref", pl.col("value").alias("eps_q")
    )
    eps_prev = (
        eps.filter(year_ago <= EPS_MATCH_DAYS)
        .sort("adsh", "tag", year_ago)
        .unique(["adsh", "tag"], keep="first", maintain_order=True)
        .select("adsh", "tag", pl.col("value").alias("eps_py"))
    )
    eps_pair = (
        eps_cur.join(eps_prev, on=["adsh", "tag"])
        .sort("adsh", "pref")
        .group_by("adsh", maintain_order=True)
        .agg(pl.col("eps_q").first(), pl.col("eps_py").first())
    )
    wide = pl.concat([values, shares]).pivot(on="field", index="adsh", values="value")
    for f in TAGS:
        if f not in wide.columns:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(f))
    out = sub.join(wide.select("adsh", *TAGS), on="adsh", how="left")
    return out.join(eps_pair, on="adsh", how="left")


def download(out_dir: Path, last: tuple[int, int]) -> int:
    """Download and compact each quarter (resumable); returns filings written this call."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with httpx.Client(timeout=300.0, headers={"User-Agent": contact()}) as client:
        for y, q in quarters(last):
            target = out_dir / f"{y}q{q}.parquet"
            if target.exists() and set(EPS_COLUMNS) <= set(pl.read_parquet_schema(target)):
                continue  # compacted files from before the EPS columns are parsed again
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
    """All compacted filings, with annual growth, earnings surprise inputs and availability.

    Earnings surprise (seasonal random walk): eps_chg = this quarter's EPS minus the same
    quarter a year earlier, both from the same 10-Q. eps_chg_std = std of the previous
    SUE_HISTORY quarterly changes of the same company (only filings strictly before this one,
    so nothing from the future), null with fewer than SUE_MIN_HISTORY of them. stocks.py
    scales by the std, or by price when the std is missing; both are known on the filing day.
    """
    frames = [pl.read_parquet(f) for f in sorted(sec_dir.glob("*.parquet"))]
    df = pl.concat(frames, how="diagonal_relaxed")  # older compact files lack the EPS columns
    for c in EPS_COLUMNS:
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    df = df.unique("adsh").sort("ticker", "filed")
    annual = (
        df.filter(pl.col("form") == "10-K")
        .sort("cik", "period")
        .with_columns(
            (pl.col("assets") / pl.col("assets").shift(1).over("cik") - 1.0).alias("asset_growth")
        )
        .select("adsh", "asset_growth")
    )
    chg = (
        df.filter(pl.col("eps_q").is_not_null() & pl.col("eps_py").is_not_null())
        .sort("cik", "period", "filed")
        .unique(["cik", "period"], keep="first", maintain_order=True)
        .with_columns((pl.col("eps_q") - pl.col("eps_py")).alias("eps_chg"))
        .with_columns(
            pl.col("eps_chg")
            .shift(1)
            .rolling_std(window_size=SUE_HISTORY, min_samples=SUE_MIN_HISTORY)
            .over("cik")
            .alias("eps_chg_std")
        )
        .select("adsh", "eps_chg", "eps_chg_std")
    )
    df = df.join(annual, on="adsh", how="left").join(chg, on="adsh", how="left")
    return df.drop(*EPS_COLUMNS)
