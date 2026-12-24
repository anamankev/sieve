"""Kenneth French's 49 US industry portfolios as a set of separate market-history eras.

Two public files are used: daily value-weighted returns, and the monthly file, which also holds
firm counts, average firm size and book-to-market. Each era is its own panel with 252 sessions of
warm-up, so no formula can reach into an earlier era and no era depends on another.

When each number is usable:
- returns, close, volatility: at the close of the day itself;
- mktcap (firms x average firm size): the value of the previous calendar month;
- book_to_market: the row of year t is formed at the end of June t from book equity of the fiscal
  year ending in t-1 and market equity of December t-1, so it is used from July t to June t+1.

The portfolios have no quotes or volume. Costs are a flat charge per dollar traded, the same in
every era, with no impact term: a convention that penalizes turnover, not an estimate.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from sieve.ops import Array
from sieve.panel import WARMUP_DAYS

DAILY = "49_Industry_Portfolios_Daily.csv"
MONTHLY = "49_Industry_Portfolios.csv"
FIELDS = ("returns", "close", "volatility", "mktcap", "book_to_market")
VOL_DAYS = 21
MIN_VOL_DAYS = 15
QUANTILE = 0.3
COST = 0.0010  # per dollar traded
UNIVERSE_NOTE = (
    "49 US industry portfolios, value-weighted (39 to 49 exist on a given day); each asset is an "
    "industry, not a stock"
)


def section(lines: list[str], title: str, key: str) -> tuple[list[str], np.ndarray, Array]:
    """(industry names, integer row keys, values) of one titled block; missing codes are NaN."""
    at = next((i for i, x in enumerate(lines) if x.strip() == title), None)
    if at is None:
        raise ValueError(f"no section titled {title!r}")
    names = [x.strip() for x in lines[at + 1].split(",")[1:]]
    keys, rows = [], []
    for line in lines[at + 2 :]:
        cells = [c.strip() for c in line.split(",")]
        if not re.fullmatch(key, cells[0]):
            break
        if len(cells) != len(names) + 1:
            raise ValueError(f"{title}: row {cells[0]} has {len(cells) - 1} values")
        keys.append(int(cells[0]))
        rows.append([float(c) for c in cells[1:]])
    v = np.array(rows, dtype=np.float64)
    v[np.isclose(v, -99.99) | np.isclose(v, -999.0)] = np.nan
    k = np.array(keys, dtype=np.int64)
    if k.size == 0 or not (np.diff(k) > 0).all():
        raise ValueError(f"{title}: no rows, or rows out of order")
    return names, k, v


def _lookup(keys: np.ndarray, values: Array, wanted: np.ndarray) -> Array:
    """Rows of `values` for the wanted keys; NaN where a key is absent."""
    pos = np.clip(np.searchsorted(keys, wanted), 0, keys.size - 1)
    out = values[pos].copy()
    out[keys[pos] != wanted] = np.nan
    return out


def _rolling_std(ret: Array) -> Array:
    out = np.full(ret.shape, np.nan)
    for t in range(ret.shape[0]):
        w = ret[max(0, t + 1 - VOL_DAYS) : t + 1]
        enough = np.isfinite(w).sum(axis=0) >= MIN_VOL_DAYS
        if enough.any():
            out[t, enough] = np.nanstd(w[:, enough], axis=0, ddof=1)
    return out


def build(raw: Path, out: Path, first: dt.date, last: dt.date) -> Path:
    """Write the panel of one era, scored from `first` to `last`, to `out`."""
    daily = (raw / DAILY).read_text(encoding="latin-1").splitlines()
    monthly = (raw / MONTHLY).read_text(encoding="latin-1").splitlines()
    names, days, ret = section(daily, "Average Value Weighted Returns -- Daily", r"\d{8}")
    n1, months, firms = section(monthly, "Number of Firms in Portfolios", r"\d{6}")
    n2, months2, size = section(monthly, "Average Firm Size", r"\d{6}")
    n3, years, bm = section(monthly, "Sum of BE / Sum of ME", r"\d{4}")
    if not (names == n1 == n2 == n3) or not np.array_equal(months, months2):
        raise ValueError("the daily and monthly files do not describe the same portfolios")

    lo = int(np.searchsorted(days, int(first.strftime("%Y%m%d"))))
    hi = int(np.searchsorted(days, int(last.strftime("%Y%m%d")), side="right"))
    if lo < WARMUP_DAYS:
        raise ValueError(f"only {lo} sessions of warm-up before {first}")
    rows = slice(lo - WARMUP_DAYS, hi)
    days, ret = days[rows], ret[rows] / 100.0
    y, m = days // 10000, days // 100 % 100
    prev_month = np.where(m == 1, (y - 1) * 100 + 12, y * 100 + m - 1)
    seen = np.isfinite(ret)
    # The index starts at 100 on the first row of the era, so its lookback is the same in all eras.
    index = 100.0 * np.exp(np.cumsum(np.log1p(np.where(seen, ret, 0.0)), axis=0))
    fields = {
        "returns": ret,
        "close": np.where(seen, index, np.nan),
        "volatility": _rolling_std(ret),
        "mktcap": _lookup(months, firms * size * 1e6, prev_month),
        "book_to_market": _lookup(years, bm, np.where(m >= 7, y, y - 1)),
    }
    member = np.zeros(ret.shape, dtype=bool)
    member[1:] = seen[:-1]  # decided at the previous close

    out.mkdir(parents=True, exist_ok=True)
    iso = [f"{d // 10000:04d}-{d // 100 % 100:02d}-{d % 100:02d}" for d in days.tolist()]
    np.save(out / "dates.npy", np.array(iso, dtype="datetime64[D]"))
    np.save(out / "permnos.npy", np.arange(len(names), dtype=np.int64))
    np.save(out / "universe.npy", member)
    for f, a in fields.items():
        np.save(out / f"{f}.npy", a.astype(np.float32))
    held = np.where(member & seen, ret, np.nan)
    mkt = np.full(len(days), np.nan)
    mkt[1:] = np.nanmean(held[1:], axis=1)
    np.save(out / "factors.npy", mkt[:, None])
    per_year = round((hi - lo) / ((last - first).days / 365.25))
    meta = {
        "fields": list(FIELDS),
        "symbols": names,
        "factor_names": ["mkt_ew"],
        "periods_per_year": per_year,  # US markets also traded on Saturdays until 1952
        "commission": 0.0,
        "short_fee_annual": 0.0,
        "sell_fee": 0.0,
        "fixed_half_spread": COST,
        "aum": 50e6,
        "quantile": QUANTILE,
        "universe_note": UNIVERSE_NOTE,
        "warmup_days": WARMUP_DAYS,
        "raw_sha256": {
            f: hashlib.sha256((raw / f).read_bytes()).hexdigest() for f in (DAILY, MONTHLY)
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out
