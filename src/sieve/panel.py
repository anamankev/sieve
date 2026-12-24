"""Wide (days x securities) panel built from drift's point-in-time CRSP files.

Inputs (produced by `drift extract` and `drift build-panel`, never committed):
    <drift>/data/raw/crsp_daily/<year>.parquet  permno date ret open high low close volume
                                                 shares primaryexch delisting
    <drift>/data/panel/<year>.parquet            date permno ret ret_oc close spread vol adv mktcap

The panel is cached as float32 .npy files and memory-mapped, so a formula only pulls the fields
it uses into RAM.

Point-in-time rules:
- Prices are adjusted with a total-return index anchored at each stock's *first* observation,
  so a split or dividend never changes an earlier price (anchoring at the latest date would leak).
- The universe on day t uses market cap, price and history at the close of t-1 only.
- Delisted stocks stay in; their delisting return is in `returns` on the last day.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl

from sieve.backtest import CostInputs
from sieve.dsl import FIELDS
from sieve.factors import FACTOR_COLUMNS, factor_matrix, load_factors
from sieve.ops import Array, Mask
from sieve.registry import HoldoutToken, Period, Splits

UNIVERSE_SIZE = 1000  # largest names by market cap: liquid enough that costs are estimable
MIN_PRICE = 5.0  # dollars; excludes penny stocks whose spreads the estimators miss
MIN_HISTORY = 60  # valid daily returns in the prior year before a stock can enter
WARMUP_DAYS = 252  # longest operator window; signals start fully formed on the first scored day
NO_IMPACT_ADV = 1e30  # dollars a day; makes the square-root impact term vanish
CACHE_VERSION = 1

# Nasdaq volume double-counts dealer trades before 2004; divisors from Gao and Ritter (2010),
# the same table drift applies (drift.research.NASDAQ_VOLUME_DIVISORS).
NASDAQ_VOLUME_DIVISORS = (
    (dt.date(2001, 2, 1), 2.0),
    (dt.date(2002, 1, 1), 1.8),
    (dt.date(2004, 1, 1), 1.6),
)


class PanelError(RuntimeError):
    pass


@dataclass(frozen=True)
class Panel:
    dates: np.ndarray  # datetime64[D], (T,)
    permnos: np.ndarray  # int64, (N,)
    fields: Mapping[str, Array]  # each (T, N); may be memory-mapped float32
    universe: Mask  # (T, N): member on day t, decided at the close of t-1
    first_scored: int = 0  # rows before this are warm-up and never scored
    factors: Array | None = None  # (T, K) factor returns aligned to dates, if available
    factor_names: tuple[str, ...] = FACTOR_COLUMNS
    periods_per_year: int = 252  # trading days: 252 for US equities, 365 for crypto
    commission: float = 0.0  # per unit traded
    short_fee_annual: float = 0.0  # financing charged on short notional
    sell_fee: float = 0.0000278  # SEC Section 31 fee for US equities
    universe_note: str = "the 1,000 largest US common stocks by prior-day market cap"
    fixed_half_spread: float | None = None
    # US equities: 5 bp half-spread at $100M ADV, scaled by 1/sqrt(ADV) (see backtest).
    half_spread_at_ref: float | None = 0.0005
    quantile: float = 0.1  # long/short leg size as a fraction of the scored names
    aum: float = 50e6  # reference book size for impact costs
    capacity_aum: tuple[float, ...] = (1e7, 5e7, 2.5e8, 1e9)

    def __post_init__(self) -> None:
        shape = (self.dates.size, self.permnos.size)
        if self.universe.shape != shape:
            raise PanelError("universe shape does not match dates x permnos")
        for name, arr in self.fields.items():
            if arr.shape != shape:
                raise PanelError(f"field {name} has shape {arr.shape}, expected {shape}")
        if self.factors is not None and self.factors.shape != (shape[0], len(self.factor_names)):
            raise PanelError("factors must be (days, number of factor names)")
        if self.dates.size > 1 and not (np.diff(self.dates.astype("int64")) > 0).all():
            raise PanelError("dates must be strictly increasing")

    def field(self, name: str) -> Array:
        return np.ascontiguousarray(self.fields[name], dtype=np.float64)

    @property
    def available_fields(self) -> frozenset[str]:
        return frozenset(self.fields)

    def cost_inputs(self) -> CostInputs:
        shape = self.universe.shape
        if "adv" not in self.fields and self.fixed_half_spread is None:
            raise PanelError("a panel without dollar volume needs a fixed half-spread")
        return CostInputs(
            self.field("spread") if "spread" in self.fields else np.full(shape, np.nan),
            self.field("volatility"),
            # Portfolios have no dollar volume: a very large one leaves only the fixed charge.
            self.field("adv") if "adv" in self.fields else np.full(shape, NO_IMPACT_ADV),
            commission=self.commission,
            short_fee_annual=self.short_fee_annual,
            sell_fee=self.sell_fee,
            fixed_half_spread=self.fixed_half_spread,
            half_spread_at_ref=self.half_spread_at_ref,
        )

    def scored_mask(self) -> Mask:
        m = np.array(self.universe, dtype=bool, copy=True)
        m[: self.first_scored] = False
        return m

    def window(self, period: Period, splits: Splits, token: HoldoutToken | None = None) -> Panel:
        """Rows of one research period plus warm-up. The holdout needs a token from the registry."""
        if period is Period.HOLDOUT and token is None:
            raise PermissionError("holdout data requires Registry.open_holdout()")
        start, end = splits.bounds(period)
        i0 = int(np.searchsorted(self.dates, np.datetime64(start, "D")))
        i1 = int(np.searchsorted(self.dates, np.datetime64(end, "D"), side="right"))
        if i1 - i0 < 2:
            raise PanelError(f"no data in the {period.value} period")
        lo = max(0, i0 - WARMUP_DAYS)
        # Keep only securities that are in the universe at some point in the scored rows.
        cols = np.flatnonzero(np.asarray(self.universe[i0:i1]).any(axis=0))
        rows = slice(lo, i1)
        return replace(
            self,
            dates=self.dates[rows],
            permnos=self.permnos[cols],
            fields={k: np.asarray(v[rows][:, cols]) for k, v in self.fields.items()},
            universe=np.asarray(self.universe[rows][:, cols], dtype=bool),
            first_scored=i0 - lo,
            factors=None if self.factors is None else np.asarray(self.factors[rows]),
        )


# ---------------------------------------------------------------------------------------------
# Building from drift
# ---------------------------------------------------------------------------------------------


def _year_frame(drift_data: Path, year: int) -> pl.LazyFrame:
    raw = drift_data / "raw" / "crsp_daily" / f"{year}.parquet"
    feat = drift_data / "panel" / f"{year}.parquet"
    for p in (raw, feat):
        if not p.exists():
            raise PanelError(f"missing {p}; run `drift extract` and `drift build-panel` first")
    divisor = pl.lit(1.0)
    for cutoff, d in reversed(NASDAQ_VOLUME_DIVISORS):
        divisor = pl.when(pl.col("date") < cutoff).then(d).otherwise(divisor)
    r = (
        pl.scan_parquet(raw)
        .with_columns(pl.col("date").cast(pl.Date), pl.col("permno").cast(pl.Int64))
        .with_columns(
            pl.when(pl.col("primaryexch") == "Q")
            .then(pl.col("volume") / divisor)
            .otherwise(pl.col("volume"))
            .alias("volume"),
            pl.col("close").abs().alias("close"),
            pl.col("open").abs().alias("open"),
            pl.col("high").abs().alias("high"),
            pl.col("low").abs().alias("low"),
        )
        .select("permno", "date", "open", "high", "low", "close", "volume", "shares")
    )
    f = (
        pl.scan_parquet(feat)
        .with_columns(pl.col("date").cast(pl.Date), pl.col("permno").cast(pl.Int64))
        .select("permno", "date", "ret", "spread", "vol", "adv", "mktcap")
    )
    return f.join(r, on=["permno", "date"], how="left")


def _with_universe(lf: pl.LazyFrame, size: int) -> pl.LazyFrame:
    def lag(c: str) -> pl.Expr:
        return pl.col(c).shift(1).over("permno", order_by="date")

    hist = (
        pl.col("ret").is_not_null().cast(pl.Int32).rolling_sum(WARMUP_DAYS, min_samples=1)
    ).over("permno", order_by="date")
    return (
        lf.with_columns(hist.alias("_hist"))
        .with_columns(
            lag("mktcap").alias("_cap"), lag("close").alias("_px"), lag("_hist").alias("_h")
        )
        .with_columns(
            pl.when(
                (pl.col("_px") >= MIN_PRICE) & (pl.col("_h") >= MIN_HISTORY) & (pl.col("_cap") > 0)
            )
            .then(pl.col("_cap"))
            .otherwise(None)
            .rank("ordinal", descending=True)
            .over("date")
            .alias("_rank")
        )
        .with_columns((pl.col("_rank") <= size).fill_null(False).alias("member"))
    )


def _adjusted(df: pl.DataFrame, carry: pl.DataFrame) -> pl.DataFrame:
    """Causal total-return adjustment anchored at each permno's first observation.

    carry holds, per permno, the log total-return index and anchor price at the end of the
    previous year, so the build streams one year at a time.
    """
    df = df.sort("permno", "date").join(carry, on="permno", how="left")
    log_tri = pl.col("_log0").fill_null(0.0) + (
        pl.col("ret").fill_null(0.0).clip(lower_bound=-0.999999).log1p().cum_sum().over("permno")
    )
    anchor = pl.coalesce(pl.col("_anchor"), pl.col("close").drop_nulls().first().over("permno"))
    df = df.with_columns(log_tri.alias("_log"), anchor.alias("_anc"))
    df = df.with_columns((pl.col("_anc") * pl.col("_log").exp()).alias("adj_close"))
    factor = pl.col("adj_close") / pl.col("close")
    return df.with_columns(
        (pl.col("open") * factor).alias("adj_open"),
        (pl.col("high") * factor).alias("adj_high"),
        (pl.col("low") * factor).alias("adj_low"),
        (pl.col("volume") / pl.col("shares")).alias("turnover"),
        (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
    )


def _next_carry(df: pl.DataFrame) -> pl.DataFrame:
    return df.group_by("permno").agg(
        pl.col("_log").last().alias("_log0"), pl.col("_anc").drop_nulls().first().alias("_anchor")
    )


FIELD_SOURCE = {
    "open": "adj_open",
    "high": "adj_high",
    "low": "adj_low",
    "close": "adj_close",
    "returns": "ret",
    "turnover": "turnover",
    "dollar_volume": "dollar_volume",
    "mktcap": "mktcap",
    "spread": "spread",
    "volatility": "vol",
    "adv": "adv",
}
if not set(FIELD_SOURCE) <= set(FIELDS):  # pragma: no cover - import-time consistency check
    raise PanelError("FIELD_SOURCE uses fields unknown to dsl.FIELDS")


def build_from_drift(
    drift_root: Path,
    first_year: int,
    last_year: int,
    cache_dir: Path,
    universe_size: int = UNIVERSE_SIZE,
) -> Path:
    """Build (or reuse) the cached wide panel; returns the cache directory."""
    drift_data = drift_root / "data"
    key_src = json.dumps([CACHE_VERSION, first_year, last_year, universe_size])
    out = cache_dir / hashlib.sha256(key_src.encode()).hexdigest()[:12]
    if (out / "done.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)

    # Pass 1: universe per year, with the previous year as warm-up for lags and history.
    members: list[pl.DataFrame] = []
    day_lists: list[np.ndarray] = []
    for year in range(first_year, last_year + 1):
        years = [y for y in (year - 1, year) if (drift_data / "panel" / f"{y}.parquet").exists()]
        lf = pl.concat([_year_frame(drift_data, y) for y in years])
        m = (
            _with_universe(lf, universe_size)
            .filter(pl.col("date").dt.year() == year)
            .select("permno", "date", "member")
            .collect()
        )
        day_lists.append(m["date"].unique().to_numpy().astype("datetime64[D]"))
        members.append(m.filter(pl.col("member")))  # keep members only: bounded memory
    member = pl.concat(members)
    permnos = np.sort(member["permno"].unique().to_numpy()).astype(np.int64)
    dates = np.sort(np.concatenate(day_lists))
    t_len, n = dates.size, permnos.size
    if n == 0:
        raise PanelError("empty universe")

    # Pass 2: one year at a time for the chosen permnos, written into memory-mapped arrays.
    np.save(out / "dates.npy", dates)
    np.save(out / "permnos.npy", permnos)
    uni = np.lib.format.open_memmap(out / "universe.npy", "w+", np.bool_, (t_len, n))
    arrays = {
        name: np.lib.format.open_memmap(out / f"{name}.npy", "w+", np.float32, (t_len, n))
        for name in FIELD_SOURCE
    }
    for arr in arrays.values():
        arr[:] = np.nan
    keep_list = permnos.tolist()
    carry = pl.DataFrame(schema={"permno": pl.Int64, "_log0": pl.Float64, "_anchor": pl.Float64})
    for year in range(first_year, last_year + 1):
        frame = _year_frame(drift_data, year).filter(pl.col("permno").is_in(keep_list)).collect()
        frame = _adjusted(frame, carry)
        carry = pl.concat(
            [carry.join(_next_carry(frame), on="permno", how="anti"), _next_carry(frame)]
        )
        frame = frame.join(member, on=["permno", "date"], how="left")
        di = np.searchsorted(dates, frame["date"].to_numpy().astype("datetime64[D]"))
        pj = np.searchsorted(permnos, frame["permno"].to_numpy())
        uni[di, pj] = frame["member"].fill_null(False).to_numpy()
        for name, col in FIELD_SOURCE.items():
            arrays[name][di, pj] = frame[col].cast(pl.Float32).fill_null(np.nan).to_numpy()
    uni.flush()
    for arr in arrays.values():
        arr.flush()
    del arrays, uni
    raw = drift_data / "raw"
    if (raw / "ff5.parquet").exists() and (raw / "ff3.parquet").exists():
        np.save(out / "factors.npy", factor_matrix(load_factors(raw), dates))
    (out / "done.json").write_text(
        json.dumps({"first_year": first_year, "last_year": last_year, "n": n, "t": t_len})
    )
    return out


def load(cache: Path) -> Panel:
    """Load a cached panel; meta.json (written by non-equity builders) overrides the defaults."""
    fpath = cache / "factors.npy"
    meta_path = cache / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        return Panel(
            dates=np.load(cache / "dates.npy"),
            permnos=np.load(cache / "permnos.npy"),
            fields={f: np.load(cache / f"{f}.npy", mmap_mode="r") for f in meta["fields"]},
            universe=np.load(cache / "universe.npy", mmap_mode="r"),
            factors=np.load(fpath) if fpath.exists() else None,
            factor_names=tuple(meta["factor_names"]),
            periods_per_year=int(meta["periods_per_year"]),
            commission=float(meta["commission"]),
            short_fee_annual=float(meta["short_fee_annual"]),
            sell_fee=float(meta["sell_fee"]),
            universe_note=str(meta["universe_note"]),
            fixed_half_spread=meta.get("fixed_half_spread"),
            half_spread_at_ref=meta.get("half_spread_at_ref"),
            aum=float(meta.get("aum", 50e6)),
            quantile=float(meta.get("quantile", 0.1)),
            capacity_aum=tuple(float(x) for x in meta.get("capacity_aum", (1e7, 5e7, 2.5e8, 1e9))),
        )
    return Panel(
        factors=np.load(fpath) if fpath.exists() else None,
        dates=np.load(cache / "dates.npy"),
        permnos=np.load(cache / "permnos.npy"),
        fields={f: np.load(cache / f"{f}.npy", mmap_mode="r") for f in FIELD_SOURCE},
        universe=np.load(cache / "universe.npy", mmap_mode="r"),
    )


# ---------------------------------------------------------------------------------------------
# Synthetic panels for tests and demos (no licensed data)
# ---------------------------------------------------------------------------------------------


def synthetic(
    *,
    n_days: int = 600,
    n_names: int = 200,
    seed: int = 0,
    planted_ic: float = 0.0,
    start: str = "2010-01-04",
    persistence: float = 0.0,
) -> Panel:
    """Random-walk prices; if planted_ic > 0, `turnover` predicts the return two days later.

    The returns on day t+2 load on the cross-sectional z-score of turnover on day t, which is the
    first return a signal stamped on day t can earn under the execution lag.
    """
    rng = np.random.default_rng(seed)
    t_len, n = n_days, n_names
    sigma = 0.02
    shocks = rng.standard_normal((t_len, n))
    info = shocks.copy()  # AR(1) with unit variance; persistence 0 is white noise
    for t in range(1, t_len):
        info[t] = persistence * info[t - 1] + np.sqrt(1.0 - persistence**2) * shocks[t]
    noise = rng.standard_normal((t_len, n))
    ret = sigma * noise
    if planted_ic > 0:
        k = planted_ic / np.sqrt(1.0 - planted_ic**2)
        ret[2:] = sigma * (noise[2:] + k * info[:-2]) / np.sqrt(1.0 + k * k)
    close = 50.0 * np.exp(np.cumsum(np.log1p(ret), axis=0))
    intraday = np.abs(rng.standard_normal((t_len, n))) * 0.01
    shares = rng.uniform(5e7, 5e8, n)
    turnover = np.exp(-5.0 + 0.5 * info)
    volume = turnover * shares
    vol = np.full((t_len, n), sigma)
    adv = close * volume
    fields = {
        "open": close / (1.0 + rng.normal(0.0, 0.005, (t_len, n))),
        "high": close * (1.0 + intraday),
        "low": close * (1.0 - intraday),
        "close": close,
        "returns": ret,
        "turnover": turnover,
        "dollar_volume": close * volume,
        "mktcap": close * shares,
        "spread": np.full((t_len, n), 0.001),
        "volatility": vol,
        "adv": adv,
        "trades": volume / 100.0,
        "taker_buy_ratio": np.clip(0.5 + 0.02 * rng.standard_normal((t_len, n)), 0.0, 1.0),
        "funding": 0.0003 * rng.standard_normal((t_len, n)),
        "basis": 0.001 * rng.standard_normal((t_len, n)),
        "book_to_market": 0.1 * rng.standard_normal((t_len, n)),
        "earnings_yield": 0.1 * rng.standard_normal((t_len, n)),
        "sales_to_price": 0.1 * rng.standard_normal((t_len, n)),
        "gross_profitability": 0.1 * rng.standard_normal((t_len, n)),
        "roe": 0.1 * rng.standard_normal((t_len, n)),
        "accruals": 0.1 * rng.standard_normal((t_len, n)),
        "leverage": 0.1 * rng.standard_normal((t_len, n)),
        "asset_growth": 0.1 * rng.standard_normal((t_len, n)),
        "sue": rng.standard_normal((t_len, n)),
        "days_since_filing": rng.integers(0, 63, (t_len, n)).astype(float),
        "short_volume_ratio": np.clip(0.4 + 0.1 * rng.standard_normal((t_len, n)), 0.0, 1.0),
    }
    dates = np.busday_offset(np.datetime64(start, "D"), np.arange(t_len), roll="forward")
    return Panel(
        dates=dates.astype("datetime64[D]"),
        permnos=np.arange(10001, 10001 + n, dtype=np.int64),
        fields=fields,
        universe=np.ones((t_len, n), dtype=bool),
        factors=rng.normal(0.0, 0.01, (t_len, len(FACTOR_COLUMNS))),
    )
