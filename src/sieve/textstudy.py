"""Decision 27's evaluation: do LLM reads of earnings releases predict returns beyond SUE?

Each release is linked to its stock on its event day (the first session whose close follows the
EDGAR acceptance time) through the ticker its company filed under at the time. With execution
lag 1, the event's return runs from the next close for h sessions and is measured in excess of
the universe's equal-weighted mean over the same days. Weekly cross-sections of events are
regressed on centred ranks of the primary LLM score and the controls (Fama-MacBeth), and the
weekly coefficients get a Newey-West t. Nothing here reads holdout rows without a token.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import binomtest

from sieve import backtest
from sieve.agent.nim import NimClient
from sieve.metrics import forward_returns, hac_lags, newey_west_t
from sieve.ops import Array
from sieve.panel import Panel
from sieve.stats import holm, one_sided_p
from sieve.textread import OBJECT

HORIZONS = (5, 21, 60)
PRIMARY_HORIZON = 21
COMPONENTS = ("surprise", "guidance", "tone")
CONTROLS = ("sue", "lm_tone", "size", "momentum")
MIN_EVENTS_PER_WEEK = 20
QUINTILE = 0.2


def event_rows(accepted: pl.Series, dates: np.ndarray) -> np.ndarray:
    """Row of each release's event day in dates (-1 past the end): the first session whose 16:00
    New York close follows the acceptance time (filings.event_day, vectorised). EDGAR's
    acceptanceDateTime is UTC (Apple's 16:30 New York releases read 20:30Z in summer)."""
    local = (
        pl.DataFrame({"a": accepted})
        .select(
            pl.col("a")
            .str.slice(0, 19)
            .str.to_datetime("%Y-%m-%dT%H:%M:%S", time_unit="us")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
        )
        .to_series()
    )
    first = local.dt.date() + pl.Series([dt.timedelta(days=int(h >= 16)) for h in local.dt.hour()])
    rows = np.searchsorted(dates, first.to_numpy().astype("datetime64[D]"))
    return np.where(rows < dates.size, rows, -1)


def link(
    events: pl.DataFrame, links: pl.DataFrame, symbols: list[str], panel: Panel
) -> pl.DataFrame:
    """events (cik, accession, accepted) with the panel row and column of each, keeping only
    releases whose stock is a universe member on its event day.

    links holds (cik, ticker, filed) from the SEC data sets: the ticker a company used on the
    event day is the one on its latest filing before it (the earliest one if none is earlier).
    """
    rows = event_rows(events["accepted"], panel.dates)
    ev = events.with_columns(pl.Series("row", rows)).filter(pl.col("row") >= 0)
    ev = ev.with_columns(
        pl.Series("day", panel.dates[ev["row"].to_numpy()].astype("datetime64[D]")).cast(pl.Date)
    )
    lk = links.select(pl.col("cik").cast(pl.Int64), "ticker", pl.col("filed").cast(pl.Date))
    lk = lk.unique(["cik", "filed"], keep="last").sort("filed")
    back = ev.sort("day").join_asof(lk, left_on="day", right_on="filed", by="cik")
    fwd = ev.sort("day").join_asof(
        lk, left_on="day", right_on="filed", by="cik", strategy="forward"
    )
    ev = back.with_columns(pl.col("ticker").fill_null(fwd.sort("day")["ticker"]))
    by_ticker: dict[str, list[int]] = {}
    for j, s in enumerate(symbols):
        by_ticker.setdefault(s.split("#")[0], []).append(j)
    col_of = []
    uni = np.asarray(panel.universe)
    for r, tk in zip(ev["row"].to_list(), ev["ticker"].to_list(), strict=True):
        hits = [j for j in by_ticker.get(tk or "", []) if uni[r, j]]
        col_of.append(hits[0] if len(hits) == 1 else -1)
    return ev.with_columns(pl.Series("col", col_of)).filter(pl.col("col") >= 0)


def _centred_rank(x: Array) -> Array:
    """Average ranks scaled to [-0.5, 0.5]; missing values sit at 0 (the median)."""
    out = np.zeros(x.size)
    ok = np.isfinite(x)
    if ok.sum() > 1:
        v = x[ok]
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(v.size)
        ranks[order] = np.arange(v.size)
        # average ties
        for u in np.unique(v):
            m = v == u
            ranks[m] = ranks[m].mean()
        out[ok] = ranks / (v.size - 1) - 0.5
    return out


@dataclass(frozen=True)
class Coefficient:
    name: str
    mean: float
    t: float
    p_one_sided: float
    weeks: int


def event_frame(ev: pl.DataFrame, panel: Panel) -> pl.DataFrame:
    """Per event: excess forward returns at each horizon and the controls on the event day."""
    r, c = ev["row"].to_numpy(), ev["col"].to_numpy()
    ret = panel.field("returns")
    uni = np.asarray(panel.universe)
    cols: dict[str, Array] = {}
    for h in HORIZONS:
        fwd = forward_returns(ret, h)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(np.where(uni, fwd, np.nan), axis=1)
        cols[f"xret_{h}"] = fwd[r, c] - mean[r]
    close = panel.field("close")
    with np.errstate(invalid="ignore", divide="ignore"):
        mom = np.full(r.size, np.nan)
        ok = r >= 252
        mom[ok] = close[r[ok] - 21, c[ok]] / close[r[ok] - 252, c[ok]] - 1.0
        cols["momentum"] = mom
        cols["size"] = np.log(panel.field("mktcap")[r, c])
    cols["sue"] = panel.field("sue")[r, c] if "sue" in panel.fields else np.full(r.size, np.nan)
    costs = panel.cost_inputs()
    cols["adv"] = costs.adv[r, c]
    cols["volatility"] = costs.volatility[r, c]
    return ev.with_columns([pl.Series(k, v) for k, v in cols.items()])


def fama_macbeth(
    df: pl.DataFrame, signal: str, horizon: int, controls: tuple[str, ...] = CONTROLS
) -> list[Coefficient]:
    """Weekly cross-sectional OLS of excess returns on centred ranks; NW t across weeks."""
    y_name = f"xret_{horizon}"
    names = (signal, *controls)
    week = (df["day"].cast(pl.Int32) // 7).to_numpy()
    betas = []
    for w in np.unique(week):
        part = df.filter(pl.Series(week == w))
        y = part[y_name].to_numpy()
        ok = np.isfinite(y)
        if ok.sum() < MIN_EVENTS_PER_WEEK:
            continue
        cols = []
        for n in names:
            x = part[n].to_numpy().astype(float) if n in part.columns else np.full(y.size, np.nan)
            cols.append(_centred_rank(x[ok]))
        x = np.column_stack([np.ones(ok.sum()), *cols])
        keep = [0] + [i + 1 for i, col in enumerate(cols) if np.ptp(col) > 0]
        b = np.full(len(names) + 1, np.nan)
        b[keep] = np.linalg.lstsq(x[:, keep], y[ok], rcond=None)[0]
        betas.append(b)
    if not betas:
        return []
    bm = np.array(betas)
    lags = hac_lags(math.ceil(horizon / 5), bm.shape[0])
    out = []
    for i, n in enumerate(names):
        mean, t, k = newey_west_t(bm[:, i + 1], lags)
        out.append(Coefficient(n, mean, t, one_sided_p(t) if math.isfinite(t) else 1.0, k))
    return out


def long_short(df: pl.DataFrame, signal: str, horizon: int, panel: Panel) -> dict[str, float | int]:
    """Weekly top-minus-bottom-quintile event portfolio held `horizon` sessions, gross and net
    of the equity cost model paid on entry and exit (liquidity-scaled half-spread, square-root
    impact for a position of the book's per-event share, SEC fee on sales)."""
    y_name = f"xret_{horizon}"
    week = (df["day"].cast(pl.Int32) // 7).to_numpy()
    overlap = math.ceil(horizon / 5)  # weekly cohorts alive at once
    gross, net = [], []
    for w in np.unique(week):
        part = df.filter(pl.Series(week == w))
        y = part[y_name].to_numpy()
        s = part[signal].to_numpy().astype(float)
        ok = np.isfinite(y) & np.isfinite(s)
        if ok.sum() < MIN_EVENTS_PER_WEEK:
            continue
        rk = _centred_rank(s[ok]) + 0.5
        lo, hi = rk <= QUINTILE, rk >= 1 - QUINTILE
        if not lo.any() or not hi.any():
            continue
        n_pos = lo.sum() + hi.sum()
        weight = 1.0 / (n_pos * overlap)  # gross book shared by concurrent positions
        adv = part["adv"].to_numpy()[ok]
        vol = part["volatility"].to_numpy()[ok]
        half = backtest.liquidity_half_spread(adv, panel.half_spread_at_ref or 0.0005)
        with np.errstate(invalid="ignore", divide="ignore"):
            impact = backtest.IMPACT_COEFFICIENT * vol * np.sqrt(weight * panel.aum / adv)
        impact = np.where(np.isfinite(impact), impact, backtest.MISSING_HALF_SPREAD)
        unit = np.minimum(2 * (half + impact) + panel.sell_fee, backtest.MAX_UNIT_COST)
        g = y[ok][hi].mean() - y[ok][lo].mean()
        gross.append(g)
        net.append(g - unit[hi].mean() - unit[lo].mean())
    lags = hac_lags(overlap, max(len(net), 1))
    gm, gt, n = newey_west_t(np.array(gross), lags)
    nm, nt, _ = newey_west_t(np.array(net), lags)
    return {"weeks": n, "gross_mean": gm, "gross_t": gt, "net_mean": nm, "net_t": nt}


def evaluate(df: pl.DataFrame, panel: Panel) -> dict[str, object]:
    """The registered primary test, the secondary horizons and components, and the portfolio."""
    out: dict[str, object] = {"events": df.height, "first_day": str(df["day"].min()),
                              "last_day": str(df["day"].max())}  # fmt: skip
    for h in HORIZONS:
        out[f"fm_{h}"] = [c.__dict__ for c in fama_macbeth(df, "primary", h)]
    comp = [f[0] for k in COMPONENTS if (f := fama_macbeth(df, k, PRIMARY_HORIZON))]
    adj = holm(np.array([c.p_one_sided for c in comp]))
    out["components"] = [
        {**c.__dict__, "holm_reject_5pct": bool(a)} for c, a in zip(comp, adj, strict=True)
    ]
    out["sue_alone"] = [
        c.__dict__ for c in fama_macbeth(df, "sue", PRIMARY_HORIZON, ("size", "momentum"))
    ]
    out["long_short_21"] = long_short(df, "primary", PRIMARY_HORIZON, panel)
    prim = out[f"fm_{PRIMARY_HORIZON}"]
    out["primary"] = prim[0] if prim else None  # type: ignore[index]
    return out


def lm_tone(text: str, positive: frozenset[str], negative: frozenset[str]) -> float:
    """Loughran-McDonald net tone: (positive - negative) / words, on the masked text."""
    words = [w for w in "".join(ch if ch.isalpha() else " " for ch in text.lower()).split()]
    if not words:
        return float("nan")
    pos = sum(w in positive for w in words)
    neg = sum(w in negative for w in words)
    return (pos - neg) / len(words)


PROBE_SYSTEM = """You are a financial historian. Answer from memory only.
Return one JSON object and nothing else: {"direction": 1} if the stock beat the US stock
market over the month after the given date, {"direction": -1} if it lagged, and
{"direction": 0} if you do not know."""
PROBE_PER_YEAR = 60


def recall_probe(df: pl.DataFrame, model: str, seed: int = 0) -> list[dict[str, object]]:
    """Decision 27's memorization check: given only a ticker and a release date, does the
    model know whether the stock then beat the market? Accuracy well above one half on
    answered questions before the training cutoff would mean recall, not reading."""
    client = NimClient(model, temperature=0.0)
    rng = np.random.default_rng(seed)
    years = df["day"].dt.year().to_numpy()
    picks = []
    for y in np.unique(years):
        idx = np.flatnonzero((years == y) & np.isfinite(df["xret_21"].to_numpy()))
        picks.extend(rng.choice(idx, min(PROBE_PER_YEAR, idx.size), replace=False).tolist())
    rows = df[sorted(picks)].to_dicts()

    async def ask(r: dict[str, object]) -> int:
        q = f"Ticker {r['ticker']}, quarterly results released on {r['day']}."
        try:
            reply = await client(PROBE_SYSTEM, q)
            m = OBJECT.search(reply)
            v = json.loads(m.group(0)).get("direction", 0) if m else 0
            return int(v) if v in (-1, 0, 1) else 0
        except Exception:  # an unanswered probe counts as "do not know"
            return 0

    async def run_all() -> list[int]:
        out = []
        for r in rows:  # sequential: the probe is small and the free tier is rate limited
            out.append(await ask(r))
            await asyncio.sleep(1.8)
        return out

    answers = asyncio.run(run_all())
    res = []
    days = [r["day"] for r in rows]
    for y in sorted({d.year for d in days}):  # type: ignore[attr-defined]
        mine = [i for i, d in enumerate(days) if d.year == y]  # type: ignore[attr-defined]
        pairs = [(answers[i], 1 if rows[i]["xret_21"] > 0 else -1) for i in mine if answers[i]]  # type: ignore[operator]
        n = len(pairs)
        hits = sum(a == b for a, b in pairs)
        p = float(binomtest(hits, n, 0.5, alternative="greater").pvalue) if n else 1.0
        acc = hits / n if n else float("nan")
        res.append(
            {"year": y, "asked": len(mine), "answered": n, "accuracy": acc, "p_one_sided": p}
        )
    return res


def load_lm(path: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Positive and negative words of the Loughran-McDonald master dictionary CSV (a word is in
    a list when its column holds the year it was added, nonzero)."""
    lm = pl.read_csv(path, columns=["Word", "Positive", "Negative"], infer_schema_length=0)
    lm = lm.with_columns(pl.col("Word").str.to_lowercase())
    pos = lm.filter(pl.col("Positive") != "0")["Word"].to_list()
    neg = lm.filter(pl.col("Negative") != "0")["Word"].to_list()
    return frozenset(pos), frozenset(neg)


def in_window(df: pl.DataFrame, start: dt.date, end: dt.date) -> pl.DataFrame:
    return df.filter((pl.col("day") >= start) & (pl.col("day") <= end))
