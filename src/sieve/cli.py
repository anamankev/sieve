"""Command line: build-panel -> discover -> validate -> holdout -> report.

State lives under --runs (default ./runs, gitignored): the trial registry, candidates, the
validation result, the frozen combination and the holdout report. All of it is aggregate
statistics; no data rows are written there.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import polars as pl

from sieve import (
    baseline,
    crypto,
    cutoff,
    dsl,
    etfgap,
    filings,
    finra,
    gaps,
    novelty,
    panel,
    pipeline,
    report,
    sec,
    stocks,
    textread,
    textstudy,
    yahoo,
)
from sieve.agent import loop
from sieve.agent.nim import DEFAULT_MODEL, NimClient
from sieve.registry import INDUSTRY_ERAS, Period, Registry, Splits, refuse_if_opened

HOLDOUT_CONFIRMATION = "the combination is frozen"


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def _read(path: Path) -> Any:
    if not path.exists():
        raise SystemExit(f"{path} not found; run the previous step first")
    return json.loads(path.read_text())


INDUSTRY = tuple(f"industry{k:02d}" for k in range(1, INDUSTRY_ERAS + 1))


def _panel(runs: Path) -> panel.Panel:
    return panel.load(Path(_read(runs / "config.json")["panel_cache"]))


def _runs(a: argparse.Namespace) -> Path:
    return Path(a.runs) if a.runs else Path("runs") / a.dataset


def _splits(a: argparse.Namespace) -> Splits:
    if a.dataset in INDUSTRY:
        return Splits.industry(INDUSTRY.index(a.dataset) + 1)
    named = {
        "crypto": Splits.crypto,
        "perp": Splits.perp,
        "stocks": Splits.stocks,
        "sp500yf": Splits.sp500yf,
    }
    return named.get(a.dataset, Splits)()


def _market(a: argparse.Namespace) -> crypto.Market:
    if a.dataset not in crypto.MARKETS:
        raise SystemExit("crypto commands need --dataset crypto or --dataset perp")
    return crypto.MARKETS[a.dataset]


def cmd_stocks_download(a: argparse.Namespace) -> None:
    end = dt.date.fromisoformat(a.end)
    rows = asyncio.run(stocks.download(Path(a.raw), end, a.feed))
    print(f"downloaded {rows:,} new daily bars into {a.raw}")


def cmd_sec_download(a: argparse.Namespace) -> None:
    year, q = (int(x) for x in a.last.split("q"))
    n = sec.download(Path(a.out), (year, q))
    print(f"compacted {n:,} new SEC filings into {a.out}")


def cmd_finra_download(a: argparse.Namespace) -> None:
    start = dt.date.fromisoformat(a.start)
    n = finra.download(Path(a.out), dt.date.fromisoformat(a.end), start)
    print(f"downloaded {n:,} new FINRA short-volume days into {a.out}")


def cmd_filings_download(a: argparse.Namespace) -> None:
    """Item 2.02 releases of every company that filed under a ticker in the stock bars."""
    symbols = {
        s.split("#")[0]
        for f in Path(a.raw, "all").glob("*.parquet")
        for s in pl.read_parquet(f, columns=["symbol"])["symbol"].unique().to_list()
    }
    links = sec.filings(Path(a.sec)).select("cik", "ticker").unique()
    links = links.filter(pl.col("ticker").is_in(list(symbols)))
    ciks: dict[int, list[str]] = {}
    for cik, ticker in links.iter_rows():
        ciks.setdefault(int(cik), []).append(str(ticker))
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    n = filings.download(ciks, Path(a.out), start, end, a.budget_minutes * 60)
    done = len(list(Path(a.out).glob("*.parquet")))
    print(f"fetched {n:,} new earnings releases; {done:,} of {len(ciks):,} companies complete")


def cmd_filings_read(a: argparse.Namespace) -> None:
    texts = filings.read(Path(a.texts))
    n = textread.read(texts, Path(a.out), model=a.model, rpm=a.rpm, budget_s=a.budget_minutes * 60)
    s = textread.scores(Path(a.out))
    ok = int(s["ok"].sum()) if s.height else 0
    print(f"read {n:,} releases; {ok:,} of {texts.height:,} scored, prompt {textread.PROMPT_SHA}")


TEXT_RUNS = Path("runs/stocks-text")
TEXT_CONFIRM = "the reader and the test are frozen"
DECISIVE = (dt.date(2026, 6, 1), dt.date(2026, 11, 30))  # after both model cutoffs (decision 27)


def cmd_text_eval(a: argparse.Namespace) -> None:
    """Decision 27's tests on one period; the holdout opens once, on a frozen reader and test."""
    period = Period(a.period)
    token = None
    if period is Period.HOLDOUT:
        if a.confirm != TEXT_CONFIRM:
            raise SystemExit(f'opening the text holdout needs --confirm "{TEXT_CONFIRM}"')
        refuse_if_opened("stocks")
        token = Registry(TEXT_RUNS / "registry").open_holdout("text-primary", a.note)
    cache = Path(_read(Path("runs/stocks/config.json"))["panel_cache"])
    symbols = _read(cache / "meta.json")["symbols"]
    win = panel.load(cache).window(period, Splits.stocks(), token)
    texts = filings.read(Path(a.texts))
    sc = textread.scores(TEXT_RUNS / "scores").filter(pl.col("ok"))
    pos, neg = textstudy.load_lm(Path(a.lm))
    ev = (
        texts.join(sc, on="accession")
        .with_columns(
            (pl.col("surprise") + pl.col("guidance") + pl.col("tone")).alias("primary"),
            pl.struct("text", "ids")
            .map_elements(
                lambda r: textstudy.lm_tone(
                    textread.user_message({"accession": "", **r}), pos, neg
                ),
                return_dtype=pl.Float64,
            )
            .alias("lm_tone"),
        )
        .drop("text")
    )
    links = sec.filings(Path(a.sec)).select("cik", "ticker", "filed")
    linked = textstudy.link(ev, links, [symbols[i] for i in win.permnos], win)
    linked = linked.filter(pl.col("row") >= win.first_scored)
    df = textstudy.event_frame(linked, win)
    out: dict[str, Any] = {
        "period": period.value,
        "releases_read": ev.height,
        "prompt_sha": textread.PROMPT_SHA,
        "all": textstudy.evaluate(df, win),
    }
    if period is Period.HOLDOUT:
        out["decisive"] = textstudy.evaluate(textstudy.in_window(df, *DECISIVE), win)
    out["recall_probe"] = textstudy.recall_probe(df, a.model)
    _write(TEXT_RUNS / f"eval_{period.value}.json", out)
    print(json.dumps(out, indent=1, default=str))


CUTOFF_RUNS = Path("runs/stocks-cutoff")
CUTOFF_CONFIRM = "the arms are complete and the test is frozen"


def cmd_cutoff_eval(a: argparse.Namespace) -> None:
    """Decision 28: validation dry run, or the one-shot holdout read across all arms."""
    forms = {arm: cutoff.formulas(Path(d) / "registry") for arm, d in cutoff.ARM_DIRS.items()}
    missing = [arm for arm, f in forms.items() if not f]
    cache = Path(_read(Path("runs/stocks/config.json"))["panel_cache"])
    full = panel.load(cache)
    if a.period == "validation":
        out = cutoff.dry_run(full.window(Period.VALIDATION, Splits.stocks()), forms)
        out["missing_arms"] = missing
    else:
        if missing:
            raise SystemExit(f"arms without formulas: {missing}; the holdout stays sealed")
        if a.confirm != CUTOFF_CONFIRM:
            raise SystemExit(f'opening the stock holdout needs --confirm "{CUTOFF_CONFIRM}"')
        refuse_if_opened("stocks")
        token = Registry(CUTOFF_RUNS / "registry").open_holdout("cutoff-did", a.note)
        out = cutoff.evaluate(full.window(Period.HOLDOUT, Splits.stocks(), token), forms)
    _write(CUTOFF_RUNS / f"cutoff_{a.period}.json", out)
    print(json.dumps(out, indent=1, default=str))


GAPS_DATA = Path("data/gaps/raw")
GAPS_RUNS = Path("runs/gaps")
GAPS_CONFIRM = "the gap test is frozen"
ETF_DATA = Path("data/etfgap/raw")
ETF_RUNS = Path("runs/etfgap")
ETF_CONFIRM = "the EWJ test is frozen"


def _gap_frames(which: tuple[str, ...] = gaps.COMMODITIES) -> dict[str, pl.DataFrame]:
    files = [GAPS_DATA / f for f in ("shfe.parquet", "ine.parquet")]
    parts = [pl.read_parquet(f) for f in files if f.exists()]
    cols = ["symbol", "date", "variety", "settle", "open_interest"]
    shfe = pl.concat(
        [x.select(cols).with_columns(pl.col("symbol").cast(pl.Utf8)) for x in parts if x.height]
    ).with_columns(
        pl.col("variety").cast(pl.Utf8).str.to_uppercase(),
        pl.col("settle").cast(pl.Float64),
        pl.col("open_interest").cast(pl.Float64),
    )
    yahoo = pl.read_parquet(GAPS_DATA / "yahoo.parquet")
    fx = yahoo.filter(pl.col("ticker") == "CNY=X").select("date", pl.col("close").alias("usdcny"))
    return {
        m: gaps.gap_frame(
            m,
            shfe,
            yahoo.filter(pl.col("ticker") == gaps.COMEX_TICKER[m]).select("date", "close"),
            fx,
        )
        for m in which
    }


def cmd_gaps_forward(a: argparse.Namespace) -> None:
    """Decision 37: log new crude signals (append-only) and score the ones whose outcome is in."""
    crude = _gap_frames(("crude",))["crude"]
    log = Registry(GAPS_RUNS / "forward")
    for row in gaps.forward_signals(crude, {t["date"] for t in log.trials()}):
        log.log_trial(row)
    wti = pl.read_parquet(GAPS_DATA / "yahoo.parquet").filter(
        pl.col("ticker") == gaps.COMEX_TICKER["crude"]
    )
    out = gaps.forward_status(wti.select("date", "close"), crude, list(log.trials()))
    _write(GAPS_RUNS / "forward" / "status.json", out)
    print(json.dumps(out, indent=1, default=str))


def cmd_gaps_eval(a: argparse.Namespace) -> None:
    """Decision 32: Shanghai-COMEX gap tests for one period; the holdout opens once."""
    frames, token = _gap_frames(), None
    if a.period == "holdout":
        if a.confirm != GAPS_CONFIRM:
            raise SystemExit(f'opening the gap holdout needs --confirm "{GAPS_CONFIRM}"')
        refuse_if_opened("gaps")
        token = Registry(GAPS_RUNS / "registry").open_holdout("gaps-shanghai-comex", a.note)
    out = gaps.evaluate(frames, a.period, token)
    _write(GAPS_RUNS / f"gaps_{a.period}.json", out)
    print(json.dumps(out, indent=1, default=str))


def cmd_etf_eval(a: argparse.Namespace) -> None:
    """Decision 38: EWJ against Nikkei futures for one period; the holdout opens once."""
    bars, token = pl.read_parquet(ETF_DATA / "yahoo.parquet"), None
    if a.period == "holdout":
        if a.confirm != ETF_CONFIRM:
            raise SystemExit(f'opening the EWJ holdout needs --confirm "{ETF_CONFIRM}"')
        refuse_if_opened("etfgap")
        token = Registry(ETF_RUNS / "registry").open_holdout("etfgap-ewj", a.note)
    out = etfgap.evaluate(bars, a.period, token)
    _write(ETF_RUNS / f"etfgap_{a.period}.json", out)
    print(json.dumps(out, indent=1, default=str))


def cmd_stocks_build(a: argparse.Namespace) -> None:
    cache = stocks.build_panel(Path(a.raw), Path(a.cache), Path(a.sec), Path(a.finra))
    _write(_runs(a) / "config.json", {"panel_cache": str(cache.resolve())})
    print(f"stocks panel cached at {cache}")


def cmd_yahoo_download(a: argparse.Namespace) -> None:
    n = yahoo.download(
        Path(a.raw), start=dt.date.fromisoformat(a.start), end=dt.date.fromisoformat(a.end)
    )
    print(f"cached {n} new tickers in {a.raw}")


def cmd_yahoo_build(a: argparse.Namespace) -> None:
    cache = yahoo.build_panel(Path(a.raw), Path(a.cache))
    _write(_runs(a) / "config.json", {"panel_cache": str(cache.resolve())})
    print(f"sp500yf panel cached at {cache}")


def cmd_crypto_download(a: argparse.Namespace) -> None:
    market = _market(a)
    raw = Path(a.raw or f"data/{market.name}/raw")
    rows = asyncio.run(crypto.download(raw, market, Path(a.funding)))
    print(f"downloaded {rows:,} new daily rows into {raw}")


def cmd_crypto_build(a: argparse.Namespace) -> None:
    market = _market(a)
    raw = Path(a.raw or f"data/{market.name}/raw")
    cache = crypto.build_panel(raw, Path(a.cache), market, Path(a.funding), Path(a.spot))
    _write(_runs(a) / "config.json", {"panel_cache": str(cache.resolve())})
    print(f"crypto panel cached at {cache}")


def cmd_build_panel(a: argparse.Namespace) -> None:
    cache = panel.build_from_drift(
        Path(a.drift), a.first_year, a.last_year, Path(a.cache), a.universe
    )
    _write(_runs(a) / "config.json", {"panel_cache": str(cache.resolve())})
    print(f"panel cached at {cache}")


def cmd_discover(a: argparse.Namespace) -> None:
    base = _runs(a)
    dev = _panel(base).window(Period.DEV, _splits(a))
    runs = baseline.run_dir(base, a.generator, a.tag)  # random trials never join the LLM's family
    reg = Registry(runs / "registry")
    if a.generator in {"llm", "llm-rerun"}:
        st = asyncio.run(
            loop.discover(
                NimClient(a.model),
                dev,
                reg,
                iterations=a.iterations,
                per_iteration=a.per_iteration,
                theme=a.theme,
                max_trials=a.trials if a.generator == "llm-rerun" else None,
                deadline=time.monotonic() + 60 * a.budget_minutes if a.budget_minutes else None,
            )
        )
    else:
        mode = a.generator.removeprefix("random-")
        weights = None
        if mode == "matched":
            weights = baseline.registry_field_weights(
                Registry(base / "registry"), dev.available_fields
            )
            if not weights:
                raise SystemExit(f"matched mode needs LLM dev trials in {base / 'registry'}")
        gen = baseline.RandomGenerator(
            dev.available_fields, mode=mode, seed=a.seed, weights=weights
        )
        prior = {  # a rerun of the same seed must not re-log the same formulas
            dsl.formula_id(dsl.parse(f, dev.available_fields))
            for f in novelty.registry_formulas(reg, Period.DEV)
            if _parses(f, dev)
        }
        proposer = baseline.random_proposer(gen, a.trials, a.per_iteration)
        st = asyncio.run(
            loop.discover_with(
                proposer,
                dev,
                reg,
                iterations=baseline.iterations_for(a.trials, a.per_iteration),
                state=loop.DiscoveryState(seen=prior),
            )
        )
    path = runs / "candidates.json"
    prior = _read(path) if path.exists() else []
    known = {c["formula"] for c in prior}
    new = [
        {"formula": x.score.formula, "hypothesis": x.hypothesis}
        for x in st.accepted
        if x.score.formula not in known
    ]
    _write(path, prior + new)
    print(
        f"{len(st.scored)} formulas scored, {len(new)} new candidates, {reg.n_trials()} dev trials"
    )


def _parses(formula: str, dev: panel.Panel) -> bool:
    try:
        dsl.parse(formula, dev.available_fields)
    except dsl.FormulaError:
        return False
    return True


def cmd_validate(a: argparse.Namespace) -> None:
    runs = _runs(a)
    # --corrected re-scores after a code fix (decision 26): the same candidates and FDR family,
    # written beside the originals; it never freezes a new combination or touches the holdout.
    sfx = "_corrected" if a.corrected else ""
    if not a.corrected and (runs / "registry" / "holdout_seal.json").exists():
        raise SystemExit("holdout already opened; validation is closed")
    cands = [pipeline.Candidate(**c) for c in _read(runs / "candidates.json")]
    full = _panel(runs)
    reg = Registry(runs / "registry")
    cands, dropped = novelty.prune_candidates(cands, full.window(Period.DEV, _splits(a)), reg)
    for formula, why in dropped:
        print(f"pruned {formula}: {why}")
    results = pipeline.validate(cands, full.window(Period.VALIDATION, _splits(a)), reg)
    combo = pipeline.combine(results)
    _write(
        runs / f"validation{sfx}.json",
        [
            {**r.score.record(), "bh_discovery": r.bh_discovery, "survives": r.survives}
            for r in results
        ],
    )
    if combo is None:
        print(f"0 of {len(results)} candidates survived validation")
        return
    val_report = pipeline.evaluate_combination(
        combo, full.window(Period.VALIDATION, _splits(a)), Period.VALIDATION, reg
    )
    _write(
        runs / f"combination{sfx}.json",
        {
            "id": combo.id,
            "formulas": combo.formulas,
            "weights": combo.weights,
            "validation_in_sample": val_report.as_dict(),
        },
    )
    print(f"{len(combo.formulas)} of {len(results)} survived; combination {combo.id} frozen")


def cmd_holdout(a: argparse.Namespace) -> None:
    if a.confirm != HOLDOUT_CONFIRMATION:
        raise SystemExit(f'the holdout opens once; pass --confirm "{HOLDOUT_CONFIRMATION}"')
    refuse_if_opened(a.dataset)
    runs = _runs(a)
    c = _read(runs / "combination.json")
    combo = pipeline.Combination(tuple(c["formulas"]), tuple(c["weights"]))
    if combo.id != c["id"]:
        raise SystemExit("combination.json was edited after validation")
    report = pipeline.run_holdout(
        combo, _panel(runs), _splits(a), Registry(runs / "registry"), a.note
    )
    _write(runs / "holdout.json", report.as_dict())
    b = report.backtest
    print(f"holdout net Sharpe {b.sharpe_net:.2f}, deflated Sharpe {report.deflated_sharpe:.3f}")


def load_env(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from a local, gitignored .env without overriding the environment.

    Values are never printed or logged.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def cmd_report(a: argparse.Namespace) -> None:
    runs = _runs(a)
    (runs / "report.md").write_text(report.render(runs))
    print(f"wrote {runs / 'report.md'}")


def main(argv: list[str] | None = None) -> None:
    load_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(prog="sieve")
    datasets = ("equity", "crypto", "perp", "stocks", "sp500yf", *INDUSTRY)
    p.add_argument("--dataset", choices=datasets, default="equity")
    p.add_argument("--runs", default="", help="run directory (default runs/<dataset>)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sd = sub.add_parser("stocks-download", help="download US daily bars from Alpaca (free plan)")
    sd.add_argument("--raw", default="data/stocks/raw")
    sd.add_argument("--end", default="2026-11-30")
    sd.add_argument("--feed", default="sip", choices=("sip", "iex"))
    sd.set_defaults(fn=cmd_stocks_download)
    sb = sub.add_parser("stocks-build", help="build the US equity panel from Alpaca bars")
    sb.add_argument("--raw", default="data/stocks/raw")
    sb.add_argument("--cache", default="cache")
    sb.add_argument("--sec", default="data/stocks/sec", help="compacted SEC filings, if any")
    sb.add_argument("--finra", default="data/stocks/finra", help="FINRA short volume, if any")
    fd = sub.add_parser("finra-download", help="download FINRA Reg SHO daily short-sale volume")
    fd.add_argument("--out", default="data/stocks/finra")
    fd.add_argument("--start", default=finra.START.isoformat())
    fd.add_argument("--end", default="2026-11-30")
    fd.set_defaults(fn=cmd_finra_download)
    se = sub.add_parser("sec-download", help="download SEC financial statement data sets")
    se.add_argument("--out", default="data/stocks/sec")
    se.add_argument("--last", default="2026q3", help="last quarter to fetch, e.g. 2026q3")
    se.set_defaults(fn=cmd_sec_download)
    fl = sub.add_parser("filings-download", help="8-K Item 2.02 earnings releases from EDGAR")
    fl.add_argument("--raw", default="data/stocks/raw")
    fl.add_argument("--sec", default="data/stocks/sec")
    fl.add_argument("--out", default="data/stocks/filings")
    fl.add_argument("--start", default="2017-01-03")
    fl.add_argument("--end", default="2026-11-30")
    fl.add_argument("--budget-minutes", type=float, default=240)
    fl.set_defaults(fn=cmd_filings_download)
    fr = sub.add_parser("filings-read", help="score releases with the registered LLM reader")
    fr.add_argument("--texts", default="data/stocks/filings")
    fr.add_argument("--out", default="runs/stocks-text/scores")
    fr.add_argument("--model", default=DEFAULT_MODEL)
    fr.add_argument("--rpm", type=float, default=35.0)
    fr.add_argument("--budget-minutes", type=float, default=280)
    fr.set_defaults(fn=cmd_filings_read)
    te = sub.add_parser("text-eval", help="decision 27 tests of the LLM release scores")
    te.add_argument("--period", choices=("dev", "validation", "holdout"), required=True)
    te.add_argument("--texts", default="data/stocks/filings")
    te.add_argument("--sec", default="data/stocks/sec")
    te.add_argument("--lm", default="data/lm/lm.csv")
    te.add_argument("--confirm", default="")
    te.add_argument("--note", default="")
    te.add_argument("--model", default=DEFAULT_MODEL)
    te.set_defaults(fn=cmd_text_eval)
    ce = sub.add_parser("cutoff-eval", help="decision 28 training-cutoff tests")
    ce.add_argument("--period", choices=("validation", "holdout"), required=True)
    ce.add_argument("--confirm", default="")
    ce.add_argument("--note", default="")
    ce.set_defaults(fn=cmd_cutoff_eval)
    ge = sub.add_parser("gaps-eval", help="decision 32 Shanghai-COMEX gap tests")
    ge.add_argument("--period", choices=("dev", "validation", "holdout"), required=True)
    ge.add_argument("--confirm", default="")
    ge.add_argument("--note", default="")
    ge.set_defaults(fn=cmd_gaps_eval)
    ee = sub.add_parser("etf-eval", help="decision 38 EWJ against Nikkei futures")
    ee.add_argument("--period", choices=("dev", "validation", "holdout"), required=True)
    ee.add_argument("--confirm", default="")
    ee.add_argument("--note", default="")
    ee.set_defaults(fn=cmd_etf_eval)
    gf = sub.add_parser("gaps-forward", help="decision 37 crude forward tracking")
    gf.set_defaults(fn=cmd_gaps_forward)
    sb.set_defaults(fn=cmd_stocks_build)

    yd = sub.add_parser(
        "yahoo-download", help="download Yahoo bars for NVIDIA's S&P 500 ticker list (comparison)"
    )
    yd.add_argument("--raw", default="data/sp500yf/raw")
    yd.add_argument("--start", default=yahoo.START.isoformat())
    yd.add_argument("--end", default=yahoo.END.isoformat())
    yd.set_defaults(fn=cmd_yahoo_download)
    yb = sub.add_parser("yahoo-build", help="build the sp500yf panel (NVIDIA comparison arm)")
    yb.add_argument("--raw", default="data/sp500yf/raw")
    yb.add_argument("--cache", default="cache")
    yb.set_defaults(fn=cmd_yahoo_build)

    cd = sub.add_parser("crypto-download", help="download Binance daily klines (free, public)")
    cd.add_argument("--raw", default="", help="default data/<dataset>/raw")
    cd.add_argument("--funding", default="data/perp/funding")
    cd.set_defaults(fn=cmd_crypto_download)
    cb = sub.add_parser("crypto-build", help="build the crypto panel from downloaded klines")
    cb.add_argument("--raw", default="", help="default data/<dataset>/raw")
    cb.add_argument("--funding", default="data/perp/funding")
    cb.add_argument("--spot", default="data/crypto/raw", help="spot klines, for the perp basis")
    cb.add_argument("--cache", default="cache")
    cb.set_defaults(fn=cmd_crypto_build)

    b = sub.add_parser("build-panel", help="build the wide panel from drift's WRDS extracts")
    b.add_argument("--drift", required=True, help="path to the drift checkout")
    b.add_argument("--first-year", type=int, default=1986)
    b.add_argument("--last-year", type=int, default=2025)
    b.add_argument("--cache", default="cache")
    b.add_argument("--universe", type=int, default=panel.UNIVERSE_SIZE)
    b.set_defaults(fn=cmd_build_panel)

    d = sub.add_parser("discover", help="run the agent on the dev period")
    d.add_argument("--iterations", type=int, default=10)
    d.add_argument("--per-iteration", type=int, default=5)
    d.add_argument(
        "--theme", default="any economically motivated price, volume or liquidity effect"
    )
    d.add_argument("--model", default=DEFAULT_MODEL)
    d.add_argument(
        "--generator",
        choices=baseline.GENERATORS,
        default="llm",
        help="proposal source; random runs write to <runs>-random-<mode>",
    )
    d.add_argument("--seed", type=int, default=0, help="random generators only")
    d.add_argument("--tag", default="", help="replication tag: own run dir and FDR family")
    d.add_argument(
        "--budget-minutes", type=float, default=0.0, help="stop cleanly after this long (0: none)"
    )
    d.add_argument("--trials", type=int, default=100, help="random, llm-rerun: trials")
    d.set_defaults(fn=cmd_discover)

    v = sub.add_parser("validate", help="score candidates once on validation; freeze a combination")
    v.add_argument("--corrected", action="store_true", help="re-score after a fix (decision 26)")
    v.set_defaults(fn=cmd_validate)

    h = sub.add_parser("holdout", help="test the frozen combination on the holdout, once")
    h.add_argument("--confirm", default="")
    h.add_argument("--note", default="")
    h.set_defaults(fn=cmd_holdout)

    r = sub.add_parser("report", help="write runs/report.md from the run's aggregate results")
    r.set_defaults(fn=cmd_report)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
