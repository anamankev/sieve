"""Decisions 50 and 53: does an LLM beat random search across a century of market history?

    uv run python scripts/era_test.py build RAW_DIR     # RAW_DIR holds the two French CSV files
    uv run python scripts/era_test.py run llm --workers 4
    uv run python scripts/era_test.py run uniform --workers 4
    uv run python scripts/era_test.py run own --workers 4      # after every LLM search
    uv run python scripts/era_test.py status
    uv run python scripts/era_test.py analyze

Eleven separate nine-year eras of French's 49 industry portfolios. The unit of inference is the
era, so the test speaks to market periods and not only to repeated searches of one period. Runs
resume as in decision 46: finished ones are skipped, interrupted ones are set aside and restarted.
`run` prints trial counts and never a result; `analyze` refuses to start until all are finished
(after the deadline, until at least 8 complete rounds of LLM searches are).
Create runs/eras/STOP to stop after the searches in progress.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from generator_confirm import TRIALS, dev_trials, finished, outcomes

from sieve import dsl, industry, panel, research
from sieve.agent.nim import BASE_URL, NimClient
from sieve.cli import load_env
from sieve.registry import INDUSTRY_ERAS, Period, Splits

ROOT = Path("runs/eras")
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"  # decision 53; decision 50's never ran
SERVED = "private/nvidia/nemotron-3.5-super-120b-a12b"  # the name the endpoint reports for it
DEADLINE, MIN_ROUNDS = dt.date(2027, 1, 31), 8
ERAS = tuple(f"industry{k:02d}" for k in range(1, INDUSTRY_ERAS + 1))
THEME = "any economically motivated effect that survives trading costs"
TAGS = {
    "llm": [f"e{i:02d}" for i in range(1, 17)],
    "uniform": [f"e{s}" for s in range(3001, 3101)],
    "own": [f"o{s}" for s in range(4001, 4101)],
}
GENERATOR = {"llm": "llm-rerun", "uniform": "random-uniform", "own": "random-matched"}
ALPHA = 0.05
# Written before any run. |rank correlation| of 0.7 or more with one of these counts as textbook.
TEXTBOOK = {
    "12-1 momentum": "Delay(TS_Return(close, 231), 21)",
    "one-month industry momentum": "TS_Return(close, 21)",
    "one-week return": "TS_Return(close, 5)",
    "low volatility": "TS_Std(returns, 60)",
    "maximum daily return": "TS_Max(returns, 21)",
    "size": "mktcap",
    "value": "book_to_market",
}
TEXTBOOK_CORR = 0.7


def base_dir(arm: str, era: str) -> Path:
    return ROOT / "own" / era if arm == "own" else ROOT / era


def run_path(arm: str, era: str, tag: str) -> Path:
    return base_dir(arm, era).with_name(f"{era}-{GENERATOR[arm]}-{tag}")


def jobs(arm: str) -> list[tuple[str, str, str]]:
    """Tags outermost, so a stopped batch leaves every era with about the same progress."""
    return [(arm, era, tag) for tag in TAGS[arm] for era in ERAS]


def build(raw: Path) -> None:
    for k, era in enumerate(ERAS, 1):
        s = Splits.industry(k)
        cache = industry.build(raw, ROOT / "panels" / era, s.dev[0], s.validation[1])
        (ROOT / era).mkdir(parents=True, exist_ok=True)
        config = json.dumps({"panel_cache": str(cache.resolve())})
        (ROOT / era / "config.json").write_text(config)
        p = panel.load(cache)
        dev = p.window(Period.DEV, s)
        have = {f: float(np.isfinite(dev.field(f)[dev.scored_mask()]).mean()) for f in p.fields}
        names = np.asarray(p.universe[panel.WARMUP_DAYS :]).sum(axis=1)
        print(era, s.dev[0], s.validation[1], f"{p.dates.size} days, {names.min()} to", end=" ")
        print(f"{names.max()} industries; coverage", {f: round(v, 3) for f, v in have.items()})


def rounds_to_use(today: dt.date) -> list[str]:
    """The LLM tags to analyze: all 16 rounds or, after the deadline, the complete ones if there
    are at least MIN_ROUNDS. A round is one search in every era."""
    done = [t for t in TAGS["llm"] if all(finished(run_path("llm", e, t)) for e in ERAS)]
    if len(done) == len(TAGS["llm"]) or (today > DEADLINE and len(done) >= MIN_ROUNDS):
        return done
    raise SystemExit(f"{len(done)} of {len(TAGS['llm'])} rounds are complete; not enough to go on")


def pool_llm_logs(era: str) -> None:
    """Give the `own` arm the field mix of all of this era's LLM searches (as in decision 47)."""
    runs = [run_path("llm", era, t) for t in TAGS["llm"]]
    base = base_dir("own", era)
    (base / "registry").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / era / "config.json", base / "config.json")
    logs = [(r / "registry" / "trials.jsonl").read_text().splitlines() for r in runs]
    dev = [x for x in itertools.chain(*logs) if json.loads(x)["period"] == "dev"]
    (base / "registry" / "trials.jsonl").write_text("\n".join(dev) + "\n")


def other_model_served() -> bool:
    """True if the endpoint answers with a different model. Outages are left to the search."""
    load_env()
    client = NimClient(MODEL)
    try:
        r = httpx.post(
            f"{BASE_URL}/chat/completions",
            json=client.body("Be brief.", "Say ok."),
            headers=client._headers,
            timeout=60.0,
        )
    except httpx.TransportError:
        return False
    return r.status_code == 200 and r.json().get("model") != SERVED


def search(job: tuple[str, str, str]) -> None:
    arm, era, tag = job
    run = run_path(*job)
    if finished(run) or (ROOT / "STOP").exists():
        return
    if arm == "llm" and other_model_served():
        (ROOT / "STOP").touch()
        print("the endpoint serves a different model: stopped before the next search")
        return
    if run.exists():
        dest = ROOT / "failed" / f"{run.name}-{int(time.time())}"
        dest.parent.mkdir(exist_ok=True)
        run.rename(dest)
    cmd = [sys.executable, "-m", "sieve.cli", "--dataset", era, "--runs", str(base_dir(arm, era))]
    cmd += ["discover", "--generator", GENERATOR[arm], "--trials", str(TRIALS)]
    cmd += ["--per-iteration", "5", "--tag", tag]
    if arm == "llm":
        cmd += ["--iterations", "400", "--model", MODEL, "--theme", THEME]
    else:
        cmd += ["--seed", tag[1:]]
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / f"{run.name}.log").open("a") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
    if arm == "llm" or code or not finished(run):
        state = "ok" if code == 0 and finished(run) else f"FAILED ({code})"
        print(f"{time.strftime('%H:%M:%S')} {run.name}: {dev_trials(run)} trials, {state}")


def validate(job: tuple[str, str, str]) -> None:
    run = run_path(*job)
    if (run / "validation.json").exists():
        return
    shutil.copy(ROOT / job[1] / "config.json", run / "config.json")
    cmd = [sys.executable, "-m", "sieve.cli", "--dataset", job[1], "--runs", str(run), "validate"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def portfolio_and_textbook(
    era: str, all_tags: dict[str, list[str]]
) -> dict[str, dict[str, tuple[float, int]]]:
    """Per run: annualized net Sharpe of the equal-weight average of its candidates' daily net
    returns (zero without candidates), and how many candidates are textbook signals."""
    config = json.loads((ROOT / era / "config.json").read_text())
    val = panel.load(Path(config["panel_cache"])).window(
        Period.VALIDATION, Splits.industry(int(era.removeprefix("industry")))
    )
    mask = val.scored_mask()

    def ranks(f: str) -> np.ndarray:
        return research.daily_ranks(research.compute_signal(dsl.parse(f), val), mask)

    books = [ranks(f) for f in TEXTBOOK.values()]
    memo: dict[str, tuple[np.ndarray, bool]] = {}

    def one(f: str) -> tuple[np.ndarray, bool]:
        if f not in memo:
            s, sig = research.score(dsl.parse(f), val, Period.VALIDATION)
            r = research.daily_ranks(sig, mask)
            near = any(abs(research.rank_correlation(r, b)) >= TEXTBOOK_CORR for b in books)
            memo[f] = (s.net_returns, near)
        return memo[f]

    out: dict[str, dict[str, tuple[float, int]]] = {}
    for arm, tags in all_tags.items():  # an argument: a new process has the full default TAGS
        for tag in tags:
            rows = json.loads((run_path(arm, era, tag) / "validation.json").read_text())
            got = [one(r["formula"]) for r in rows]
            sharpe = 0.0
            if got:
                net = np.mean([g[0] for g in got], axis=0)
                sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(val.periods_per_year))
            out.setdefault(arm, {})[tag] = (sharpe, sum(g[1] for g in got))
    return out


def ic_yield(run: Path) -> float:
    """Sum over the search's candidates of mean daily 5-day rank IC, x100 (decision 49)."""
    rows = json.loads((run / "validation.json").read_text())
    return float(np.nansum([100 * r["ic"]["5"]["mean_ic"] for r in rows]))


def _signs(n: int) -> np.ndarray:
    return np.array(list(itertools.product((1.0, -1.0), repeat=n)))


def sign_flip_p(d: np.ndarray, signs: np.ndarray | None = None) -> float:
    """Exact two-sided sign-flip test that the era differences are centred on zero."""
    s = _signs(d.size) if signs is None else signs
    return float(np.mean(np.abs(s @ d) >= abs(d.sum()) - 1e-9))


def sign_flip_interval(d: np.ndarray) -> tuple[float, float]:
    """Every centre the test does not reject at ALPHA: the 95% interval matching the p-value."""
    s = _signs(d.size)
    span = float(np.ptp(d)) + 1.0

    def edge(sign: float) -> float:
        inside, outside = float(d.mean()), float(d.mean()) + sign * span
        for _ in range(60):
            mid = (inside + outside) / 2
            if sign_flip_p(d - mid, s) > ALPHA:
                inside = mid
            else:
                outside = mid
        return inside

    return edge(-1.0), edge(1.0)


def across_eras(a: np.ndarray, b: np.ndarray) -> dict[str, object]:
    """a, b: (eras, searches) for the LLM and a random arm."""
    d = a.mean(axis=1) - b.mean(axis=1)
    lo, hi = sign_flip_interval(d)
    return {
        "mean_llm": float(a.mean()),
        "mean_random": float(b.mean()),
        "difference": float(d.mean()),
        "ci95": [lo, hi],
        "p_sign_flip": sign_flip_p(d),
        "eras_positive": int((d > 0).sum()),
        "by_era": [round(float(x), 4) for x in d],
        "first_six_eras": float(d[:6].mean()),
        "last_five_eras": float(d[6:].mean()),
    }


def analyze(workers: int) -> None:
    TAGS["llm"] = rounds_to_use(dt.date.today())
    every = [j for arm in TAGS for j in jobs(arm)]
    missing = sum(not finished(run_path(*j)) for j in every)
    if missing:
        raise SystemExit(f"{missing} searches are not finished; no result is computed early")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(validate, every))
    with ProcessPoolExecutor(workers) as px:
        found = px.map(portfolio_and_textbook, ERAS, [TAGS] * len(ERAS))
        extra = dict(zip(ERAS, found, strict=True))
    measures: dict[str, Callable[[str, str, str], float]] = {
        k: (lambda a, e, t, k=k: outcomes(run_path(a, e, t))[k])
        for k in ("validated", "candidates", "duplicates")
    }
    measures["portfolio_net_sharpe"] = lambda a, e, t: extra[e][a][t][0]
    measures["ic_yield"] = lambda a, e, t: ic_yield(run_path(a, e, t))
    out: dict[str, object] = {"model": MODEL, "llm_rounds": len(TAGS["llm"])}
    for name, f in measures.items():
        v = {arm: np.array([[f(arm, e, t) for t in TAGS[arm]] for e in ERAS]) for arm in TAGS}
        out[name] = {arm: across_eras(v["llm"], v[arm]) for arm in ("uniform", "own")}
        out[f"{name}/by_run"] = {arm: x.tolist() for arm, x in v.items()}
    out["textbook_share"] = {
        arm: sum(x[1] for e in ERAS for x in extra[e][arm].values())
        / max(
            1,
            sum(len(json.loads((run_path(*j) / "validation.json").read_text())) for j in jobs(arm)),
        )
        for arm in TAGS
    }
    (ROOT / "eras.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if "by_run" not in k}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "run", "status", "analyze"))
    p.add_argument("what", nargs="?", default="", help="RAW_DIR for build, the arm for run")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.action == "build":
        build(Path(a.what))
    elif a.action == "run":
        if a.what not in TAGS:
            p.error(f"run needs an arm: {', '.join(TAGS)}")
        if a.what == "own":
            TAGS["llm"] = rounds_to_use(dt.date.today())
            for era in ERAS:
                pool_llm_logs(era)
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(search, jobs(a.what)))
    elif a.action == "analyze":
        analyze(a.workers)
    for arm in TAGS:
        print(f"{arm}: {sum(finished(run_path(*j)) for j in jobs(arm))} of {len(jobs(arm))}")


if __name__ == "__main__":
    main()
