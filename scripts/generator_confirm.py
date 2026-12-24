"""Decision 46: confirmatory comparison of the LLM and random formula search on crypto.

    uv run python scripts/generator_confirm.py run --source <research-runs checkout>/runs
    uv run python scripts/generator_confirm.py status
    uv run python scripts/generator_confirm.py analyze
    uv run python scripts/generator_confirm.py own        # decision 47, after `analyze`

`run` only searches the development period. It resumes: a finished run is skipped, and an
unfinished one is moved to `failed/` and started again from nothing, because the accepted
candidates of an interrupted search are not saved. It prints trial counts and never a result.
Create the file runs/confirm/STOP to stop after the searches in progress. `analyze` validates
every run once and refuses to start until all of them are finished; no holdout is ever read.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

ROOT = Path("runs/confirm")
DATASETS = ("perp", "crypto")
MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
THEME = (
    "any economically motivated price, volume, liquidity or risk effect that survives trading costs"
)
TRIALS = 200
LLM_RUNS = {"perp": 40, "crypto": 20}
SEEDS = range(1001, 1201)
OWN_SEEDS = range(2001, 2201)
MODES = ("random-uniform", "random-matched")
ALPHA = 0.05
MARGIN = 1.0  # validated candidates per run; "no meaningful difference" needs the 90% CI inside it
PERMUTATIONS = 20_000


def run_path(dataset: str, generator: str, tag: str) -> Path:
    return ROOT / f"{dataset}-{generator}-{tag}"


def dev_trials(run: Path) -> int:
    log = run / "registry" / "trials.jsonl"
    if not log.exists():
        return 0
    return sum(json.loads(x)["period"] == "dev" for x in log.read_text().splitlines() if x)


def finished(run: Path) -> bool:
    return (run / "candidates.json").exists() and dev_trials(run) == TRIALS


def prepare(source: Path) -> None:
    """Base dirs hold the panel path and the LLM log whose field frequencies `matched` copies."""
    for ds in DATASETS:
        base = ROOT / ds
        base.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path("runs") / ds / "config.json", base / "config.json")
        if not (base / "registry").exists():
            shutil.copytree(source / ds / "registry", base / "registry")


def pool_llm_logs(dataset: str) -> Path:
    """Decision 47: a base dir whose log is the pooled development trials of the new LLM runs,
    so `random-matched` started from it copies the field mix the model used in those runs."""
    base = ROOT / "own" / dataset
    (base / "registry").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / dataset / "config.json", base / "config.json")
    lines = []
    for d, g, tag, _ in jobs("llm"):
        if d == dataset:
            log = run_path(d, g, tag) / "registry" / "trials.jsonl"
            lines += [x for x in log.read_text().splitlines() if json.loads(x)["period"] == "dev"]
    (base / "registry" / "trials.jsonl").write_text("\n".join(lines) + "\n")
    return base


def own_run(job: tuple[str, int]) -> Path:
    dataset, seed = job
    base = ROOT / "own" / dataset
    run = base.with_name(f"{dataset}-random-matched-o{seed}")
    if not finished(run):
        if run.exists():
            shutil.rmtree(run)  # a half-finished random search, reproducible from its seed
        cmd = [sys.executable, "-m", "sieve.cli", "--dataset", dataset, "--runs", str(base)]
        cmd += ["discover", "--generator", "random-matched", "--trials", str(TRIALS)]
        cmd += ["--per-iteration", "5", "--tag", f"o{seed}", "--seed", str(seed)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return run


def own(workers: int) -> None:
    for d in DATASETS:
        pool_llm_logs(d)
    todo = [(d, s) for d in DATASETS for s in OWN_SEEDS]
    with ThreadPoolExecutor(workers) as ex:
        runs = list(ex.map(own_run, todo))
        list(ex.map(validate, runs))
    out: dict[str, object] = {}
    for d in DATASETS:
        llm = [outcomes(run_path(*j[:3])) for j in jobs("llm") if j[0] == d]
        rnd = [outcomes(r) for r, (dd, _) in zip(runs, todo, strict=True) if dd == d]
        for k in rnd[0]:
            a, b = np.array([x[k] for x in llm], float), np.array([x[k] for x in rnd], float)
            out[f"{d}/random-own/{k}"] = compare(a, b)
        out[f"{d}/runs"] = rnd
    (ROOT / "own.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.endswith("/validated")}, indent=1))


def search(job: tuple[str, str, str, int]) -> str:
    dataset, generator, tag, seed = job
    run = run_path(dataset, generator, tag)
    if finished(run):
        return "done"
    if (ROOT / "STOP").exists():
        return "stopped"
    if run.exists():
        dest = ROOT / "failed" / f"{run.name}-{int(time.time())}"
        dest.parent.mkdir(exist_ok=True)
        run.rename(dest)
    cmd = [sys.executable, "-m", "sieve.cli", "--dataset", dataset, "--runs", str(ROOT / dataset)]
    cmd += ["discover", "--generator", generator, "--trials", str(TRIALS)]
    cmd += ["--per-iteration", "5", "--tag", tag]
    if generator == "llm-rerun":
        cmd += ["--iterations", "400", "--model", MODEL, "--theme", THEME]
    else:
        cmd += ["--seed", str(seed)]
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / f"{run.name}.log").open("a") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
    state = "ok" if code == 0 and finished(run) else f"FAILED ({code})"
    print(f"{time.strftime('%H:%M:%S')} {run.name}: {dev_trials(run)} trials, {state}", flush=True)
    return state


def jobs(kind: str) -> list[tuple[str, str, str, int]]:
    if kind == "llm":
        return [
            (d, "llm-rerun", f"c{i:02d}", 0) for d in DATASETS for i in range(1, LLM_RUNS[d] + 1)
        ]
    return [(d, m, f"c{s}", s) for s in SEEDS for d in DATASETS for m in MODES]


def welch(a: np.ndarray, b: np.ndarray) -> float:
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float((a.mean() - b.mean()) / se) if se > 0 else 0.0


def permutation_p(a: np.ndarray, b: np.ndarray, n: int = PERMUTATIONS, seed: int = 46) -> float:
    """Two-sided studentized permutation test (Chung and Romano 2013): valid asymptotically for
    equal means even when the two arms differ in variance and size."""
    rng = np.random.default_rng(seed)
    pool = np.concatenate([a, b])
    obs = abs(welch(a, b))
    hits = 0
    for _ in range(n):
        x = rng.permutation(pool)
        hits += abs(welch(x[: len(a)], x[len(a) :])) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def validate(run: Path) -> None:
    if (run / "validation.json").exists():
        return
    dataset = run.name.split("-")[0]
    shutil.copy(ROOT / dataset / "config.json", run / "config.json")
    cmd = [sys.executable, "-m", "sieve.cli", "--dataset", dataset, "--runs", str(run), "validate"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def outcomes(run: Path) -> dict[str, float]:
    rows = json.loads((run / "validation.json").read_text())
    log = (run / "registry" / "trials.jsonl").read_text().splitlines()
    dev = [t for t in map(json.loads, log) if t["period"] == "dev"]
    good = [r for r in rows if r["p_value"] <= ALPHA and r["backtest"]["sharpe_net"] > 0]
    return {
        "validated": len(good),  # primary: does not depend on how many candidates the run had
        "bh_survivors": sum(bool(r["survives"]) for r in rows),
        "candidates": len(rows),
        "duplicates": sum("duplicate_of" in t for t in dev),
        "best_net_sharpe": max((r["backtest"]["sharpe_net"] for r in rows), default=float("nan")),
    }


def compare(a: np.ndarray, b: np.ndarray) -> dict[str, float | list[float]]:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    t = ttest_ind(a, b, equal_var=False)
    ci90, ci95 = t.confidence_interval(0.90), t.confidence_interval(0.95)
    return {
        "mean_llm": float(a.mean()),
        "mean_random": float(b.mean()),
        "difference": float(a.mean() - b.mean()),
        "ci90": [float(ci90.low), float(ci90.high)],
        "ci95": [float(ci95.low), float(ci95.high)],
        "p_permutation": permutation_p(a, b),
        "n_llm": len(a),
        "n_random": len(b),
    }


def analyze(workers: int) -> None:
    every = jobs("llm") + jobs("random")
    missing = [j for j in every if not finished(run_path(*j[:3]))]
    if missing:
        raise SystemExit(f"{len(missing)} runs are not finished; no result is computed early")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(validate, [run_path(*j[:3]) for j in every]))
    data = {
        (d, g): [outcomes(run_path(d, g, t)) for dd, g2, t, _ in every if (dd, g2) == (d, g)]
        for d in DATASETS
        for g in ("llm-rerun", *MODES)
    }
    out = {
        f"{d}/{m}/{k}": compare(
            np.array([x[k] for x in data[d, "llm-rerun"]], float),
            np.array([x[k] for x in data[d, m]], float),
        )
        for d in DATASETS
        for m in MODES
        for k in data[d, m][0]
    }
    runs = {f"{d}/{g}": v for (d, g), v in data.items()}
    (ROOT / "confirm.json").write_text(json.dumps({"tests": out, "runs": runs}, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.endswith("/validated")}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "status", "analyze", "own"))
    p.add_argument("--kind", choices=("llm", "random"), default="random")
    p.add_argument("--source", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.action == "run":
        if a.source is None:
            p.error("run needs --source")
        prepare(a.source)
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(search, jobs(a.kind)))
    if a.action == "analyze":
        analyze(a.workers)
    if a.action == "own":
        own(a.workers)
    for kind in ("llm", "random"):
        todo = jobs(kind)
        print(f"{kind}: {sum(finished(run_path(*j[:3])) for j in todo)} of {len(todo)} finished")


if __name__ == "__main__":
    main()
