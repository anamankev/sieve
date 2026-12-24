"""Decision 49: score the frozen candidates on market data that no model can have seen.

    uv run python scripts/forward_test.py plan                       # validation, precision only
    uv run python scripts/forward_test.py stability                  # validation, by quarter
    uv run python scripts/forward_test.py score PANEL_CACHE preliminary|confirmatory

A search's yield is the sum over its frozen candidates of the mean daily 5-day rank IC (x100), so
a search without candidates yields zero and candidates without predictive power add zero on
average. The interval resamples searches within each arm and, independently, blocks of calendar
days shared by both arms. PANEL_CACHE is a crypto-only perpetual panel (decision 41's rule).
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from generator_confirm import compare

from sieve import dsl, metrics, panel, research, stats
from sieve.registry import Period, Splits

FROZEN = Path("docs/forward/candidates.json")
VALIDATION = (dt.date(2023, 8, 1), dt.date(2024, 12, 31))
WINDOWS = {
    "preliminary": (dt.date(2026, 12, 25), dt.date(2027, 3, 31)),
    "confirmatory": (dt.date(2026, 12, 25), dt.date(2027, 12, 24)),
}
READ_FROM = {"preliminary": dt.date(2027, 4, 1), "confirmatory": dt.date(2027, 12, 27)}
BLOCK = 20
DRAWS = 10_000
SEED = 49
H = research.PRIMARY_HORIZON
_panel: panel.Panel | None = None


def _load(cache: str, window: tuple[dt.date, dt.date]) -> None:
    global _panel  # noqa: PLW0603 (one panel per worker process)
    later = window[1] + dt.timedelta(days=60)  # Splits wants a period after; it is never read
    s = Splits(dev=Splits.perp().dev, validation=window, holdout=(later, later))
    _panel = panel.load(Path(cache)).window(Period.VALIDATION, s)


def _score(formula: str) -> tuple[np.ndarray, np.ndarray]:
    assert _panel is not None
    s, sig = research.score(dsl.parse(formula), _panel, Period.VALIDATION)
    fwd = metrics.forward_returns(_panel.field("returns"), H)
    ic = metrics.rank_ic(sig, fwd, _panel.scored_mask())[_panel.first_scored :]
    return ic, s.net_returns


def series(
    cache: str, window: tuple[dt.date, dt.date]
) -> tuple[dict[str, dict[str, list[str]]], dict[str, int], np.ndarray, np.ndarray]:
    runs = json.loads(FROZEN.read_text())["perp"]
    formulas = sorted({f for arm in runs.values() for r in arm.values() for f in r})
    with Pool(4, _load, (cache, window)) as pool:
        out = pool.map(_score, formulas, chunksize=20)
    index = {f: i for i, f in enumerate(formulas)}
    return runs, index, np.array([o[0] for o in out]), np.array([o[1] for o in out])


def yields(arm: dict[str, list[str]], index: dict[str, int], ic: np.ndarray) -> np.ndarray:
    """Searches by days: the summed IC (x100) of a search's candidates; undefined ICs add zero."""
    x = np.where(np.isfinite(ic), ic, 0.0) * 100
    return np.array([x[[index[f] for f in r]].sum(axis=0) for r in arm.values()])


def crossed_bootstrap(
    a: np.ndarray, b: np.ndarray, days: int | None = None, draws: int = DRAWS, seed: int = SEED
) -> float:
    """SE of mean(a) - mean(b) over resampled searches and circular blocks of shared days.
    `days` sets the length of the resampled history, to project the SE to another window."""
    rng = np.random.default_rng(seed)
    t = a.shape[1]
    n = days or t
    blocks = -(-n // BLOCK)
    out = np.empty(draws)
    for k in range(draws):
        starts = rng.integers(0, t, blocks)
        w = np.bincount(((starts[:, None] + np.arange(BLOCK)) % t).ravel()[:n], minlength=t) / n
        ya, yb = a @ w, b @ w
        out[k] = (
            ya[rng.integers(0, len(a), len(a))].mean() - yb[rng.integers(0, len(b), len(b))].mean()
        )
    return float(out.std(ddof=1))


def result(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    d, se = float(a.mean() - b.mean()), crossed_bootstrap(a, b)
    return {
        "llm": float(a.mean()),
        "random": float(b.mean()),
        "difference": d,
        "se": se,
        "low": d - 1.96 * se,
        "high": d + 1.96 * se,
    }


def plan() -> None:
    runs, index, ic, _ = series("cache/perp", VALIDATION)
    a = yields(runs["llm"], index, ic)
    for arm in ("uniform", "own"):
        b = yields(runs[arm], index, ic)
        print("validation, for planning:", arm, {k: round(v, 2) for k, v in result(a, b).items()})
        for n in (97, 365):
            se = crossed_bootstrap(a, b, days=n, draws=2000)
            print(f"  {n} days: SE {se:.2f}, detectable with 80% power {2.8 * se:.2f}")


def stability() -> None:
    """Post hoc: decision 46's outcome recomputed inside each quarter of the validation period."""
    runs, index, ic, net = series("cache/perp", VALIDATION)
    n = net.shape[1]
    out = {}
    for q, part in enumerate(
        [slice(0, n), *(slice(i * n // 4, (i + 1) * n // 4) for i in range(4))]
    ):
        good = np.zeros(len(ic), dtype=bool)
        for i in range(len(ic)):
            x = ic[i][part]
            m = int(np.isfinite(x).sum())
            t = metrics.newey_west_t(x, metrics.hac_lags(H, m))[1]
            good[i] = stats.one_sided_p(t) <= 0.05 and net[i][part].mean() > 0
        count = {
            arm: np.array([sum(good[index[f]] for f in r) for r in v.values()], float)
            for arm, v in runs.items()
        }
        for arm in ("uniform", "own"):
            out[f"{'all' if q == 0 else f'quarter {q}'}/{arm}"] = compare(count["llm"], count[arm])
    for k, v in out.items():
        print(k, {x: np.round(v[x], 3).tolist() for x in ("mean_llm", "mean_random", "ci95")})
    Path("runs/confirm/stability.json").write_text(json.dumps(out, indent=1))


def score(cache: str, reading: str) -> None:
    if dt.datetime.now(dt.UTC).date() < READ_FROM[reading]:
        raise SystemExit(f"the {reading} reading opens on {READ_FROM[reading]}")
    seal = Path(f"docs/forward/{reading}.json")
    if seal.exists():
        raise SystemExit(f"the {reading} reading was already taken")
    start, end = WINDOWS[reading]
    dates = panel.load(Path(cache)).dates
    if dates[-1] < np.datetime64(end, "D"):
        raise SystemExit(f"the panel ends {dates[-1]}, before {end}")
    runs, index, ic, _ = series(cache, (start, end))
    a = yields(runs["llm"], index, ic)
    out: dict[str, object] = {}
    for arm in ("uniform", "own", "pilot"):
        out[arm] = result(a, yields(runs[arm], index, ic))
    means = np.nanmean(np.where(np.isfinite(ic), ic, np.nan), axis=1) * 100
    out["candidate_mean_ic"] = {
        arm: float(np.nanmean([means[index[f]] for r in v.values() for f in r]))
        for arm, v in runs.items()
    }
    seal.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["plan"]:
            plan()
        case ["stability"]:
            stability()
        case ["score", cache, reading] if reading in WINDOWS:
            score(cache, reading)
        case _:
            raise SystemExit(__doc__)
