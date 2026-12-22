"""Decision 41: re-score the four frozen crypto combinations on a crypto-only universe, once.

Usage: uv run python scripts/crypto_only.py RUNS CACHE reproduce|rescore
RUNS is a checkout of runs/ from the research-runs branch, CACHE a scratch directory for panels.
`reproduce` must match the published holdouts before `rescore`, which seals itself, is run.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from sieve import crypto, panel, pipeline, stats
from sieve.registry import HoldoutToken, Period, Registry, Splits

ARMS = {
    "crypto-random-matched": crypto.SPOT,
    "perp-llm-rerun": crypto.PERP,
    "perp-random-uniform": crypto.PERP,
    "perp-random-matched": crypto.PERP,
}
OUT = Path("runs/crypto-only")


def load(market: crypto.Market, cache: Path, only: bool) -> panel.Panel:
    root = cache / ("only" if only else "original")
    if not (root / market.name / "done.json").exists():
        raw = Path("data") / market.name / "raw"
        crypto.build_panel(
            raw, root, market, Path("data/perp/funding"), Path("data/crypto/raw"), crypto_only=only
        )
    return panel.load(root / market.name)


def score(arm: str, runs: Path, p: panel.Panel, log: Path, token: HoldoutToken) -> dict:
    """The holdout evaluation of pipeline.run_holdout, with the arm's own development trials."""
    log.mkdir(parents=True, exist_ok=True)
    shutil.copy(runs / arm / "registry" / "trials.jsonl", log / "trials.jsonl")
    c = json.loads((runs / arm / "combination.json").read_text())
    combo = pipeline.Combination(tuple(c["formulas"]), tuple(c["weights"]))
    assert combo.id == c["id"]
    splits = Splits.crypto() if arm.startswith("crypto") else Splits.perp()
    hold = p.window(Period.HOLDOUT, splits, token)
    return pipeline.evaluate_combination(combo, hold, Period.HOLDOUT, Registry(log)).as_dict()


def line(r: dict) -> dict[str, float]:
    return {
        "ic": r["ic"]["mean_ic"],
        "t": r["ic"]["nw_t"],
        "p": stats.one_sided_p(r["ic"]["nw_t"]),
        "net": r["backtest"]["sharpe_net"],
        "alpha": r["factor_alpha"]["annual_alpha"],
        "alpha_t": r["factor_alpha"]["alpha_t"],
        "net_20m": r["capacity_net_sharpe"]["2e+07"],
    }


def main() -> None:
    runs, cache, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    only = mode == "rescore"
    if only:
        if not (cache / "reproduced").exists():
            raise SystemExit("run reproduce first")
        token = Registry(OUT / "registry").open_holdout(
            "crypto-only-rescore", "decision 41: four frozen combinations, crypto-only universe"
        )
    else:
        token = HoldoutToken("reproduce-published", "decision 41")
    out = {}
    for arm, market in ARMS.items():
        p = load(market, cache, only)
        r = score(arm, runs, p, cache / mode / arm, token)
        old = json.loads((runs / arm / "holdout.json").read_text())
        now, was = line(r), line(old)
        out[arm] = r
        print(arm, {k: (round(was[k], 4), round(now[k], 4)) for k in now}, flush=True)
        if not only:
            assert np.allclose(list(now.values()), list(was.values()), rtol=1e-6), arm
    if only:
        (OUT / "rescore.json").write_text(json.dumps(out, indent=1))
    else:
        (cache / "reproduced").write_text("all four arms match")


if __name__ == "__main__":
    main()
