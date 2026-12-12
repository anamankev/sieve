"""Markdown summary of a run directory's trial log: counts, gate passes, top dev results."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(run_dir: Path) -> None:
    log = run_dir / "registry" / "trials.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    dev = [r for r in rows if r.get("period") == "dev"]
    cands = run_dir / "candidates.json"
    n_cand = len(json.loads(cands.read_text())) if cands.exists() else 0
    print(f"## {run_dir.name}: {len(dev)} dev trials, {n_cand} candidates passed the dev gate\n")
    print("| HAC t (5d IC) | mean IC | gross SR | net SR | turnover | formula |")
    print("|---:|---:|---:|---:|---:|---|")
    for r in sorted(dev, key=lambda r: -r["backtest"]["sharpe_net"])[:15]:
        b, ic = r["backtest"], r["ic"]["5"]
        print(
            f"| {ic['nw_t']:.2f} | {ic['mean_ic']:.4f} | {b['sharpe_gross']:.2f} | "
            f"{b['sharpe_net']:.2f} | {b['turnover_daily']:.3f} | `{r['formula'][:90]}` |"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
