"""Markdown table of a run directory's validation results and the frozen combination."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(run_dir: Path) -> None:
    rows = json.loads((run_dir / "validation.json").read_text())
    print(f"## {run_dir.name}: validation of {len(rows)} candidates\n")
    print("| HAC t (5d IC) | p | BH discovery | survives | net SR | formula |")
    print("|---:|---:|:-:|:-:|---:|---|")
    for r in rows:
        print(
            f"| {r['ic']['5']['nw_t']:.2f} | {r['p_value']:.4f} | {r['bh_discovery']} | "
            f"{r['survives']} | {r['backtest']['sharpe_net']:.2f} | `{r['formula'][:90]}` |"
        )
    combo = run_dir / "combination.json"
    if combo.exists():
        c = json.loads(combo.read_text())
        print(f"\nFrozen combination `{c['id']}`:\n\n```json\n{json.dumps(c, indent=1)}\n```")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
