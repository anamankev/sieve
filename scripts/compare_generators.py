"""Markdown table comparing proposal sources (LLM vs random) from their dev trial logs.

Usage: python scripts/compare_generators.py runs/stocks runs/stocks-random-uniform ...

Reads only runs/<dir>/registry/trials.jsonl and only dev-period aggregates. The deflated Sharpe
of the best formula uses the logged daily Sharpe and day count under a Gaussian-returns
approximation (skew and kurtosis are not logged), against the expected best Sharpe of that
run's own trials, whose variance comes from the logged daily Sharpes.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from sieve import research, stats

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def dev_rows(run_dir: Path) -> list[dict]:
    log = run_dir / "registry" / "trials.jsonl"
    if not log.exists():
        return []
    rows = (json.loads(line) for line in log.read_text().splitlines() if line.strip())
    return [r for r in rows if r.get("period") == "dev"]


def _t(r: dict) -> float:
    return float(r["ic"][str(research.PRIMARY_HORIZON)]["nw_t"])


def _passes(r: dict) -> bool:
    t, sr = _t(r), float(r["backtest"]["sharpe_net"])
    return (
        math.isfinite(t)
        and t >= research.DEV_MIN_T
        and math.isfinite(sr)
        and sr > research.DEV_MIN_NET_SHARPE
    )


def deflated_sharpe_of_best(rows: list[dict]) -> float:
    ok = [r for r in rows if math.isfinite(float(r["backtest"]["sharpe_net"]))]
    if not ok:
        return float("nan")
    best = max(ok, key=lambda r: float(r["backtest"]["sharpe_net"]))
    sr = best.get("sharpe_daily_net")
    n = int(best["backtest"]["n_days"])
    if sr is None or not math.isfinite(sr) or n < 30:
        return float("nan")
    daily = np.array([r.get("sharpe_daily_net", np.nan) for r in rows], dtype=np.float64)
    daily = daily[np.isfinite(daily)]
    var = float(daily.var(ddof=1)) if daily.size > 1 else 0.0
    sr0 = stats.expected_max_sharpe(len(rows), var)
    z = (float(sr) - sr0) * math.sqrt(n - 1) / math.sqrt(1.0 + 0.5 * float(sr) ** 2)
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def row_for(run_dir: Path) -> str:
    rows = dev_rows(run_dir)
    n = len(rows)
    k = sum(_passes(r) for r in rows)
    lo, hi = wilson(k, n)
    ts = np.array([_t(r) for r in rows], dtype=np.float64)
    ts = ts[np.isfinite(ts)]
    med, p90 = (float(np.median(ts)), float(np.percentile(ts, 90))) if ts.size else (math.nan,) * 2
    srs = [float(r["backtest"]["sharpe_net"]) for r in rows]
    srs = [s for s in srs if math.isfinite(s)]
    best = max(srs) if srs else math.nan
    rate = f"{k / n:.1%} [{lo:.1%}, {hi:.1%}]" if n else "n/a"
    return (
        f"| `{run_dir.name}` | {n} | {rate} | {med:.2f} | {p90:.2f} | {best:.2f} "
        f"| {deflated_sharpe_of_best(rows):.3f} |"
    )


def main(dirs: list[Path]) -> None:
    print(
        "| run | dev trials | dev-gate pass rate (Wilson 95% CI) | median dev IC t "
        "| p90 dev IC t | best dev net Sharpe | deflated Sharpe of best |"
    )
    print("|---|---:|---|---:|---:|---:|---:|")
    for d in dirs:
        print(row_for(d))


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]])
