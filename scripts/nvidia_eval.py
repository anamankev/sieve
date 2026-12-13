"""Score logged sieve dev formulas the way NVIDIA's agent would, next to sieve's own evaluation.

Usage: python scripts/nvidia_eval.py runs/stocks runs/stocks-llm-rerun runs/stocks-random-* ...
           [--sp500yf-runs runs/sp500yf] [--stocks-runs runs/stocks] [--out runs/nvidia-eval]

Every dev trial in the given run dirs' registries is read; formulas that parse with the sp500yf
fields (OHLCV-derived only) are kept, de-duplicated by formula id. For each formula:

(a) NVIDIA's metrics (`nvidia_metrics`) on the sp500yf panel over all of 2012-2025, in-sample,
    no costs, and whether NVIDIA's acceptance rule calls it good;
(b) sieve's dev gate (HAC t >= 2 on the 5-day IC and positive net Sharpe) on the sp500yf panel
    over the same dev dates as the stocks run: isolates the universe (survivors only, adjusted
    prices) from the evaluation protocol;
(c) the already-logged sieve dev result on the point-in-time stocks universe, and the
    validation.json outcome when the formula was validated.

Writes <out>/nvidia_eval.csv and <out>/summary.md, and prints the summary. Reads aggregates from
the run dirs and the sp500yf panel only; the stocks panel is read for its dates only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from sieve import dsl, panel, research
from sieve.panel import Panel
from sieve.registry import Period, Splits

NVIDIA_REPO = "NVIDIA-AI-Blueprints/quantitative-signal-discovery-agent"
FORWARD_PERIODS = 5  # forward_periods in configs/config-optimization.yml line 64
IC_THRESHOLD = 0.02  # ic_threshold in configs/config-optimization.yml line 60 (code default 0.03)
P_VALUE_THRESHOLD = 0.05  # p_value_threshold in the same config, line 61
MIN_NAMES = 10  # signal_evaluator.py line 173


def nvidia_metrics(
    signal: np.ndarray,
    close: np.ndarray,
    periods: int = FORWARD_PERIODS,
    ic_threshold: float = IC_THRESHOLD,
    p_value_threshold: float = P_VALUE_THRESHOLD,
) -> dict[str, Any]:
    """NVIDIA's rank IC, t-statistic and acceptance rule, ported to (days x securities) arrays.

    Upstream is github.com/NVIDIA-AI-Blueprints/quantitative-signal-discovery-agent,
    src/signal_discovery_workflow/ (Apache-2.0, see NOTICE); line numbers are of main at the time
    of writing.

    Forward return (signal_evaluator.py lines 112-124, `compute_forward_returns`):
        close.shift(-periods) / close - 1        # periods = 5, close-to-close, no execution lag

    Per-date rank IC (signal_evaluator.py lines 127-229, `compute_rank_ic`):
      - each date: drop NaNs from the signal row and the forward-return row, keep the names in
        both; skip the date if fewer than 10 remain (line 173) or if either vector has a
        population std below 1e-10 (line 180);
      - correlation = scipy.stats.spearmanr(signal, forward_return) (line 184); NaN is skipped.
    Aggregation (lines 201-212), every date weighted equally, no overlap correction:
        mean_ic = mean(ic); ic_std = np.std(ic) (population, ddof=0); ic_ir = mean_ic / ic_std
        t_stat  = mean_ic / (ic_std / sqrt(n)); p_value = 2 * (1 - t.cdf(|t_stat|, df=n - 1))
      with ic_ir, t_stat and p_value None when ic_std is 0.

    Acceptance (signal_discovery_optimization_workflow.py lines 283-290, `is_acceptable`):
        False if mean_ic is None or |mean_ic| < ic_threshold
        False if p_value is not None and p_value > p_value_threshold
        True otherwise
    The README states the same rule ("|IC| >= ic_threshold (default: 0.02)", "p-value <=
    p_value_threshold (default: 0.05)", lines 167-170) and both shipped configs set 0.02 and
    0.05; the pydantic default in the workflow file (line 227) is 0.03, which is not what the
    configs use. The sign of the IC does not matter: a signal with strongly negative IC is good.

    Differences that are not ours to fix: the t-statistic treats the 5-day overlapping returns as
    independent daily draws, so it is inflated by roughly sqrt(5); there is no train/test split,
    no cost, no multiple-testing control. `good` is added here and is not a key upstream returns.
    Prices come from the panel as float32, so forward returns differ from upstream's float64 CSV
    at the 1e-7 relative level.
    """
    sig = np.asarray(signal, dtype=np.float64)
    cl = np.asarray(close, dtype=np.float64)
    fwd = np.full_like(cl, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        if periods < cl.shape[0]:
            fwd[:-periods] = cl[periods:] / cl[:-periods] - 1.0

    ics: list[float] = []
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for t in range(sig.shape[0]):
            ok = ~np.isnan(sig[t]) & ~np.isnan(fwd[t])
            if ok.sum() < MIN_NAMES:
                continue
            sv, rv = sig[t, ok], fwd[t, ok]
            if np.std(sv) < 1e-10 or np.std(rv) < 1e-10:
                continue
            try:
                corr, _ = stats.spearmanr(sv, rv)
            except Exception:
                continue
            if not np.isnan(corr):
                ics.append(float(corr))

    if not ics:
        return {
            "mean_ic": None,
            "ic_std": None,
            "ic_ir": None,
            "t_stat": None,
            "p_value": None,
            "num_periods": 0,
            "good": False,
        }
    arr = np.array(ics)
    mean_ic = float(np.mean(arr))
    ic_std = float(np.std(arr))
    n = len(ics)
    ic_ir = mean_ic / ic_std if ic_std > 0 else None
    t_stat = mean_ic / (ic_std / np.sqrt(n)) if ic_std > 0 else None
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1))) if t_stat is not None else None
    good = not (abs(mean_ic) < ic_threshold) and not (
        p_value is not None and p_value > p_value_threshold
    )
    return {
        "mean_ic": mean_ic,
        "ic_std": ic_std,
        "ic_ir": ic_ir,
        "t_stat": None if t_stat is None else float(t_stat),
        "p_value": p_value,
        "num_periods": n,
        "good": good,
    }


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def logged_dev_trials(run_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    """Latest dev record per formula id across the run dirs, with the dirs that logged it."""
    out: dict[str, dict[str, Any]] = {}
    for d in run_dirs:
        log = d / "registry" / "trials.jsonl"
        if not log.exists():
            continue
        for line in log.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("period") != Period.DEV.value or "formula_id" not in r:
                continue
            cur = out.get(r["formula_id"])
            runs = sorted({*(cur["runs"] if cur else []), d.name})
            if cur is None or str(r.get("logged_at", "")) >= str(cur.get("logged_at", "")):
                out[r["formula_id"]] = {**r, "runs": runs}
            else:
                cur["runs"] = runs
    return out


def validation_outcomes(run_dirs: list[Path]) -> dict[str, bool]:
    """Formula -> survives, from every run dir's validation.json."""
    out: dict[str, bool] = {}
    for d in run_dirs:
        f = d / "validation.json"
        if f.exists():
            for r in json.loads(f.read_text()):
                out[r["formula"]] = out.get(r["formula"], False) or bool(r["survives"])
    return out


def logged_gate(rec: dict[str, Any]) -> tuple[float, float, bool]:
    """The dev gate from a logged record, same rule as research.passes_dev."""
    t = float(rec["ic"][str(research.PRIMARY_HORIZON)]["nw_t"])
    sr = float(rec["backtest"]["sharpe_net"])
    ok = (
        math.isfinite(t)
        and t >= research.DEV_MIN_T
        and math.isfinite(sr)
        and sr > research.DEV_MIN_NET_SHARPE
    )
    return t, sr, ok


def _fmt(x: float | None, nd: int = 4) -> str:
    return "" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"


COLUMNS = (
    "formula_id", "formula", "runs",
    "nv_mean_ic", "nv_ic_std", "nv_ic_ir", "nv_t_stat", "nv_p_value", "nv_num_periods", "nv_good",
    "yf_dev_hac_t", "yf_dev_net_sharpe", "yf_dev_pass",
    "pit_dev_hac_t", "pit_dev_net_sharpe", "pit_dev_pass",
    "validated", "survives_validation",
)  # fmt: skip


def evaluate(
    trials: dict[str, dict[str, Any]],
    outcomes: dict[str, bool],
    full: Panel,
    splits: Splits,
) -> tuple[list[dict[str, Any]], int]:
    """One row per formula that parses on the sp500yf fields; also the number that did not."""
    dev = full.window(Period.DEV, splits)
    close = full.field("close")
    rows: list[dict[str, Any]] = []
    dropped = 0
    for fid, rec in sorted(trials.items()):
        try:
            node = dsl.parse(str(rec["formula"]), full.available_fields)
        except dsl.FormulaError:
            dropped += 1
            continue
        nv = nvidia_metrics(research.compute_signal(node, full), close)
        s, _ = research.score(node, dev, Period.DEV)
        yf_ok = research.passes_dev(s)
        t, sr, pit_ok = logged_gate(rec)
        validated = str(rec["formula"]) in outcomes
        rows.append(
            {
                "formula_id": fid,
                "formula": rec["formula"],
                "runs": "+".join(rec["runs"]),
                "nv_mean_ic": _fmt(nv["mean_ic"], 6),
                "nv_ic_std": _fmt(nv["ic_std"], 6),
                "nv_ic_ir": _fmt(nv["ic_ir"]),
                "nv_t_stat": _fmt(nv["t_stat"], 3),
                "nv_p_value": _fmt(nv["p_value"], 6),
                "nv_num_periods": nv["num_periods"],
                "nv_good": nv["good"],
                "yf_dev_hac_t": _fmt(s.ic[research.PRIMARY_HORIZON].nw_t, 3),
                "yf_dev_net_sharpe": _fmt(s.backtest.sharpe_net, 3),
                "yf_dev_pass": yf_ok,
                "pit_dev_hac_t": _fmt(t, 3),
                "pit_dev_net_sharpe": _fmt(sr, 3),
                "pit_dev_pass": pit_ok,
                "validated": validated,
                "survives_validation": outcomes[str(rec["formula"])] if validated else "",
            }
        )
    return rows, dropped


def _pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k} / {n} = {100 * k / n:.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f}%)" if n else "n/a"


def summarize(rows: list[dict[str, Any]], dropped: int, full: Panel, run_names: list[str]) -> str:
    n = len(rows)
    nv = sum(r["nv_good"] for r in rows)
    yf = sum(r["yf_dev_pass"] for r in rows)
    pit = sum(r["pit_dev_pass"] for r in rows)
    val = [r for r in rows if r["validated"]]
    surv = sum(bool(r["survives_validation"]) for r in rows if r["validated"])
    nv_not_pit = sum(r["nv_good"] and not r["pit_dev_pass"] for r in rows)
    d0, d1 = str(full.dates[0]), str(full.dates[-1])
    return "\n".join(
        [
            "## NVIDIA's evaluation versus sieve's, on the same formulas",
            "",
            f"Run dirs: {', '.join(run_names)}. {n} unique logged dev formulas parse on the "
            f"sp500yf fields ({dropped} more use fields Yahoo bars cannot supply and are "
            f"excluded). sp500yf panel: {full.permnos.size} tickers, {d0} to {d1}.",
            "",
            "| Evaluation | Formulas passing |",
            "|---|---|",
            f"| NVIDIA discovery: |mean rank IC| >= {IC_THRESHOLD} and p <= {P_VALUE_THRESHOLD}, "
            f"5-day forward return, sp500yf {d0[:4]}-{d1[:4]} in-sample, no costs | "
            f"{_pct(nv, n)} |",
            f"| sieve dev gate (HAC t >= {research.DEV_MIN_T}, net Sharpe > 0) on sp500yf, "
            f"dev dates | {_pct(yf, n)} |",
            f"| sieve dev gate on the point-in-time stocks universe (as logged) | {_pct(pit, n)} |",
            f"| survive sieve validation (FDR on unseen dates), of all formulas | "
            f"{_pct(surv, n)} |",
            "",
            f"Validation was run on {len(val)} of the {n} formulas (only dev-gate candidates "
            f"reach it); {surv} of those survive. {nv_not_pit} of the {nv} NVIDIA discoveries "
            "fail sieve's dev gate on the point-in-time universe.",
            "",
            "Caveat: the formulas were proposed by an agent that saw point-in-time dev feedback, "
            "so they are not a sample of what NVIDIA's own loop would propose. The comparison "
            "measures how the two evaluations judge the same formulas.",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--sp500yf-runs", type=Path, default=Path("runs/sp500yf"))
    ap.add_argument("--stocks-runs", type=Path, default=None, help="check dev dates against it")
    ap.add_argument("--out", type=Path, default=Path("runs/nvidia-eval"))
    a = ap.parse_args(argv)

    cache = Path(json.loads((a.sp500yf_runs / "config.json").read_text())["panel_cache"])
    full = panel.load(cache)
    splits = Splits.sp500yf()
    if a.stocks_runs is not None:
        # Same dev dates on both universes, or (b) would not isolate the universe.
        stocks_dates = panel.load(
            Path(json.loads((a.stocks_runs / "config.json").read_text())["panel_cache"])
        ).dates
        counts = []
        for dates, sp in ((full.dates, splits), (stocks_dates, Splits.stocks())):
            lo, hi = (np.datetime64(d, "D") for d in sp.dev)
            counts.append(int(((dates >= lo) & (dates <= hi)).sum()))
        print(f"dev days: sp500yf {counts[0]}, stocks {counts[1]}")
        if counts[0] != counts[1]:
            print("::warning::sp500yf and stocks dev calendars differ in length")

    trials = logged_dev_trials(a.run_dirs)
    rows, dropped = evaluate(trials, validation_outcomes(a.run_dirs), full, splits)
    if not rows:
        raise SystemExit("no logged dev formula parses on the sp500yf fields")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "nvidia_eval.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    text = summarize(rows, dropped, full, [d.name for d in a.run_dirs])
    (a.out / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
