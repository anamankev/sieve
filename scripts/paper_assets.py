"""Tables, tests and figures for the paper, computed from the trial logs on research-runs.

Usage: python scripts/paper_assets.py <runs root> <output dir>

Run directories are named <dataset>-<generator>[-<tag>]: the untagged directory is replicate 1
and tags s2, s3 (random seeds) or r2 (a second LLM run) are further replicates of the same arm.
Tag "lightning" is a different model and forms its own arm (on stocks it is the training-cutoff
study's run, decision 43). Pass rates are given for all trials and for trials not flagged as
duplicates, and models are compared with random search on both. Reads only dev-period trial
aggregates, validation results and holdout summaries; never panel data.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

from sieve import research

DATASETS = {"stocks": "US equities", "crypto": "Crypto spot", "perp": "Crypto perpetual"}
ARMS = {
    "llm-rerun": "LLM (Nemotron Ultra)",
    "llm-rerun-lightning": "LLM (Nemotron Lightning)",
    "random-uniform": "Random, uniform fields",
    "random-matched": "Random, matched fields",
}
REPLICATE_TAGS = ("", "s2", "s3", "r2")
Z95 = 1.959963984540054


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p, z = k / n, Z95
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def trials(run: Path) -> list[dict]:
    log = run / "registry" / "trials.jsonl"
    if not log.exists():
        return []
    rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
    return [r for r in rows if r.get("period") == "dev"]


def t5(r: dict) -> float:
    return float(r["ic"][str(research.PRIMARY_HORIZON)]["nw_t"])


def passes(r: dict) -> bool:
    t, sr = t5(r), float(r["backtest"]["sharpe_net"])
    return math.isfinite(t) and t >= research.DEV_MIN_T and math.isfinite(sr) and sr > 0


def survivors(run: Path) -> tuple[int, int]:
    f = run / "validation_corrected.json"  # decision 26: re-scored with the cost cap
    if not f.exists():
        f = run / "validation.json"
    if not f.exists():
        return 0, 0
    rows = json.loads(f.read_text())
    return sum(bool(r.get("survives")) for r in rows), len(rows)


def replicate_dirs(root: Path, ds: str, arm: str) -> list[Path]:
    if arm == "llm-rerun-lightning":
        names = [f"{ds}-llm-rerun-lightning", f"{ds}-llm-rerun-cutoff-nemotron"]
        return [d for d in (root / x for x in names) if d.exists()]
    out = []
    for tag in REPLICATE_TAGS:
        d = root / (f"{ds}-{arm}-{tag}" if tag else f"{ds}-{arm}")
        if d.exists() and trials(d):
            out.append(d)
    return out


def arm_stats(dirs: list[Path]) -> dict:
    reps = []
    for d in dirs:
        rows = trials(d)
        k = sum(passes(r) for r in rows)
        dup = sum("duplicate_of" in r for r in rows)
        s, c = survivors(d)
        ku = sum(passes(r) and "duplicate_of" not in r for r in rows)
        reps.append({"dir": d.name, "n": len(rows), "pass": k, "dup": dup, "surv": s, "cand": c,
                     "n_new": len(rows) - dup, "pass_new": ku,
                     "t": [t5(r) for r in rows if math.isfinite(t5(r))]})
    n, k = sum(r["n"] for r in reps), sum(r["pass"] for r in reps)
    lo, hi = wilson(k, n)
    return {"reps": reps, "n": n, "pass": k, "rate": k / n if n else math.nan, "lo": lo,
            "hi": hi, "dup": sum(r["dup"] for r in reps) / n if n else math.nan,
            "n_new": sum(r["n_new"] for r in reps), "pass_new": sum(r["pass_new"] for r in reps),
            "surv": sum(r["surv"] for r in reps), "cand": sum(r["cand"] for r in reps)}


def pct(x: float) -> str:
    return "--" if not math.isfinite(x) else f"{100 * x:.1f}\\%"


def compare(a: dict, b: dict) -> dict[str, float]:
    """Two-sided Fisher p-values for pass rates, on all trials and without duplicates."""
    def p(k: str, n: str) -> float:
        return float(fisher_exact([[a[k], a[n] - a[k]], [b[k], b[n] - b[k]]])[1])

    return {"p": p("pass", "n"), "p_new": p("pass_new", "n_new")}


def ablation_table(ds: str, res: dict) -> str:
    lines = [
        "\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
        "Generator & Runs & Trials & Pass rate [95\\% CI] & Per-run rates & Duplicates "
        "& Without duplicates & Survivors \\\\", "\\midrule",
    ]
    for arm, label in ARMS.items():
        a = res.get(arm)
        if not a or not a["n"]:
            continue
        per = ", ".join(f"{100 * r['pass'] / r['n']:.1f}" for r in a["reps"] if r["n"])
        lines.append(
            f"{label} & {len(a['reps'])} & {a['n']} & {pct(a['rate'])} [{100 * a['lo']:.1f}, "
            f"{100 * a['hi']:.1f}] & {per} & {pct(a['dup'])} & "
            f"{pct(a['pass_new'] / a['n_new'])} ({a['pass_new']}/{a['n_new']}) & "
            f"{a['surv']} of {a['cand']} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    tests = []
    for model in ("llm-rerun", "llm-rerun-lightning"):
        for arm in ("random-uniform", "random-matched"):
            a, b = res.get(model), res.get(arm)
            if a and b and a["n"] and b["n"]:
                tests.append({"model": model, "vs": arm, **compare(a, b)})
    res["_tests"] = tests
    return "\n".join(lines) + "\n"


def figures(root: Path, out: Path, allres: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    colors = {"llm-rerun": "#1f4e79", "llm-rerun-lightning": "#6fa8dc",
              "random-uniform": "#b45f06", "random-matched": "#e69138"}

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
    for ax, (ds, name) in zip(axes, DATASETS.items(), strict=True):
        for arm, label in ARMS.items():
            a = allres[ds].get(arm)
            if not a or not a["n"]:
                continue
            t = np.sort(np.concatenate([np.asarray(r["t"]) for r in a["reps"]]))
            ax.plot(t, 1 - np.arange(t.size) / t.size, color=colors[arm], lw=1.1, label=label)
        ax.axvline(research.DEV_MIN_T, color="0.4", lw=0.7, ls="--")
        ax.set_yscale("log")
        ax.set_xlim(-2, 6)
        ax.set_title(name)
        ax.set_xlabel("Development IC $t$-statistic")
    axes[0].set_ylabel("Share of trials above $t$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "fig_ic_t.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.0), sharex=True)
    for ax, (ds, name) in zip(axes, DATASETS.items(), strict=True):
        labels, y = [], 0
        for arm, label in ARMS.items():
            a = allres[ds].get(arm)
            if not a or not a["n"]:
                continue
            ax.errorbar(100 * a["rate"], y, xerr=[[max(0.0, 100 * (a["rate"] - a["lo"]))],
                        [max(0.0, 100 * (a["hi"] - a["rate"]))]], fmt="o", color=colors[arm], ms=4,
                        capsize=2, lw=1)
            for r in a["reps"]:
                if r["n"]:
                    ax.plot(100 * r["pass"] / r["n"], y + 0.25, "|", color=colors[arm], ms=5)
            labels.append(label)
            y += 1
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else [""] * len(labels))
        ax.invert_yaxis()
        ax.set_title(name)
        ax.set_xlabel("Development-gate pass rate (%)")
    fig.tight_layout()
    fig.savefig(out / "fig_pass_rates.pdf")
    plt.close(fig)

    combos = [("crypto-random-matched", "Spot, random matched"),
              ("perp-llm-rerun", "Perpetual, LLM"),
              ("perp-random-uniform", "Perpetual, random uniform"),
              ("perp-random-matched", "Perpetual, random matched")]
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    for (d, label), c in zip(combos, ["#b45f06", "#1f4e79", "#999999", "#e69138"], strict=True):
        f = root / d / "holdout.json"
        if not f.exists():
            continue
        cap = json.loads(f.read_text())["capacity_net_sharpe"]
        xs = sorted(cap, key=float)
        ax.plot([float(x) / 1e6 for x in xs], [cap[x] for x in xs], "o-", color=c, ms=3,
                lw=1.1, label=label)
    ax.axhline(0, color="0.4", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Capital (\\$ million)")
    ax.set_ylabel("Holdout net Sharpe ratio")
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(out / "fig_capacity.pdf")
    plt.close(fig)


def main(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    allres: dict = defaultdict(dict)
    summary = {}
    for ds in DATASETS:
        for arm in ARMS:
            dirs = replicate_dirs(root, ds, arm)
            if dirs:
                allres[ds][arm] = arm_stats(dirs)
        (out / f"tab_ablation_{ds}.tex").write_text(ablation_table(ds, allres[ds]))
        summary[ds] = {
            arm: {k: v for k, v in a.items() if k != "reps"}
            | {"runs": [{k: v for k, v in r.items() if k != "t"} for r in a["reps"]]}
            for arm, a in allres[ds].items() if not arm.startswith("_")
        } | {"tests": allres[ds].get("_tests", [])}
    (out / "ablation_stats.json").write_text(json.dumps(summary, indent=1, default=float))
    figures(root, out, allres)
    print(json.dumps({ds: summary[ds]["tests"] for ds in summary}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
