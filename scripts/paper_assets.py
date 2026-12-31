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
    "random-matched": "Random, pilot-matched",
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


def ranked_t(rows: list[dict]) -> list[float]:
    """t-statistics of the trials that rank assets well enough to form a portfolio (decision 56).

    A constant formula such as Sign(spread) ranks nothing: its ICs are rounding error, whose
    t-statistic can be any size. Such trials have no net Sharpe ratio and never pass the gate.
    """
    return [t5(r) for r in rows
            if math.isfinite(t5(r)) and math.isfinite(float(r["backtest"]["sharpe_net"]))]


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
                     "t": ranked_t(rows)})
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


# One entity, one colour, in every figure: language models are blue, random search is grey.
BLUE, NAVY, BLACK = "#2f6db5", "#12355b", "#111111"
GREY, DARK_GREY, LIGHT_GREY = "#a3a3a3", "#6b6b6b", "#c9c9c9"
NO_DATE = {"CreationDate": None}  # the same logs then give the same file, byte for byte
STYLE = {
    "font.size": 8, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "axes.labelsize": 8.5, "axes.linewidth": 0.7, "axes.axisbelow": True, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "xtick.direction": "in",
    "ytick.direction": "in", "legend.fontsize": 8, "legend.edgecolor": "#999999",
    "legend.fancybox": False, "legend.framealpha": 1.0, "patch.linewidth": 0.6,
    "pdf.fonttype": 42}
CLIP = 6.0  # end bins of the t-statistic histograms collect everything beyond this


def pooled_t(arms: list[dict]) -> tuple[np.ndarray, int]:
    """t-statistics of several arms and their total number of trials."""
    return (np.concatenate([np.asarray(r["t"]) for a in arms for r in a["reps"]]),
            sum(a["n"] for a in arms))


def fig_t_distribution(plt, out: Path, allres: dict) -> None:
    models = [("llm-rerun", "Nemotron Ultra"), ("llm-rerun-lightning", "Nemotron Lightning")]
    bins = np.arange(-CLIP, CLIP + 1)
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.7), sharex=True, sharey=True)
    for col, (ds, name) in enumerate(DATASETS.items()):
        rand, n_rand = pooled_t([allres[ds]["random-uniform"], allres[ds]["random-matched"]])
        for row, (arm, label) in enumerate(models):
            ax = axes[row, col]
            t, n = pooled_t([allres[ds][arm]])
            for x, m, style in (
                (rand, n_rand, {"color": LIGHT_GREY, "label": "Random search"}),
                (t, n, {"histtype": "step", "color": BLUE, "lw": 1.4, "label": "Language model"}),
            ):
                ax.hist(np.clip(x, -CLIP, CLIP - 1e-9), bins=bins,
                        weights=np.full(x.size, 100 / m), **style)
            gate = research.DEV_MIN_T
            ax.axvline(gate, ymax=0.62, color=BLACK, lw=0.9, ls="--")
            ax.text(0.98, 0.95, f"Share with $t\\geq 2$\nModel {100 * (t >= gate).sum() / n:.0f}%\n"
                    f"Random {100 * (rand >= gate).sum() / n_rand:.0f}%",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5, linespacing=1.25)
            if row == 0:
                ax.set_title(name, fontsize=9)
            else:
                ax.set_xlabel("Development IC $t$-statistic")
            if col == 0:
                ax.set_ylabel(f"{label}\n% of trials")
    axes[0, 0].set_xlim(-CLIP, CLIP)
    axes[0, 0].set_xticks([-4, -2, 0, 2, 4])
    axes[0, 0].set_ylim(0, 1.3 * axes[0, 0].get_ylim()[1])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.8, h_pad=0.8)
    fig.savefig(out / "fig_ic_t.pdf", metadata=NO_DATE)
    plt.close(fig)


def fig_capacity(plt, root: Path, out: Path) -> None:
    combos = [("crypto-random-matched", "Spot,\nrandom matched", BLACK, "o", "-"),
              ("perp-llm-rerun", "Perpetual,\nlanguage model", BLUE, "s", "-"),
              ("perp-random-uniform", "Perpetual,\nrandom uniform", GREY, "^", "-"),
              ("perp-random-matched", "Perpetual,\nrandom matched", DARK_GREY, "D", "--")]
    fig, ax = plt.subplots(figsize=(3.03, 2.35))
    for d, label, color, marker, ls in combos:
        f = root / d / "holdout.json"
        if not f.exists():
            continue
        cap = json.loads(f.read_text())["capacity_net_sharpe"]
        xs = sorted(cap, key=float)
        ys = [cap[x] for x in xs]
        ax.plot([float(x) / 1e6 for x in xs], ys, color=color, marker=marker, ls=ls, ms=4, lw=1.4)
        dy = 3 if d == "perp-random-uniform" else 0
        ax.annotate(label, (float(xs[-1]) / 1e6, ys[-1]), xytext=(9, dy), va="center",
                    textcoords="offset points", fontsize=7, linespacing=1.0,
                    annotation_clip=False)
    ax.axhline(0, color=BLACK, lw=0.7)
    ax.set_xscale("log")
    ax.set_xticks([0.2, 1, 5, 20], ["0.2", "1", "5", "20"])
    ax.minorticks_off()
    ax.set_xlabel("Capital ($ million, log scale)".replace("$", "\\$"))
    ax.set_ylabel("Holdout net Sharpe ratio")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_capacity.pdf", metadata=NO_DATE)
    plt.close(fig)


def fig_cutoff(plt, root: Path, out: Path) -> None:
    f = root / "stocks-cutoff" / "cutoff_holdout.json"
    if not f.exists():
        return
    res = json.loads(f.read_text())
    arms = [("gemma4", "Gemma 4", BLUE), ("nemotron", "Nemotron 3.5", NAVY),
            ("random-uniform", "Random, uniform", LIGHT_GREY),
            ("random-matched", "Random, matched", DARK_GREY)]
    windows = [("W1", "W1\nboth models\nsaw it"), ("W3", "W3\nonly Nemotron\nsaw it"),
               ("W4", "W4\nneither model\nsaw it")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.45), width_ratios=(1.25, 1))
    for i, (arm, label, color) in enumerate(arms):
        left.bar(np.arange(3) + (i - 1.5) * 0.2,
                 [100 * res["window_means"][arm][w] for w, _ in windows], 0.18, color=color,
                 label=label)
    left.axhline(0, color=BLACK, lw=0.7)
    left.set_xticks(range(3), [label for _, label in windows])
    left.tick_params(axis="x", length=0)
    left.grid(visible=False, axis="x")
    left.set_ylabel(r"Mean daily IC ($\times$100)")
    left.set_title("(a) Holdout IC by window", fontsize=9)
    left.legend(loc="upper left", fontsize=7)
    twfe = res["twfe"]
    tests = [("Primary: W3 vs W4", res["primary"]["estimate"], res["primary"]["se"]),
             ("Placebo: W1 vs W4", res["both_seen_w1"]["estimate"], res["both_seen_w1"]["se"]),
             ("Gemma vs random", res["vs_random"]["gemma4"]["estimate"],
              res["vs_random"]["gemma4"]["se"]),
             ("Nemotron vs random", res["vs_random"]["nemotron"]["estimate"],
              res["vs_random"]["nemotron"]["se"]),
             ("Pooled fixed effects", twfe["beta_seen"], twfe["se"])]
    for y, (_, est, se) in enumerate(tests):
        # 90% two-sided interval: clears zero from above exactly when the one-sided 5% test rejects
        right.errorbar(100 * est, y, xerr=164.4854 * se, fmt="o", color=BLACK if y else BLUE,
                       ms=4.5, lw=1.4, capsize=2.5)
    right.axvline(0, color=BLACK, lw=0.7)
    right.set_yticks(range(len(tests)), [name for name, _, _ in tests])
    right.set_ylim(len(tests) - 0.5, -0.5)
    right.tick_params(axis="y", length=0)
    right.grid(visible=False, axis="y")
    right.set_xlabel(r"Memorization premium (IC $\times$100)")
    right.set_title("(b) Estimated premium, 90% interval", fontsize=9)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "fig_cutoff.pdf", metadata=NO_DATE)
    plt.close(fig)


def figures(root: Path, out: Path, allres: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    fig_t_distribution(plt, out, allres)
    fig_capacity(plt, root, out)
    fig_cutoff(plt, root, out)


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
