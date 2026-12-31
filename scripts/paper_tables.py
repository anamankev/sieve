"""Tables and one figure built from logged results only (decisions 55 and 57 to 59).

    python scripts/paper_tables.py extract runs/confirm docs/paper/generated
    python scripts/paper_tables.py build <research-runs checkout>/runs docs/paper/generated

`extract` writes one row per validated candidate of the confirmatory test, so that `build` can be
run without the 860 run directories. `build` reads logged results only: it never loads a panel,
scores a signal or opens a holdout.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
from paper_assets import (
    ARMS,
    BLACK,
    BLUE,
    DARK_GREY,
    DATASETS,
    GREY,
    NO_DATE,
    STYLE,
    arm_stats,
    fig_capacity,
    ranked_t,
    replicate_dirs,
    t5,
    trials,
)
from scipy.signal import lfilter
from scipy.stats import norm, ttest_ind

from sieve import metrics, research

MULTIPLIERS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
CUTOFFS = (0.10, 0.05, 0.025, 0.01, 0.005)
ALPHA = 0.05  # one-sided validation test of decision 46
GROUPS = {
    "llm-rerun": "LLM (Nemotron Ultra)",
    "random-uniform": "Random, uniform fields",
    "random-own": "Random, model's field mix",
}
FIELDS = (
    "dataset",
    "arm",
    "run",
    "formula_id",
    "p_value",
    "gross",
    "cost",
    "vol",
    "net_sharpe",
    "dev_net_sharpe",
)
CSV = "confirm_candidates.csv"


def split_name(run: str) -> tuple[str, str, str]:
    dataset, rest = run.split("-", 1)
    arm, tag = rest.rsplit("-", 1)
    return dataset, arm, tag


def dev_sharpe(run: Path) -> dict[str, float]:
    return {r["formula_id"]: float(r["backtest"]["sharpe_net"]) for r in trials(run)}


def small_p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def example_table(root: Path) -> str:
    """The first validated candidate of the first three runs of each arm that have one."""
    lines = [
        "\\begin{tabular}{@{}llp{0.62\\textwidth}rr@{}}",
        "\\toprule",
        "Generator & Run & Formula & $p$ & Net SR \\\\",
        "\\midrule",
    ]
    for arm, label in (("llm-rerun", "Model"), ("random-uniform", "Random")):
        found = 0
        for f in sorted(root.glob(f"perp-{arm}-*/validation.json")):
            good = [
                r
                for r in json.loads(f.read_text())
                if r["p_value"] <= ALPHA and r["backtest"]["sharpe_net"] > 0
            ]
            if good and found < 3:
                found += 1
                text = good[0]["formula"].replace("_", "\\_\\allowbreak ")
                lines.append(
                    f"{label} & {split_name(f.parent.name)[2]} & \\texttt{{{text}}} & "
                    f"{small_p(good[0]['p_value'])} & {good[0]['backtest']['sharpe_net']:.2f} \\\\"
                )
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"]) + "\n"


def depth(formula: str) -> int:
    """Nested operators, not counting a sign change."""

    def walk(n: ast.expr) -> int:
        if isinstance(n, ast.UnaryOp):
            return walk(n.operand)
        if isinstance(n, ast.Call):
            return 1 + max(map(walk, n.args), default=0)
        if isinstance(n, ast.BinOp):
            return 1 + max(walk(n.left), walk(n.right))
        if isinstance(n, ast.Compare):
            return 1 + max(map(walk, [n.left, *n.comparators]))
        return 0

    return walk(ast.parse(formula, mode="eval").body)


def deep_share(root: Path) -> dict[str, float]:
    """Share of logged formulas on perpetual futures that nest more than three operators."""
    out = {}
    for arm in ("llm-rerun", "random-uniform"):
        d = [depth(r["formula"]) for f in sorted(root.glob(f"perp-{arm}-*")) for r in trials(f)]
        out[arm] = sum(x > 3 for x in d) / len(d)
    return out


def test_size(n: int = 513, reps: int = 40_000) -> dict[str, list[float]]:
    """How often the one-sided Newey-West test rejects when there is nothing to find."""
    rng = np.random.default_rng(59)
    out = {}
    for rho in (0.0, 0.2):
        p = np.empty(reps)
        for i in range(reps):
            e = lfilter([1.0], [1.0, -rho], rng.standard_normal(n + 104))[100:]
            x = np.convolve(e, np.ones(5), mode="valid")
            p[i] = norm.sf(metrics.newey_west_t(x, metrics.hac_lags(5, n))[1])
        out[f"{rho:g}"] = [float((p <= a).mean()) for a in CUTOFFS]
    return out


def extract(root: Path, out: Path) -> None:
    """One row per candidate, and one row with an empty formula for a run without candidates."""
    rows = []
    own = {f: "random-own" for f in (root / "own").glob("*-*/validation.json")}
    for f in sorted([*root.glob("*-*/validation.json"), *own]):
        dataset, arm, tag = split_name(f.parent.name)
        arm = own.get(f, arm)
        head = {"dataset": dataset, "arm": arm, "run": tag}
        got = json.loads(f.read_text())
        dev = dev_sharpe(f.parent)
        for r in got:
            b = r["backtest"]
            x = (
                r["p_value"],
                b["ann_return_gross"],
                b["cost_drag_annual"],
                b["ann_vol"],
                b["sharpe_net"],
                dev[r["formula_id"]],
            )
            values = dict(zip(FIELDS[4:], (f"{v:.8g}" for v in x), strict=True))
            rows.append(head | {"formula_id": r["formula_id"]} | values)
        if not got:
            rows.append(head | dict.fromkeys(FIELDS[3:], ""))
    with (out / CSV).open("w", newline="") as h:
        w = csv.DictWriter(h, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "tab_examples.tex").write_text(example_table(root))
    (out / "formula_depth.json").write_text(json.dumps(deep_share(root), indent=1))


def net_sharpe(gross: float, cost: float, vol: float, m: float) -> float:
    """Net Sharpe ratio if every cost were m times the modelled one, volatility unchanged."""
    return (gross - m * cost) / vol if vol > 0 else math.nan


def validated_per_run(path: Path) -> dict[tuple[str, str], np.ndarray]:
    """(runs, multipliers): candidates with p <= 0.05 and a positive net Sharpe ratio."""
    count: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for r in csv.DictReader(path.open()):
        runs = count.setdefault((r["dataset"], r["arm"]), {})
        got = runs.setdefault(r["run"], np.zeros(len(MULTIPLIERS)))
        if r["formula_id"] and float(r["p_value"]) <= ALPHA:
            g, c, v = float(r["gross"]), float(r["cost"]), float(r["vol"])
            got += [net_sharpe(g, c, v, m) > 0 for m in MULTIPLIERS]
    return {k: np.array(list(v.values())) for k, v in count.items()}


def dev_share(rows: list[dict], m: float) -> float:
    """Share of trials with t >= 2 and a positive net Sharpe ratio at multiplier m."""
    ok = 0
    for r in rows:
        b = r["backtest"]
        sr = net_sharpe(b["ann_return_gross"], b["cost_drag_annual"], b["ann_vol"], m)
        t = t5(r)
        ok += math.isfinite(t) and t >= research.DEV_MIN_T and math.isfinite(sr) and sr > 0
    return ok / len(rows)


def num(x: float, d: int = 2) -> str:
    return f"${x:.{d}f}$" if x < 0 else f"{x:.{d}f}"


def summary_table(root: Path) -> tuple[str, dict]:
    head = (
        "Generator & Trials & Ranked & Mean & SD & 5th & Median & 95th & "
        "Net SR & Turnover & Cost \\\\"
    )
    lines = [
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        "\\toprule",
        " & & & \\multicolumn{5}{c}{Development IC $t$-statistic} & "
        "\\multicolumn{3}{c}{Medians across trials} \\\\",
        "\\cmidrule(lr){4-8}\\cmidrule(l){9-11}",
        head,
    ]
    stats: dict = {}
    for ds, title in DATASETS.items():
        lines += ["\\midrule", f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
        for arm, label in ARMS.items():
            rows = [r for d in replicate_dirs(root, ds, arm) for r in trials(d)]
            if not rows:
                continue
            t = np.array(ranked_t(rows))
            b = {
                k: np.array([r["backtest"][k] for r in rows], float)
                for k in ("sharpe_net", "turnover_daily", "cost_drag_annual")
            }
            med = {k: float(np.nanmedian(v)) for k, v in b.items()}
            q = np.percentile(t, [5, 50, 95])
            stats[f"{ds}/{arm}"] = {
                "trials": len(rows),
                "with_portfolio": int(t.size),
                "mean": float(t.mean()),
                "sd": float(t.std(ddof=1)),
                "p5_p50_p95": q.tolist(),
                **med,
            }
            lines.append(
                f"{label} & {len(rows):,} & {t.size:,} & "
                + " & ".join(
                    [
                        num(t.mean()),
                        num(t.std(ddof=1)),
                        *(num(x) for x in q),
                        num(med["sharpe_net"]),
                        f"{100 * med['turnover_daily']:.1f}\\%",
                        f"{100 * med['cost_drag_annual']:.1f}\\%",
                    ]
                )
                + " \\\\"
            )
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"]) + "\n", stats


def cost_table(root: Path, out: Path) -> tuple[str, dict]:
    cols = " & ".join(f"{m:g}" for m in MULTIPLIERS)
    lines = [
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{6}{c}{Trading costs as a multiple of the modelled cost} \\\\",
        "\\cmidrule(l){2-7}",
        f"Generator & {cols} \\\\",
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\emph{Panel A. Development trials that pass the gate (\\%)}} \\\\",
    ]
    stats: dict = {"dev": {}, "validated": {}}
    for ds, title in DATASETS.items():
        for arm, label in ARMS.items():
            rows = [r for d in replicate_dirs(root, ds, arm) for r in trials(d)]
            if not rows:
                continue
            share = [dev_share(rows, m) for m in MULTIPLIERS]
            stats["dev"][f"{ds}/{arm}"] = share
            lines.append(
                f"{title}: {label} & " + " & ".join(f"{100 * s:.1f}" for s in share) + " \\\\"
            )
    lines += [
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\emph{Panel B. Validated signals per search, "
        "confirmatory test}} \\\\",
    ]
    got = validated_per_run(out / CSV)
    for ds in ("perp", "crypto"):
        llm = got[ds, "llm-rerun"]
        for arm, label in GROUPS.items():
            v = got[ds, arm]
            stats["validated"][f"{ds}/{arm}"] = {"runs": len(v), "mean": v.mean(axis=0).tolist()}
            lines.append(
                f"{DATASETS[ds]}: {label} & "
                + " & ".join(f"{x:.2f}" for x in v.mean(axis=0))
                + " \\\\"
            )
        for arm in ("random-uniform", "random-own"):
            ci = [
                ttest_ind(llm[:, i], got[ds, arm][:, i], equal_var=False).confidence_interval(0.95)
                for i in range(len(MULTIPLIERS))
            ]
            d = llm.mean(axis=0) - got[ds, arm].mean(axis=0)
            stats["validated"][f"{ds}/llm minus {arm}"] = {
                "difference": d.tolist(),
                "ci95": [[float(c.low), float(c.high)] for c in ci],
            }
            name = "uniform" if arm == "random-uniform" else "field mix"
            lines.append(f"\\quad LLM minus {name} & " + " & ".join(num(x) for x in d) + " \\\\")
            lines.append(
                "\\quad 95\\% interval & "
                + " & ".join(f"[{num(c.low)}, {num(c.high)}]" for c in ci)
                + " \\\\"
            )
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"]) + "\n", stats


def decay(pairs: dict[str, list[tuple[float, float]]]) -> dict[str, object]:
    """Development and validation net Sharpe ratios of candidates, resampling whole runs."""
    every = [np.array(v).reshape(-1, 2) for v in pairs.values()]
    # A candidate that ranks too few assets in validation has no portfolio there.
    runs = [r[np.isfinite(r).all(axis=1)] for r in every]
    x = np.concatenate(runs)
    sums = np.array([r.sum(axis=0) for r in runs])
    rng = np.random.default_rng(57)
    boot = sums[rng.integers(0, len(runs), (10_000, len(runs)))].sum(axis=1)
    boot = boot[boot[:, 0] > 0]
    lo, hi = np.percentile(1 - boot[:, 1] / boot[:, 0], [2.5, 97.5])
    dev, val = x.mean(axis=0)
    return {
        "runs": len(runs),
        "candidates": len(x),
        "no_validation_portfolio": sum(map(len, every)) - len(x),
        "dev": float(dev),
        "validation": float(val),
        "share_positive": float((x[:, 1] > 0).mean()),
        "decay": float(1 - val / dev),
        "ci95": [float(lo), float(hi)],
    }


def decay_table(root: Path, out: Path) -> tuple[str, dict]:
    groups: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for r in csv.DictReader((out / CSV).open()):
        if r["formula_id"] and r["arm"] in GROUPS:
            key = f"{DATASETS[r['dataset']]}: {GROUPS[r['arm']]}"
            pair = (float(r["dev_net_sharpe"]), float(r["net_sharpe"]))
            groups.setdefault(key, {}).setdefault(r["run"], []).append(pair)
    stocks = groups.setdefault("US equities: all generators", {})
    for arm in ARMS:
        for d in replicate_dirs(root, "stocks", arm):
            if not (d / "validation.json").exists():
                continue
            dev = dev_sharpe(d)
            for r in json.loads((d / "validation.json").read_text()):
                pair = (dev[r["formula_id"]], float(r["backtest"]["sharpe_net"]))
                stocks.setdefault(d.name, []).append(pair)
    stats = {k: decay(v) for k, v in sorted(groups.items(), reverse=True)}
    lines = [
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Mean net Sharpe ratio} & & & \\\\",
        "\\cmidrule(lr){3-4}",
        "Candidates & Number & Development & Validation & Positive & Decay & 95\\% interval \\\\",
        "\\midrule",
    ]
    for k, v in stats.items():
        lo, hi = v["ci95"]
        lines.append(
            f"{k} & {v['candidates']:,} & {num(v['dev'])} & {num(v['validation'])} & "
            f"{100 * v['share_positive']:.0f}\\% & {100 * v['decay']:.0f}\\% & "
            f"[{100 * lo:.0f}\\%, {100 * hi:.0f}\\%] \\\\"
        )
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"]) + "\n", stats


def cutoff_table(out: Path) -> tuple[str, dict]:
    count: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    good: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    for r in csv.DictReader((out / CSV).open()):
        key = (r["dataset"], r["arm"])
        got = count.setdefault(key, {}).setdefault(r["run"], np.zeros(len(CUTOFFS)))
        if r["formula_id"] and float(r["net_sharpe"]) > 0:
            got += [float(r["p_value"]) <= a for a in CUTOFFS]
            if float(r["p_value"]) <= ALPHA:
                net = float(r["gross"]) - float(r["cost"])
                good.setdefault(key, []).append((net, float(r["vol"]), float(r["net_sharpe"])))
    lines = [
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{5}{c}{Signals per search, by validation cutoff} & "
        "\\multicolumn{3}{c}{Those validated at 0.05} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(l){7-9}",
        "Generator & "
        + " & ".join(f"{a:g}" for a in CUTOFFS)
        + " & Return & Volatility & Net SR \\\\",
    ]
    stats: dict = {}
    for ds in ("perp", "crypto"):
        lines += ["\\midrule", f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{DATASETS[ds]}}}}} \\\\"]
        v = {arm: np.array(list(count[ds, arm].values())) for arm in GROUPS}
        for arm, label in GROUPS.items():
            m = np.mean(good[ds, arm], axis=0)
            stats[f"{ds}/{arm}"] = {
                "mean": v[arm].mean(axis=0).tolist(),
                "validated": len(good[ds, arm]),
                "net_return": float(m[0]),
                "volatility": float(m[1]),
                "net_sharpe": float(m[2]),
            }
            lines.append(
                f"{label} & "
                + " & ".join(f"{x:.2f}" for x in v[arm].mean(axis=0))
                + f" & {100 * m[0]:.1f}\\% & {100 * m[1]:.1f}\\% & {num(m[2])} \\\\"
            )
        for arm, name in (("random-uniform", "uniform"), ("random-own", "field mix")):
            ci = [
                ttest_ind(v["llm-rerun"][:, i], v[arm][:, i], equal_var=False).confidence_interval(
                    0.95
                )
                for i in range(len(CUTOFFS))
            ]
            d = v["llm-rerun"].mean(axis=0) - v[arm].mean(axis=0)
            stats[f"{ds}/llm minus {arm}"] = {
                "difference": d.tolist(),
                "ci95": [[float(c.low), float(c.high)] for c in ci],
            }
            lines.append(f"\\quad LLM minus {name} & " + " & ".join(map(num, d)) + " & & & \\\\")
            lines.append(
                "\\quad 95\\% interval & "
                + " & ".join(f"[{num(c.low)}, {num(c.high)}]" for c in ci)
                + " & & & \\\\"
            )
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"]) + "\n", stats


def check(root: Path, out: Path, stats: dict) -> None:
    """Multiplier 1 must give the published pass rates and the published confirmatory means."""
    one = MULTIPLIERS.index(1.0)
    for key, share in stats["dev"].items():
        ds, arm = key.split("/")
        assert abs(share[one] - arm_stats(replicate_dirs(root, ds, arm))["rate"]) < 1e-12, key
    tests = json.loads((root / "confirm" / "confirm.json").read_text())["tests"]
    own = json.loads((root / "confirm" / "own.json").read_text())
    for ds in ("perp", "crypto"):
        t = tests[f"{ds}/random-uniform/validated"]
        v = stats["validated"]
        assert abs(v[f"{ds}/llm-rerun"]["mean"][one] - t["mean_llm"]) < 1e-12
        assert abs(v[f"{ds}/random-uniform"]["mean"][one] - t["mean_random"]) < 1e-12
        t = own[f"{ds}/random-own/validated"]
        assert abs(v[f"{ds}/random-own"]["mean"][one] - t["mean_random"]) < 1e-12
        lo, hi = v[f"{ds}/llm minus random-own"]["ci95"][one]
        assert abs(lo - t["ci95"][0]) + abs(hi - t["ci95"][1]) < 1e-9


def fig_costs(stats: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    style = {
        "llm-rerun": (BLUE, "o", "-", "Language model"),
        "random-own": (DARK_GREY, "D", "--", "Random, model's fields"),
        "random-uniform": (GREY, "^", "-", "Random, uniform fields"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for ax, ds in zip(axes, ("perp", "crypto"), strict=True):
        for arm, (color, marker, ls, label) in style.items():
            y = stats["validated"][f"{ds}/{arm}"]["mean"]
            ax.plot(MULTIPLIERS, y, color=color, marker=marker, ls=ls, ms=4, lw=1.4, label=label)
        ax.axvline(1, color=BLACK, lw=0.7, ls=":")
        ax.set_ylim(0, None)
        ax.set_title(DATASETS[ds], fontsize=9)
        ax.set_xlabel("Trading costs (multiple of the modelled cost)")
    axes[0].set_ylabel("Validated signals per search")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "fig_costs.pdf", metadata=NO_DATE)
    plt.close(fig)


def manifest(root: Path, out: Path) -> str:
    """SHA-256 of every logged input behind a figure, first 16 characters."""
    inputs = [
        d / "registry" / "trials.jsonl"
        for ds in DATASETS
        for arm in ARMS
        for d in replicate_dirs(root, ds, arm)
    ]
    inputs += [
        root / d / "holdout.json"
        for d in (
            "crypto-random-matched",
            "perp-llm-rerun",
            "perp-random-uniform",
            "perp-random-matched",
        )
    ]
    inputs += [root / "stocks-cutoff" / "cutoff_holdout.json", root / "confirm" / "confirm.json"]
    rows = [
        f"{hashlib.sha256(f.read_bytes()).hexdigest()[:16]}  runs/{f.relative_to(root)}"
        for f in inputs
    ]
    rows.append(
        f"{hashlib.sha256((out / CSV).read_bytes()).hexdigest()[:16]}  docs/paper/generated/{CSV}"
    )
    return "\n".join(rows) + "\n"


def build(root: Path, out: Path) -> None:
    table, summary = summary_table(root)
    (out / "tab_summary.tex").write_text(table)
    table, costs = cost_table(root, out)
    check(root, out, costs)
    (out / "tab_costs.tex").write_text(table)
    table, lost = decay_table(root, out)
    (out / "tab_decay.tex").write_text(table)
    table, cutoffs = cutoff_table(out)
    five = CUTOFFS.index(ALPHA)
    for ds in ("perp", "crypto"):
        for arm in GROUPS:
            published = costs["validated"][f"{ds}/{arm}"]["mean"][MULTIPLIERS.index(1.0)]
            assert abs(cutoffs[f"{ds}/{arm}"]["mean"][five] - published) < 1e-12
    (out / "tab_cutoffs.tex").write_text(table)
    (out / "paper_tables.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "costs": costs,
                "decay": lost,
                "cutoffs": cutoffs,
                "test_size": test_size(),
            },
            indent=1,
        )
    )
    fig_costs(costs, out)
    (out / "figure_code.txt").write_text(inspect.getsource(fig_capacity))
    (out / "inputs.sha256").write_text(manifest(root, out))


if __name__ == "__main__":
    {"extract": extract, "build": build}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
