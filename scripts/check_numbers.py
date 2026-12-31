"""Compare every typed table, and the numbers quoted in the text, with the logged results.

    python scripts/check_numbers.py <research-runs checkout>/runs docs/paper

A number passes if it equals the logged value rounded to the digits shown. The script reads logged
results only and stops with an error if any number differs.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def numbers(tex: str) -> list[str]:
    """Numbers as printed, after dropping commands whose arguments are not data."""
    tex = re.sub(r"\\(label|ref|cmidrule|multicolumn\{\d\})(\([lr]+\))?\{[^}]*\}", " ", tex)
    return [n.replace(",", "") for n in NUMBER.findall(tex.replace("$", "").replace("\\%", ""))]


def agrees(shown: str, value: float) -> bool:
    digits = len(shown.split(".")[1]) if "." in shown else 0
    return abs(float(shown) - value) <= 0.5 * 10**-digits + 1e-9


def row(paper: Path, table: str, start: str) -> list[str]:
    for line in (paper / "sections/floats" / table).read_text().splitlines():
        if line.startswith(start):
            return numbers(line[len(start) :])
    raise SystemExit(f"{table}: no row starts with {start!r}")


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def expected_rows(root: Path) -> list[tuple[str, str, list[float]]]:
    tests = load(root / "confirm/confirm.json")["tests"] | load(root / "confirm/own.json")
    out: list[tuple[str, str, list[float]]] = []
    first = [tests[f"{ds}/random-uniform/validated"] for ds in ("perp", "crypto")]
    llm = [x for t in first for x in (t["n_llm"], t["mean_llm"])]
    out.append(("tab-confirm.tex", "LLM (Nemotron Ultra)", llm))
    for label, arm in (
        ("Random, uniform fields", "random-uniform"),
        ("Random, pilot-matched", "random-matched"),
        ("Random, model's field mix$^{*}$", "random-own"),
    ):
        vals: list[float] = []
        for ds in ("perp", "crypto"):
            t = tests[f"{ds}/{arm}/validated"]
            vals += [t["n_random"], t["mean_random"], t["difference"], *t["ci95"]]
            vals.append(t["p_permutation"])
        out.append(("tab-confirm.tex", label, vals))

    combos = {
        "crypto-random-matched": ("Spot, random matched (3 signals)", "Spot, matched"),
        "perp-llm-rerun": ("Perpetual, LLM (1 signal)", "Perp., LLM"),
        "perp-random-uniform": ("Perpetual, random uniform (5 signals)", "Perp., uniform"),
        "perp-random-matched": ("Perpetual, random matched (3 signals)", "Perp., matched"),
    }
    again = load(root / "crypto-only/rescore.json")
    for d, (long, short) in combos.items():
        h, c = load(root / d / "holdout.json"), again[d]
        sr, a = h["backtest"]["sharpe_net"], h["factor_alpha"]
        vals = [h["ic"]["nw_t"], sr, h["deflated_sharpe"], 100 * a["annual_alpha"], a["alpha_t"]]
        out.append(("tab-holdout.tex", long, [*vals, h["capacity_net_sharpe"]["2e+07"]]))
        vals = [sr, c["backtest"]["sharpe_net"], a["alpha_t"], c["factor_alpha"]["alpha_t"]]
        out.append(("tab-cryptoonly.tex", short, vals))

    cut = load(root / "stocks-cutoff/cutoff_holdout.json")
    for key, label in (
        ("gemma4", "Gemma 4 (Jan 2025)"),
        ("nemotron", "Nemotron 3.5 (Sep 2025)"),
        ("random-uniform", "Random, uniform"),
        ("random-matched", "Random, pilot-matched"),
    ):
        w = [100 * cut["window_means"][key][k] for k in ("W1", "W3", "W4")]
        vals = [cut["formulas"][key], *w, cut["passers"][key]["W4"]]
        out.append(("tab-cutoff.tex", label, vals))
    for t, label in (
        (cut["primary"], "Primary $D$, W3 vs W4"),
        (cut["both_seen_w1"], "Placebo, W1 vs W4"),
        (cut["vs_random"]["gemma4"], "Gemma 4 vs random"),
        (cut["vs_random"]["nemotron"], "Nemotron vs random"),
        (cut["twfe"] | {"estimate": cut["twfe"]["beta_seen"]}, "Fixed effects, seen"),
    ):
        out.append(("tab-cutoff-tests.tex", label, [100 * t["estimate"], t["t"], t["p_one_sided"]]))

    nv = list(csv.DictReader((root / "nvidia-eval/nvidia_eval.csv").open()))
    counts = {
        "NVIDIA $t$-test alone": sum(float(r["nv_p_value"] or 1) <= 0.05 for r in nv),
        "NVIDIA acceptance rule": sum(r["nv_good"] == "True" for r in nv),
        "Our development gate": sum(r["pit_dev_pass"] == "True" for r in nv),
        "Survive our validation": sum(r["survives_validation"] == "True" for r in nv),
    }
    out += [("tab-nvidia.tex", k, [v, len(nv)]) for k, v in counts.items()]

    z = [norm.ppf(1 - 0.10 / m) + norm.ppf(0.8) for m in (1, 6, 25)]
    for years in (2, 5, 10, 30):
        out.append(("tab-power.tex", f"{years} &", [x / np.sqrt(years) for x in z]))
    return out


def quoted(root: Path, paper: Path) -> list[tuple[str, str, list[float]]]:
    """Sentences of the text, by file, with the logged values of the numbers in them."""
    tests = load(root / "confirm/confirm.json")["tests"] | load(root / "confirm/own.json")
    made = load(paper / "generated/paper_tables.json")
    uni, bh = tests["perp/random-uniform/validated"], tests["perp/random-uniform/bh_survivors"]
    own, bho = tests["perp/random-own/validated"], tests["perp/random-own/bh_survivors"]
    bhm = tests["perp/random-matched/bh_survivors"]
    cost = made["costs"]["validated"]
    du, do = cost["perp/llm minus random-uniform"], cost["perp/llm minus random-own"]
    cu = made["cutoffs"]
    size = made["test_size"]["0"]
    lost = made["decay"]
    deep = load(paper / "generated/formula_depth.json")
    model = lost["Crypto perpetual: LLM (Nemotron Ultra)"]
    rand = lost["Crypto perpetual: Random, uniform fields"]
    m, r = cu["perp/llm-rerun"], cu["perp/random-uniform"]
    dc = cu["perp/llm minus random-uniform"]["difference"]
    return [
        (
            "results",
            "2.60 validated signals on average and uniform random searches 1.57",
            [uni["mean_llm"], uni["mean_random"]],
        ),
        ("results", "The difference of 1.03 signals", [uni["difference"]]),
        ("results", "interval from 0.32 to 1.74", uni["ci95"]),
        ("results", "interval, from $-0.05$ to 1.13", own["ci90"]),
        ("results", "The remaining 0.54 is", [own["difference"]]),
        (
            "results",
            "2.75 survivors per search and uniform random search 2.05",
            [bh["mean_llm"], bh["mean_random"]],
        ),
        ("results", "interval $-0.08$ to 1.49", bh["ci95"]),
        ("results", "2.66 survivors ($p=0.81$)", [bho["mean_random"], bho["p_permutation"]]),
        ("results", "3.77, significantly", [bhm["mean_random"]]),
        ("results", "($p=0.013$)", [bhm["p_permutation"]]),
        (
            "results",
            "sends 8.45 candidates per search to validation and uniform random search sends 6.01",
            [tests["perp/random-uniform/candidates"][k] for k in ("mean_llm", "mean_random")],
        ),
        (
            "results",
            "26.1\\% a year after costs with a volatility of 32.4\\%",
            [100 * m["net_return"], 100 * m["volatility"]],
        ),
        (
            "results",
            "26.2\\% with a volatility of 33.2\\%",
            [100 * r["net_return"], 100 * r["volatility"]],
        ),
        ("results", "is 0.80 in both", [m["net_sharpe"]]),
        ("results", "is 0.80 in both", [r["net_sharpe"]]),
        (
            "results",
            "fall from 0.59 to $-0.36$, and 45\\%",
            [model["dev"], model["validation"], 100 * model["share_positive"]],
        ),
        ("introduction", "fall from 0.51 to $-0.34$", [rand["dev"], rand["validation"]]),
        (
            "introduction",
            "from 1.03 signals per search at a validation cutoff of 0.05 to 0.43 at",
            [dc[1], 0.05, dc[3]],
        ),
        ("introduction", "it is 0.70 and", [bh["difference"]]),
        ("robustness", "finds 1.46 more", [du["difference"][0]]),
        ("robustness", "from $-0.11$ to 0.93", du["ci95"][5]),
        ("robustness", "from 0.86 to 0.11", [do["difference"][0], do["difference"][5]]),
        ("robustness", "is 0.65 at a cutoff of 0.025", [dc[2], 0.025]),
        ("robustness", "and 0.43 at 0.01 and 0.31 at 0.005", [dc[3], 0.01, dc[4], 0.005]),
        (
            "method",
            "71\\% of its formulas nest more than three operators, against 17\\%",
            [100 * deep["llm-rerun"], 100 * deep["random-uniform"]],
        ),
        (
            "method",
            "rejects 6.7\\% of the time, a 2.5\\% test 3.9\\%, and a 1\\% test 1.9\\%",
            [100 * size[1], 2.5, 100 * size[2], 1, 100 * size[3]],
        ),
    ]


def main(root: Path, paper: Path) -> None:
    bad, checked = [], 0
    for table, start, values in expected_rows(root):
        shown = row(paper, table, start)
        checked += len(values)
        if len(shown) != len(values) or not all(map(agrees, shown, values)):
            bad.append(f"{table} / {start}: shows {shown}, logs give {values}")
    for name, sentence, values in quoted(root, paper):
        text = " ".join((paper / f"sections/{name}.tex").read_text().split())
        shown = numbers(sentence)
        checked += len(values)
        if sentence not in text:
            bad.append(f"{name}.tex no longer says {sentence!r}")
        elif len(shown) != len(values) or not all(map(agrees, shown, values)):
            bad.append(f"{name}.tex / {sentence}: logs give {values}")
    if bad:
        raise SystemExit("\n".join(bad))
    print(f"{checked} numbers agree with the logs")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
