"""Data check: score well-documented anomalies on the dev period and print a Markdown table.

If a panel is built correctly these show their textbook signs (e.g. one-week reversal and
low volatility have positive IC in US large caps). They are a check on the data, not
candidates: they are not logged as trials and never reach validation or the holdout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sieve import dsl, panel, research
from sieve.registry import Period, Splits

KNOWN = {
    "one-week reversal (Jegadeesh 1990)": "-TS_Return(close, 5)",
    "one-month reversal": "-TS_Return(close, 21)",
    "12-1 momentum (Jegadeesh-Titman 1993)": "Delay(TS_Return(close, 231), 21)",
    "low volatility (Ang et al. 2006)": "-TS_Std(returns, 60)",
    "illiquidity (Amihud 2002)": "TS_Mean(Abs(returns) / dollar_volume, 60)",
    "max daily return (Bali et al. 2011)": "-TS_Max(returns, 21)",
    "value (Fama-French 1992)": "book_to_market",
    "gross profitability (Novy-Marx 2013)": "gross_profitability",
    "investment (Cooper et al. 2008)": "-asset_growth",
    "accruals (Sloan 1996)": "-accruals",
    "post-earnings drift, SUE (Bernard-Thomas 1989)": "sue",
    "high short volume, lower returns (Diether-Lee-Werner 2009)": "-short_volume_ratio",
    "size (Banz 1981)": "-Log(mktcap)",
}
SPLITS = {"stocks": Splits.stocks, "crypto": Splits.crypto, "perp": Splits.perp}


def main(run_dir: Path) -> None:
    cache = Path(json.loads((run_dir / "config.json").read_text())["panel_cache"])
    dev = panel.load(cache).window(Period.DEV, SPLITS[run_dir.name]())
    uni = dev.scored_mask().sum(axis=1)
    print(f"## Known anomalies, {run_dir.name} dev period (data check, not trials)\n")
    print(f"Scored names per day: median {int(sorted(uni)[len(uni) // 2])}, max {int(uni.max())}\n")
    print("| anomaly | formula | mean IC 5d | HAC t | gross SR | net SR |")
    print("|---|---|---:|---:|---:|---:|")
    for name, f in KNOWN.items():
        try:
            node = dsl.parse(f, dev.available_fields)
        except dsl.FormulaError:
            continue  # field not in this dataset
        s, _ = research.score(node, dev, Period.DEV)
        ic, b = s.ic[research.PRIMARY_HORIZON], s.backtest
        print(
            f"| {name} | `{f}` | {ic.mean_ic:.4f} | {ic.nw_t:.2f} | "
            f"{b.sharpe_gross:.2f} | {b.sharpe_net:.2f} |"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
