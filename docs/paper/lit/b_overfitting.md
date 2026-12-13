# Lit notes B: overfitting, replication, costs, spreads (2026-12-13; full text only for McLean-Pontiff and Ardia et al.)

- **Bailey & López de Prado 2014 (DSR):** deflates the Sharpe ratio for selection over many trials and for non-normal returns. Our methods section.
- **Harvey, Liu & Zhu 2016:**
  - Finding: a new factor should clear t > 3.0, and most claimed findings are likely false. Don't cite "316 factors"; no source was found for it.
  - Use: FDR motivation, and power (a 3.0 hurdle in a two-year window).
- **Hou, Xue & Zhang 2020:** of 452 anomalies, 65% fail |t| ≥ 1.96, and 82% fail at t ≥ 2.78. Supports our weak textbook anomalies.
- **Chen & Zimmermann 2022:** about 98% of the 161 clearly significant predictors replicate (slope 0.88). Anomalies are real in t; the gap is costs and multiple testing.
- **Jensen, Kelly & Pedersen 2023:** most factors replicate across 93 countries. A counterweight: our null concerns LLM candidates, not factors in general.
- **McLean & Pontiff 2016:** returns are 26% lower out of sample and 58% lower after publication. Decay is larger for higher in-sample returns. Use: decay, and the sealed-holdout design.
- **Novy-Marx & Velikov 2016:** few anomalies with turnover above 50% a month survive costs. Supports "significant by IC, not tradable", e.g. the short-volume ratio.
- **Ardia, Guidotti & Kroencke 2024:**
  - Finding: tested against TAQ from 1993 to 2021, daily OHLC spread estimators correlate only 56% with true spreads when spreads are small relative to volatility.
  - Caveat: 40bp for AAPL is our own measurement, not theirs.
- **Jahan-Parvar & Zikes 2023:** low-frequency spread measures are biased upward by volatility when spreads are small. This explains our 40bp-versus-1bp reading.
- **Harvey, Sancetta & Zhao 2026 (NBER 34898):** t ≥ 3.0 and local FDR. Supports the FDR discussion.
- **Abdi & Ranaldo 2017:** estimator that is most accurate for less liquid stocks. This is why it fails for mega-caps.
- **Optional contrast:** Huang & Fan 2026 (arXiv:2603.14288) report LLM-agent Sharpe 3.11 without a formal multiple-testing correction (abstract only).

Gaps:
- No paper gives a minimum detectable Sharpe for short windows. Our power result is our own derivation.
- Probability of backtest overfitting (PBO) was not read.
