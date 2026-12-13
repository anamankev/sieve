## NVIDIA's evaluation versus sieve's, on the same formulas

Run dirs: stocks, stocks-llm-rerun, stocks-random-matched, stocks-random-uniform. 280 unique logged dev formulas parse on the sp500yf fields (1488 more use fields Yahoo bars cannot supply and are excluded). sp500yf panel: 379 tickers, 2012-01-03 to 2025-12-31.

| Evaluation | Formulas passing |
|---|---|
| NVIDIA discovery: |mean rank IC| >= 0.02 and p <= 0.05, 5-day forward return, sp500yf 2012-2025 in-sample, no costs | 0 / 280 = 0.0% (95% CI 0.0-1.4%) |
| sieve dev gate (HAC t >= 2.0, net Sharpe > 0) on sp500yf, dev dates | 0 / 280 = 0.0% (95% CI 0.0-1.4%) |
| sieve dev gate on the point-in-time stocks universe (as logged) | 18 / 280 = 6.4% (95% CI 4.1-9.9%) |
| survive sieve validation (FDR on unseen dates), of all formulas | 0 / 280 = 0.0% (95% CI 0.0-1.4%) |

Validation was run on 1 of the 280 formulas (only dev-gate candidates reach it); 0 of those survive. 0 of the 0 NVIDIA discoveries fail sieve's dev gate on the point-in-time universe.

Caveat: the formulas were proposed by an agent that saw point-in-time dev feedback, so they are not a sample of what NVIDIA's own loop would propose. The comparison measures how the two evaluations judge the same formulas.
