# Decision log

| # | Decision | Why | Alternative rejected |
| --- | --- | --- | --- |
| 1 | The model writes formulas in a small expression language, never Python | Removes code execution and look-ahead by construction, instead of trying to detect them | Sandboxing `exec` (still leaks through `shift(-k)`, still runs untrusted code) |
| 2 | Data from drift's point-in-time CRSP extracts | Survivorship-free, with delisting returns; already extracted under the WRDS license | Yahoo current S&P 500 (survivorship bias), building a second WRDS pipeline |
| 3 | The model sees only rounded dev aggregates, checked by `assert_prompt_safe` | WRDS forbids loading its data into AI tools; validation and holdout stay unseen by the search | Sending sample rows for "context" |
| 4 | Signal at the close of t trades at the close of t+1 | Real execution delay; a signal using day t+1 information scores zero (tested) | Same-close execution |
| 5 | HAC lag = max(3 × horizon, Newey–West rule) | Bartlett weights shrink overlap autocovariances; horizon − 1 lags gave 11.5% size at 5% in CI, 3× brings it near nominal | Lag = horizon − 1 |
| 6 | Dev gate: HAC t ≥ 2 and positive net Sharpe | Cheap filter; the real control is FDR on validation | Accepting by \|IC\| (upstream), which lets the sign be chosen after looking |
| 7 | Validation FDR family = every validation test ever logged | Re-running validation after more discovery cannot launder a lucky draw | Per-batch BH |
| 8 | Holdout seal via exclusive file creation, storing the combination hash | Opens once across processes and runs; the tested signal is on record | A flag in memory or config |
| 9 | Universe: top 1,000 by prior-day market cap, price ≥ $5, 60 days of history | Liquid enough for spread estimates to mean something; decided with t − 1 data | All CRSP common stocks (microcaps dominate equal-weight results) |
| 10 | Costs: half-spread (Corwin–Schultz / Abdi–Ranaldo) + square-root impact + SEC fee at $50M AUM, plus a capacity curve | Same model as drift; capacity is what a desk asks first | Gross-only results |
| 11 | Constants limited to 4 decimals; formulas ≤ 40 nodes, depth ≤ 8 | Tuned constants and deep trees are the main overfitting channels | Unlimited formulas |
| 12 | Combination weights ∝ validation HAC t of survivors, frozen before the holdout | Simple, low-variance, no extra fitting on the holdout | Fitting a model on validation and holdout together |
