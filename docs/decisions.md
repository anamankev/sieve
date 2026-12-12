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
| 13 | Second dataset: Binance public daily klines (all USDT pairs, delisted included) | Free, survivorship-free, no AI-tool restriction; runs the same harness while WRDS access is pending | CoinGecko top lists (survivors only) |
| 14 | Crypto universe: top 100 by trailing 30-day dollar volume through t − 1, ≥ 90 days listed; stablecoins, fiat and leveraged tokens excluded | Tradable names only; pegged assets carry no risk premium | Market-cap ranks (needs supply data that is not point-in-time) |
| 15 | Crypto costs: fixed 5 bp half-spread + 10 bp taker fee + square-root impact at $1M AUM, 10%/yr financing on shorts | Range-based spread estimators read BTC at ~70 bp on 24/7 markets (true spread < 1 bp), so they measure volatility, not spread | The equity spread estimators (would reject everything for the wrong reason) |
| 16 | Crypto splits: dev 2018-01 → 2022-06, validation 2022-08 → 2024-06, holdout 2024-08 → 2026-11, 31-day embargoes | Holdout covers the most recent regime; dev spans the 2018 and 2021–22 cycles | Random splits (leak regime information) |
| 17 | US equity costs: half-spread 5 bp at $100M ADV scaled by 1/√ADV, clipped to [1, 25] bp, plus square-root impact and SEC fee | Measured 2019 range-based estimates of 30–40 bp for AAPL, MSFT, JPM and XOM, whose quoted spreads are about 1 bp: the estimators measure volatility. The change was made after seeing dev results, so every earlier trial stays in the multiple-testing family | Keep the estimators (charges liquid stocks 10–40× their spread) |
| 18 | Stock universe from free data: Alpaca bars for every 1–4 letter ticker plus listed names; members must be SEC 10-K/10-Q filers (no ETFs, funds, SPACs); fundamentals usable the day after filing | Keeps delisted names in while WRDS is pending; filing tickers link renamed and dead companies | Alpaca's asset list only (drops SIVB, TWTR and other delisted names) |
