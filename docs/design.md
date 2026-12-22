# sieve: design

This is the original design for a CRSP panel, written before WRDS access was available. The reported results use free data instead (Alpaca, SEC and FINRA for US stocks; Binance for crypto), with their own universes, cost models and splits. Decisions 13 to 20 in [decisions.md](decisions.md) record those changes and take precedence over the text below.

sieve is an LLM agent that proposes cross-sectional equity signals, paired with a research harness that decides which ones are real. The agent loop comes from NVIDIA's Quantitative Signal Discovery Agent (Apache-2.0). The data comes from drift's point-in-time CRSP extracts.

Goal: find signals that are profitable net of costs on data the search never saw, and report the evidence so a quant researcher can audit it.

## What the upstream blueprint gets wrong

| Problem | Effect | sieve fix |
| --- | --- | --- |
| Universe is today's S&P 500 constituents from Yahoo | Survivorship bias inflates every long-biased signal | CRSP, including delisted names and delisting returns; universe rebuilt each day from data known the day before |
| Best signal picked by \|IC\| on the same data that scores it | Selection bias; the sign is flipped after looking | Sign fixed in the formula; dev, validation and holdout periods separated by an embargo |
| t-stat on daily ICs of overlapping 5-day returns | Serial correlation overstates significance about √5 times | Newey–West HAC t-stat with lag ≥ horizon |
| No transaction costs or turnover | High-turnover noise looks like alpha | Long-short backtest charging spread (Corwin–Schultz / Abdi–Ranaldo, from drift), square-root impact and SEC fee |
| No multiple-testing control | The loop mines until something passes p<0.05 | Every trial is logged; Benjamini–Hochberg FDR, deflated Sharpe ratio over the trial count, and a stationary-bootstrap reality check |
| LLM writes Python that is run with `exec` in-process | Arbitrary code execution, and look-ahead through `shift(-k)` | The LLM writes a formula in a small expression language; sieve parses it and evaluates its own causal operators. No model output is executed |
| `FillNa_Backward` (bfill) and `Delay` with a negative lag | Look-ahead leaks inside the operator library | Every operator passes a truncation test: the value on day t is unchanged when data after t is removed |

## Pipeline

1. **Panel** (`sieve.panel`): wide float arrays (days × securities) built from drift's `data/raw/crsp_daily/*.parquet`. Prices are split-adjusted through a total-return index, and volume becomes split-invariant turnover. Fields: `open high low close ret volume turnover mktcap dollar_volume spread vol`.
2. **Universe**: for each day t, the top `N` stocks by market cap at the close of t−1 with price ≥ $5 and 60 days of history. Built from information before t only.
3. **Formula** (`sieve.dsl`, `sieve.ops`): parse → validate (known operators, arity, window bounds 1–252, depth ≤ 8, node count ≤ 40) → evaluate. Every operator is causal by construction.
4. **Score on dev** (`sieve.metrics`, `sieve.backtest`): rank IC at 1/5/21 days, Newey–West t, IC decay, turnover, and the long-short top-minus-bottom-decile net Sharpe after costs. Signal at the close of t trades at the close of t+1.
5. **Novelty gate**: reject when |corr| with an already accepted signal exceeds 0.7.
6. **Validation** (`sieve.stats`): candidates that pass dev are scored once on validation. Benjamini–Hochberg at q = 0.10 across all validation tests, plus the deflated Sharpe ratio with N = total trials.
7. **Combine**: survivors are rank-averaged with weights fitted on validation, then turned into a cost-aware long-short portfolio.
8. **Holdout**: one shot, enforced by the registry. A second opening raises an error.
9. **Forward test**: the combined signal trades a paper account nightly through drift's broker adapter.

## Data boundary

WRDS forbids loading its data into AI tools. The LLM receives only the operator list, field names, its own past formulas and rounded aggregate **dev-period** metrics. Validation and holdout metrics never reach the model, which keeps those periods clean. A test asserts that every prompt is free of numeric arrays and of anything beyond those aggregates.

## Splits (default, aligned with drift so one sealed holdout covers both projects)

| Period | Dates | Use |
| --- | --- | --- |
| Dev | 1990-01-01 → 2014-12-31 | Agent search and feedback |
| Validation | 2015-02-01 → 2020-12-31 | Confirmation, FDR, combination weights |
| Holdout | 2021-02-01 → 2025-12-31 | One-shot final test |

A one-month embargo between periods stops overlapping forward returns from bleeding across a boundary.

## Acceptance tests

- Each operator passes the truncation test on random panels (hypothesis).
- A planted signal with IC 0.03 is recovered with t > 3. Its costless Sharpe matches the analytic value within tolerance.
- On 1,000 pure-noise signals, BH at q = 0.10 accepts no more than 10% false discoveries on average, and the deflated Sharpe rejects the best noise signal.
- Newey–West t on overlapping-horizon IC from noise has the right size: it rejects at 5% about 5% of the time, while the naive t rejects much more often.
- Opening the holdout a second time raises.
- No prompt contains a number taken from validation or holdout, or any data row.
