# Summer Provost's Undergraduate Research Fellowship: proposal

**Title:** Do AI agents discover real trading signals? A pre-registered audit of LLM-driven alpha mining
**Applicant:** [name, class year, major]
**Faculty mentor:** [name, department]
**Duration:** 8 weeks: 7 weeks of research and 1 week of write-up, summer 2027

## Summary (247 words)

Technology companies now ship AI agents that "discover" stock-trading signals. NVIDIA's open-source Quantitative Signal Discovery Agent is one: a large language model (LLM) writes a formula, software backtests it, and the agent keeps the best performer. Running hundreds of trials on the same historical data is the textbook recipe for false discoveries.

Since December 2026 I have built *sieve*, an open-source harness that runs this agent under professional quantitative-research standards:

- data that includes bankrupt and delisted companies;
- trading costs on every trade;
- a correction for every test ever run;
- a final test period locked in code until the end.

Across 643 agent-written signals in cryptocurrency and U.S. stocks, 6 passed the in-sample test and 0 survived on unseen data.

In 8 weeks this summer I will answer three questions with pre-specified tests:

1. Does the LLM beat a random formula generator given the same 460-trial budget?
2. Do the results hold on 60 years of U.S. stock data (CRSP, 1963–2025) instead of 7?
3. Does any surviving signal earn a positive return after costs on the sealed 2021–2025 holdout?

Deliverables:

- an arXiv preprint;
- a submission to the FinNLP workshop at ACL 2027 (due April 23, 2027) or ACM ICAIF 2027;
- the public harness with every trial logged;
- a URCC Symposium talk.

## Background and significance

**The problem.** Harvey, Liu and Zhu (2016) showed that most published stock-return "factors" fail a correction for the number of ideas tried. Hou, Xue and Zhang (2020) found that 65% of 452 anomalies fail to replicate. Bailey and López de Prado (2014) proved that the best of N backtests is biased upward and gave the deflated Sharpe ratio to correct it. An automated agent raises N from dozens to thousands.

**Seven flaws in the existing agent.** My audit of NVIDIA's code found:

1. It trades only today's S&P 500, so failed companies are missing (survivorship bias).
2. It selects the best signal on the same data that scores it.
3. Its t-statistics ignore overlapping returns, which overstates significance by about √5.
4. It charges no trading costs.
5. It applies no multiple-testing correction.
6. It executes model-written Python directly.
7. Two of its operators read future data.

**What sieve changes.**

- The LLM writes formulas in a 33-operator language that sieve parses itself; no model output is executed.
- Every operator passes a test proving it uses only past data.
- Signals are scored on a development period. Those with a Newey–West t ≥ 2.0 and a positive Sharpe after costs are tested once on a validation period, with a Benjamini–Hochberg false-discovery rate of 10% across every validation test ever run.
- The holdout can be opened exactly once; a second attempt raises an error.
- The model sees only rounded development-period statistics.
- All 643 trials and 21 dated methodology decisions are public.

**Results to date.**

| Market | Signals tested | Passed development | Survived validation |
|---|---:|---:|---:|
| Crypto spot (713 coins) | 109 | 0 | — |
| Crypto perpetual futures (930 contracts) | 74 | 0 | — |
| U.S. stocks (1,000 largest, 2017–2023) | 460 | 6 | 0 |

Four findings so far:

1. **Spread estimates.** The Corwin–Schultz and Abdi–Ranaldo estimators put Apple's 2019 bid-ask spread at 40 basis points, against roughly 1 quoted. They measure volatility, and they overstate large-company trading costs about 40-fold.
2. **Costs.** Post-earnings drift (development t = 2.17) and short-sale volume (t = 2.47) predict returns, yet lose money after costs: Sharpe −0.57 and −3.51.
3. **Regime shift.** The value factor returned −8.5% a year in 2017–21, +27% in 2022 and −11% in 2023. Every candidate's development edge reversed in validation.
4. **Power.** A two-year validation window can confirm only signals with a Sharpe ratio above about 1.5. A real but modest factor (Sharpe 0.5) cannot pass it, which is why Aim 2 needs decades of data.

## Aims and success criteria

**Aim 1: LLM against random generators (weeks 1–3).**
The LLM and two random generators each get 460 trials on identical data. One generator draws data fields uniformly. The other draws fields at the LLM's own frequencies, which isolates the model's skill at combining inputs from its choice of inputs.

- *Measures:* development pass rate with Wilson 95% intervals, median and 90th-percentile t-statistic, and the best deflated Sharpe ratio.
- *Conclusion rule:* the LLM is better only if its pass-rate interval lies entirely above both baselines' intervals.

**Aim 2: 60 years of data (weeks 1–5).**
Rebuild the stock panel from CRSP through Brandeis's WRDS subscription. Splits: development 1963–1999, validation 2000–2014, holdout 2015–2025.

- *Panel check:* momentum, value and profitability must reproduce their published signs with t > 2 on development data before any agent run.
- *Power target:* the 15-year validation window can detect a Sharpe ratio of 0.6 at 80% power.
- *Runs:* the agent and both baselines, 460 trials each.

**Aim 3: Holdout and ablations (weeks 5–7).**

- Week 5: freeze the design in the dated decision log, then run two ablations. One turns off the duplicate filter; the other uses the smaller Nemotron model in place of the larger one.
- Week 6: open the holdout exactly once.
- Week 7: robustness checks:
  - costs ×0.5 and ×2;
  - universe of 500 and 2,000 stocks;
  - each decade separately.
- *Reporting:* every holdout result is reported, positive or negative.

## Methods

- **Data:**
  - Binance public market data;
  - Alpaca daily stock bars;
  - SEC financial statements (usable the day after filing);
  - FINRA daily short-sale volume;
  - Ken French factor returns;
  - CRSP via WRDS.
  WRDS data never reaches the AI model, per WRDS terms of use.
- **Statistics:**
  - daily rank information coefficient at 1, 5 and 21 days with Newey–West standard errors;
  - top-minus-bottom-decile long-short portfolio, net of a liquidity-scaled spread, square-root market impact, SEC fees and 1%-a-year short-borrow cost;
  - capacity at $1M to $200M;
  - Fama–French five-factor and momentum alpha;
  - Benjamini–Hochberg at q = 0.10;
  - deflated Sharpe ratio.
- **Compute:** GitHub Actions and NVIDIA's free Nemotron API, at a cost of $0. Each run records its commit and configuration and can be reproduced from them.
- **Pre-registration:** Aims 1–3, their measures and their decision rules are fixed in the decision log before the runs. The two mid-project changes (cost model, duplicate filter) are disclosed, with trial counts before and after each.

## Timeline

| Week | Work | Done when |
|---|---|---|
| 1 | Build the CRSP panel; start the Aim 1 runs on the existing data | Panel built; 3 × 460 trials logged |
| 2 | Check the CRSP panel against published anomalies | 3 anomalies reproduce with t > 2 |
| 3 | Aim 1 analysis | Pass-rate table and intervals |
| 4 | Aim 2 agent and baseline runs | 3 × 460 long-sample trials logged |
| 5 | Aim 2 validation; freeze the design; Aim 3 ablations | Decision log entry signed off by mentor |
| 6 | Open the holdout once | Holdout report generated |
| 7 | Robustness checks; figures | 6 robustness tables |
| 8 | Write the paper; mentor review; submit | arXiv ID; workshop submission; URCC slides |

## Deliverables

1. An 8-page paper: posted to arXiv (q-fin.ST, cross-listed to cs.LG) and submitted to FinNLP @ ACL 2027 or ACM ICAIF 2027.
2. The open-source harness (Apache-2.0) with documentation, every trial log and the decision log.
3. A talk at the Brandeis URCC Symposium.

## Applicant preparation

[Two or three concrete sentences: statistics, econometrics and machine-learning courses with grades; the programming languages used; sieve built since December 2026: 643 logged trials across 3 markets and 21 recorded design decisions.]

## Mentoring plan (separate document)

- 30-minute weekly meeting with [mentor] to review results against the timeline above.
- The mentor signs off on the frozen design in week 5, before the holdout opens.
- The mentor reviews the paper draft in week 8.
- The mentor serves as arXiv endorser. WRDS access goes through the university subscription under its terms of use.
