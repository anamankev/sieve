# Paper outline (working draft)

**Working title:** Most LLM-discovered alphas are false discoveries: an audit harness for agentic signal mining

**Targets:** arXiv preprint (q-fin.ST, cross-list cs.LG; category pending check), a conference presentation, and the Brandeis Provost Summer Grant.

**Claim:** when an LLM agent searches for formulaic trading signals, ordinary in-sample evaluation reports discoveries. A harness with point-in-time data, realistic costs, multiple-testing control and sealed out-of-sample periods rejects all of them so far. We measure why: costs, tails, regime shifts and test power.

## Deadlines (checked 2026-12-12; confirm on the source pages)
- Summer Provost's Undergraduate Research Fellowship, $5,000. Opens January 2027 and is due March 11, 2027 at 5 PM ET. Needs a faculty mentor and letter, a proposal of at most 2,000 words (250-word summary, aims, methods, timeline, significance), a mentoring plan, a transcript and a one-page résumé.
- arXiv q-fin.ST, cross-listed to cs.LG: a first submission needs an endorser (the faculty advisor), and generative-AI use must be disclosed.
- FinNLP @ ACL 2027 (agentic financial AI): due April 23, 2027; 8-page long or 4-page short paper, with a non-archival option. ICAIF 2027: CFP not out yet (2026 deadline was August 9). Brandeis conference presentation funding: up to $300.

## 1. Introduction
- Agentic alpha mining is being promoted widely: NVIDIA's blueprint, Alpha-GPT, AlphaAgent, R&D-Agent(Q), and Alpha Jungle MCTS. Most of these evaluations repeat classic overfitting errors.
- Two concurrent audits reach the same null on LLM strategies [gencay2026survives; zhang2026hardtofool]. A null alone is therefore not our contribution. What sieve adds:
  1. **Random-generator ablation.** At equal trial budgets, a grammar-random generator clears the in-sample gate as often as the LLM or more often (LLM 1.5%, random 6.5–10.2%). 59% of the LLM's proposals are near-duplicates, against 25–27% for random. No prior alpha-mining paper compares against random search.
  2. **Line-by-line reproduction of a public agent's evaluator.** NVIDIA's test calls 71% of the same formulas significant, nearly half of them random ones.
  3. **Three asset classes** (US stocks, crypto spot, crypto perps with funding). No prior LLM alpha paper covers crypto.
  4. **Measurement findings:**
     - range-based spread estimators inflate large-cap costs by about 40×;
     - the minimum detectable Sharpe of a two-year validation window;
     - the 2022–23 factor whipsaw.
  5. **Open, auditable harness.** It covers the design areas the surveyed papers leave out: point-in-time universes, every trial logged, BH-FDR and the deflated Sharpe ratio, and a sealed holdout.

## 2. Related work (full notes and verification status in `lit/`; BibTeX in `references.bib`)
**LLM and agent alpha mining:**
- LLM papers: Alpha-GPT [wang2023alphagpt]; QuantAgent [wang2024quantagent]; AlphaAgent [tang2025alphaagent]; R&D-Agent(Q) [li2025rdagentq]; Alpha Jungle [shi2025alphajungle]; FAMA [li2024fama].
- RL and GP search: AlphaGen [yu2023alphagen]; AlphaForge [shi2025alphaforge]; AutoAlpha [zhang2020autoalpha].
- The formula grammar descends from 101 Formulaic Alphas [kakushadze2016101].
- None of the nine reports point-in-time or survivorship-free data, BH-FDR, the deflated Sharpe ratio, or a random baseline. Six have a dated holdout, and four model costs.
- Several (AlphaAgent, Alpha Jungle, FAMA, AutoAlpha) add diversity mechanisms against homogeneous formulas, the failure we measure directly. That homogeneity is consistent with open-ended LLM homogeneity in general [jiang2025hivemind].

**Concurrent audits:**
- Gençay (2026): leakage-safe, search-aware evaluation of LLM strategy discovery. Every LLM strategy is rejected, and a leaky oracle passes the DSR and PBO tests.
- Zhang (2026): a bounded loop where the LLM only proposes declarative JSON, with a one-shot holdout. A survivor with Sharpe near 3 falls to 0.26 on the holdout.
- These are closest to sieve. Our ablation and the reproduction of a public agent's evaluator are complementary to them.

**LLM trading benchmarks and look-ahead:**
- Out-of-sample and live benchmarks find LLM agents rarely beat simple baselines [chen2025stockbench; yu2025livetradebench; li2026finsaber].
- Look-ahead and memorization contaminate in-sample LLM forecasts, and prompting cannot remove them [glasserman2023lookahead; sarkar2025lookahead; gao2025detecting]. This motivates sieve's design: the prompt carries only aggregates and no dated entities.

**Multiple testing and replication:**
- Factor discovery needs hurdles near t = 3 [harvey2016cross; harvey2026threshold] and selection-aware Sharpe ratios [baileylopezdeprado2014dsr].
- Replication results differ:
  - many anomalies fail under realistic construction [hou2020replicating];
  - most replicate in t-stat [chenzimmermann2022open; jensen2023replication];
  - returns decay out of sample and after publication [mclean2016does].

**Costs and spreads:**
- High-turnover anomalies rarely survive costs [novymarx2016taxonomy].
- Daily-range spread estimators [abdi2017simple] are biased upward by volatility when true spreads are small [jahanparvar2023low; ardia2024efficient]. This is the mechanism behind our large-cap cost finding.

## 3. Harness (see `docs/design.md`)
- DSL: parsed, never executed, causal operators, truncation-tested.
- Point-in-time universes: they include delisted names, and SEC filings are usable the day after they are filed.
- Statistics: Newey-West HAC t on overlapping IC; costs are half-spread plus square-root impact plus fees plus short fees; Benjamini-Hochberg FDR over the cumulative validation family; deflated Sharpe ratio; a holdout sealed by the file system.
- Leakage boundary: the LLM sees only rounded dev aggregates (asserted in tests).
- Novelty control: duplicates at |ρ| ≥ 0.9 are rejected and still logged (decision 19).

## 4. Data

| Dataset | Source | Universe | Dev / Validation / Holdout |
|---|---|---|---|
| crypto spot | Binance public klines, 713 coins including delisted | top 100 by 30-day dollar volume | 2018–22H1 / 2022H2–24H1 / 2024H2–26 |
| crypto perp | Binance USDT-M, 930 contracts, funding included | same | 2020Q4–23H1 / 2023H2–24 / 2025–26 |
| US stocks | Alpaca SIP bars; SEC FSDS; FINRA Reg SHO | top 1,000 filers by dollar volume, price ≥ $5 | 2017–21 / 2022–23 / 2024–26 |
| US stocks (planned) | CRSP via WRDS, 1963– | — | decades-long splits |

## 5. Results so far (dev and validation only; holdout sealed)

| Dataset | Dev trials | Passed dev gate | Survived validation |
|---|---:|---:|---:|
| crypto spot | 109 | 0 | — |
| crypto perp | 74 | 0 | — |
| US stocks | 460 | 6 | 0 |

Findings:
1. **Range-based spread estimators measure volatility, not spread.** In 2019, Corwin-Schultz/Abdi-Ranaldo read about 40bp for AAPL against roughly 1bp quoted. This inflated large-cap costs about 40×. We replaced them with a liquidity-scaled half-spread (decision 17). That decision was made after seeing dev results, so we disclose it.
2. **In crypto, tails make IC and P&L disagree.** Small coins: net Sharpe 1.1 with IC t −0.4. Low volatility: IC t +7.5 with net Sharpe −0.4.
3. **Textbook anomalies are real in IC but not tradable after costs** (US stocks, dev):

   | Anomaly | IC t | Gross Sharpe | Net Sharpe |
   |---|---:|---:|---:|
   | gross profitability | 2.32 | 0.50 | 0.27 |
   | SUE | 2.17 | −0.17 | −0.57 |
   | short-volume ratio | 2.47 | 0.70 | −3.51 |

4. **The agent mode-collapses.** It kept proposing variants of value + profitability − accruals until the novelty control was added.
5. **2022–23 is a regime break.** Ken French daily factors:

   | Factor | 2017–21 | 2022 | 2023 |
   |---|---|---|---|
   | HML | −8.5%/yr | +27% | −11% |
   | CMA | −2.3%/yr | +26% | −17% |
   | RMW | +4.7%/yr | +5.8% | +4.5% |

6. **Power.** If the IC is unchanged, t scales with √T. The best candidate's dev t of 2.8 implies an expected validation t of about 1.8 over two years; it observed 0.45. Under BH, a two-year window can confirm only a Sharpe of roughly 1.5 or more.

### 5b. Power: minimum detectable Sharpe
The table gives the annualized Sharpe a true signal needs to have an 80% chance of being confirmed.
- Assumptions: the validation t-stat ≈ SR·√years (i.i.d. daily returns); a one-sided test; and when it is the only discovery among m validation tests, BH at q = 0.10 requires p ≤ q/m. So the bar is SR ≥ (z₁₋q/m + z₀.₈)/√years.

| validation years | m = 1 | m = 6 | m = 25 |
|---:|---:|---:|---:|
| 2 | 1.50 | 2.10 | 2.47 |
| 5 | 0.95 | 1.33 | 1.56 |
| 10 | 0.67 | 0.94 | 1.10 |
| 30 | 0.39 | 0.54 | 0.64 |

Reading: with our 2-year stock window and 6 candidates, a signal needs a Sharpe of about 2.1 to be confirmed reliably. Published anomalies run at about 0.3–0.6 net, which only becomes detectable with decades of validation data (the CRSP extension). This links the HLZ t ≈ 3 hurdle to sample length.

## 6. Ablations (pre-registered, decision 21)
Result on US stocks. Each generator had the same budget of 460 dev trials and went through the same gate, duplicate control and validation procedure. Each generator has its own FDR family.

| Generator | Dev-gate pass rate (Wilson 95%) | Best dev net SR | DSR of best | Survived validation |
|---|---|---:|---:|---:|
| LLM, development log (mixed configs) | 5.9% [4.1, 8.4] | 0.67 | 0.00 | 0 / 6 |
| LLM rerun, final config (decision 22) | 1.5% [0.7, 3.1] | 0.49 | 0.00 | 0 / 2 |
| random, uniform fields | 6.5% [4.6, 9.2] | 0.70 | 0.00 | 0 / 10 |
| random, LLM-matched fields | 10.2% [7.8, 13.3] | 0.80 | 0.00 | 0 / 9 |

Reading: the dev gate (IC t ≥ 2 and net SR > 0) passes nonsense formulas at the same rate as the LLM's ideas, so in-sample "discoveries" are what search alone produces. Nothing from any generator survives validation. On an equal footing (final configuration, fresh log, 460 trials) the LLM passes the dev gate *less* often than random search, and its 95% CI does not overlap either random arm. Its proposals cluster in a few economically familiar families: 59% of the LLM's trials were duplicates (|ρ| ≥ 0.9 with an earlier trial), against 25% for random-uniform and 27% for random-matched. Random search explores more widely and so collects more chance passes. The original LLM log is kept as the development record, but its configurations are mixed.

### Pending
- LLM vs random-uniform vs random-field-matched generator at an equal trial budget. Outcomes: dev-pass rate (Wilson CI), the IC-t distribution, best deflated Sharpe ratio.
- Model size: Nemotron Ultra vs Lightning.
- Novelty control: on vs off.

### 6a. Crypto generator ablation (decision 24, 200 dev trials per arm)

| Dataset · arm | Dev-gate pass (Wilson 95%) | Duplicates | Survived validation | Frozen combo: val net SR (in-sample weights) | DSR |
|---|---|---:|---:|---:|---:|
| spot · LLM rerun | 0.0% [0.0, 1.9] | 34% | 0 / 0 | — | — |
| spot · random uniform | 1.5% [0.5, 4.3] | 28% | 0 / 3 | — | — |
| spot · random matched | 2.5% [1.1, 5.7] | 28% | 3 / 5 | 1.37 | 0.00 |
| perp · LLM rerun | 3.0% [1.4, 6.4] | 22% | 1 / 6 | 0.85 | 0.01 |
| perp · random uniform | 8.0% [5.0, 12.6] | 26% | 5 / 12 | 1.70 | 0.10 |
| perp · random matched | 7.0% [4.2, 11.4] | 16% | 3 / 7 | 1.00 | 0.00 |

Reading:
- **Unlike stocks, crypto produces validation survivors:** 12 across arms, 11 of them random. Perp survivors mostly use `taker_buy_ratio` (order-flow imbalance), `funding` and `basis`. The spot survivors include `TS_Min(returns, 63)`, a 63-day worst-return effect.
- **Random still matches or beats the LLM** on both dev-pass rate and survivor count.
- **Weak once all trials are counted:** the frozen combinations' deflated Sharpe is at most 0.10. Validation Sharpe is in-sample for the combination weights. The sealed holdout (spot 2024H2–26, perp 2025–26) is the decisive test, and it has not been opened.

### 6a-ii. Crypto holdout (opened once, 2026-12-13, rule pre-registered as decision 25)

| Combination | Holdout | HAC t (5d IC) | Net SR | Gross SR | DSR | Factor alpha (ann., t) | Net SR at $20M | Rule |
|---|---|---:|---:|---:|---:|---|---:|:-:|
| spot · random matched (3 signals) | 2024-08 → 2026-11 | 9.78 | 2.16 | 2.88 | 0.00 | 65.5%, t 2.57 | 1.15 | pass |
| perp · LLM rerun (1 signal) | 2025-02 → 2026-11 | 7.95 | 0.97 | 1.35 | 0.01 | 58.5%, t 1.46 | 0.21 | pass |
| perp · random uniform (5) | same | 6.25 | 0.18 | 0.62 | 0.00 | 5.8%, t 0.18 | −0.65 | pass |
| perp · random matched (3) | same | 5.45 | 0.72 | 1.79 | 0.00 | 28.8%, t 1.12 | −1.10 | pass |

Reading:
- **The pre-registered rule.** All four pass it: one-sided p < 0.0125 on the 5-day IC, and net SR > 0.
- **Factor alpha.** Only the spot combination keeps significant alpha after equal-weight-market and BTC factors (t 2.57). The perp results are largely explained by their factor betas (alpha t 0.2–1.5).
- **Deflated Sharpe.** It is about 0 for all four. Crypto dev trials have a wide Sharpe dispersion, so the expected best of 200 noise trials (≈ 2.6 annualized) exceeds even the spot holdout SR of 2.16.
  - DSR treats every trial as independent noise. Many crypto trials load on real common factors, so here it is conservative.
  - We report it as a failure under the strictest standard, not as a pass.
- **Capacity.** Perp edges vanish by $5–20M. The spot combination keeps net SR 1.15 at $20M.
- **What it is.** The one result that clears the rule, factor alpha and capacity is the spot combination, which came from the random generator, not the LLM.
- **Headline:** the harness finds a crypto spot signal that survives a sealed holdout, and search found it without the LLM's help.

## 6b. Reproducing NVIDIA's evaluation (decision 23)
The 280 logged dev formulas that use only price and volume were scored with NVIDIA's own evaluator, ported line by line from `signal_evaluator.py`. The data is their Yahoo panel: today's S&P 500 list (379 tickers returned data), 2012–2025, in-sample, no costs.

| Evaluation | Formulas passing |
|---|---|
| NVIDIA's naive t-test alone (p ≤ 0.05 on overlapping 5-day ICs, sign-free) | 198 / 280 = 71% |
| NVIDIA "good" (\|mean IC\| ≥ 0.02 and p ≤ 0.05) | 0 / 280 (max \|IC\| = 0.017) |
| sieve dev gate, point-in-time universe | 18 / 280 = 6.4% |
| survive sieve validation | 0 / 280 |

Reading:
- NVIDIA's significance test calls 71% of formulas significant, 81 of the 198 from the random arms (81 of 133 random formulas). The naive t on overlapping returns, with sign chosen after the fact, has almost no power to reject.
- Only the IC magnitude threshold screens them out. On this large-cap universe it is binding: the best |IC| is 0.017.
- Caveats: the formulas come from our agents, not NVIDIA's loop. 121 of NVIDIA's tickers returned no Yahoo data.

## 7. Threats to validity
- Two mid-experiment changes, the cost model (17) and the novelty control (19); trial counts are reported before and after each.
- Free data: survivorship bias is handled by ticker enumeration, but it is not CRSP-grade.
- Validation windows are short (see the power analysis). The CRSP extension addresses this.

## 8. Reproducibility
- Every trial is logged on the `research-runs` branch.
- GitHub Actions runs are public to reviewers on request.
- The decision log records the date and reason for each change.
- The code is Apache-2.0.
