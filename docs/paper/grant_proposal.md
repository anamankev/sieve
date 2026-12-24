# Summer Provost's Undergraduate Research Fellowship: proposal draft

**Title:** Do AI agents discover real trading signals? An audit of LLM-driven alpha mining
**Applicant:** [name, class year, major]
**Faculty mentor:** [name, department]
**Duration:** 9–10 weeks, summer 2027: 7–8 weeks of research and 2 weeks preparing the research presentation

## Summary (≤250 words)

Large language models (LLMs) are now being sold as automated researchers that can discover profitable stock-trading signals. NVIDIA's Quantitative Signal Discovery Agent is one example. These systems report discoveries using evaluation methods that finance research has long recognized as producing false positives. The errors include testing on stocks that survived to today, ignoring trading costs, and selecting the best of hundreds of attempts without correcting for multiple testing.

I built *sieve*, a research harness that runs such an agent under rigorous conditions:
- point-in-time data that includes delisted companies;
- realistic transaction costs;
- statistics that correct for overlapping returns and for every trial ever run;
- a sealed final test period that can be opened only once.

Across the first 8,800 logged trials and a larger follow-up test on US stocks and cryptocurrency, the model beat fully random search in one market out of three, and about half of that edge came from knowing which data to use. On stocks nothing survived validation, whether proposed by a model or drawn at random. In crypto, four frozen combinations passed a sealed final test, but the only one with significant excess return came from a random generator.

These results rest on ten years of stock data, and that data's final test period has now been used. This summer I will repeat the study on decades of older US data with a new sealed test period, use more than one family of models, and measure how much each safeguard matters. The output will be an extended paper, a conference submission, and a presentation at the Brandeis URCC Symposium.

## Background and significance

- **Factor zoo.** Academic finance has documented hundreds of "anomalies" that predict stock returns. Replication studies (Harvey, Liu & Zhu 2016; Hou, Xue & Zhang 2020) find that many are false discoveries produced by data mining.
- **LLM agents.** LLM agents automate that data mining at a scale no human team could reach, so the problem gets worse unless evaluation keeps up.
- **The upstream blueprint.** My audit of NVIDIA's public blueprint found seven concrete flaws, including:
  - survivorship bias;
  - selecting signals on the same data used to score them;
  - t-statistics overstated by about 2× on overlapping returns;
  - no trading costs;
  - executing model-written code without restriction.

The project matters for two audiences:
- **Researchers:** a rigorous, reusable benchmark for any claim that AI discovers alpha.
- **Practitioners:** what is, to my knowledge, the first comparison of an LLM signal miner with random search at an equal trial budget.

## Preliminary work (completed fall 2026)

- **Harness.**
  - Signals are formulas in a small language that is parsed rather than executed. Every operator is tested to use only past data.
  - Statistics: Newey-West HAC t-statistics; Benjamini-Hochberg false-discovery control over all validation tests; the deflated Sharpe ratio; a holdout period sealed by the file system.
  - The LLM only ever sees rounded results from the development period.
- **Data:**
  - US stocks (2017–2026) from free sources: Alpaca market data, SEC financial statements, and FINRA short-sale volume;
  - 713 cryptocurrencies, including delisted coins;
  - 930 crypto perpetual futures with funding payments.
- **Findings so far.**
  1. **US stocks.** No signal from any generator survived validation on 2022–23. Pass rates on the in-sample screen say little: two runs of the same model passed 1.5% and 8.7% of the time, two thirds of its proposals nearly repeated one it had already tried, and without those repeats it cannot be told apart from random search. A smaller model passed more often, but none of its candidates survived.
  2. **Crypto.** Four combinations of signals were frozen and each was tested once on a sealed holdout. All four passed the rule written beforehand, but only one had significant excess return over the market and stayed profitable at $20 million, and it came from random search guided by the data fields of an early pilot, in one of three random seeds. In a larger test designed in advance, 40 runs of the model on perpetual futures found more validated signals than fully random search (2.6 against 1.6 per run, p = 0.007). About half of that gap closed when random search used the model's own mix of data fields, and the rest was not significant. The edge also came and went across the validation period, and on spot there was none. The model's training data cover the validation years, so part of its edge may be memory. It holds up when tokens that track stocks and commodities are removed. None of the four passes the strictest correction for the number of trials.
  3. **NVIDIA's evaluator.** Its significance test accepts 71% of the 280 price-and-volume formulas I ran through it, including most of the random ones.
  4. **Memorized history.** The 2024–26 stock holdout was opened once, in December 2026, to test whether models profit from history they saw in training. The main test narrowly passed (p = 0.049), but the control tests point to one model's results in one six-month window and not to memory.
  5. **Statistical power.** With two years of validation data and six candidates, a signal needs a Sharpe ratio near 2.1 to be confirmed reliably. Published anomalies earn about 0.3 to 0.6 after costs, so the stock result is weak evidence against small true effects.

| Market | LLM (Nemotron Ultra) | Random, uniform fields | Random, pilot's field mix |
|---|---|---|---|
| US stocks | 5.1% (0 of 4) | 6.5% (0 of 28) | 9.9% (0 of 26) |
| Crypto spot | 0.0% (0 of 0) | 1.2% (0 of 7) | 1.7% (3 of 10) |
| Crypto perpetuals | 7.2% (6 of 19) | 5.5% (12 of 24) | 7.5% (17 of 24) |

Share of trials passing the in-sample screen; in brackets, how many of the candidates sent to validation survived it.

## Research aims

1. **Long-horizon replication.** Rerun the stock study on CRSP data from 1963 to 2011. My proposed split is development 1963–1979, validation 1980–1999 and a sealed holdout 2000–2011. The data stop before 2012, the first year any stock test in this project has used, so the new holdout is untouched. Twenty years of validation lower the Sharpe ratio that can be confirmed among six candidates from about 2.1 to about 0.7.
2. **More models, more runs.** The comparison so far covers one model family, NVIDIA's Nemotron, with one or two runs per model, and Google's Gemma has been used only for the memory test. Run both families at least three times each at equal trial budgets, and compare distinct ideas as well as raw pass counts. Two runs of the same model differed almost sixfold on stocks and fourfold on crypto perpetuals, so single runs are not enough.
3. **Safeguard ablation.** Remove one control at a time (costs, multiple-testing correction, point-in-time universe, novelty filter) and count the false discoveries each one lets through. This uses development and validation data only.
4. **Two tests on untouched data.** Open the new 2000–2011 holdout once, for the frozen best combination. Separately, score the crypto combination that passed its holdout on December 2026 to June 2027, days that did not exist when it was frozen. Report both results whatever they show.

## Methods

Every trial is logged permanently, and the rules for each experiment are dated in a version-controlled decision log before its results are seen. The log and code will be released with the paper. Significance is judged against the full history of tests, never by a single best result. The models have read about the years 1963–2011, so the random generators, which have read nothing, serve as the control, and prompts contain no dates or company names. Models see only rounded summary statistics, and CRSP records stay on computers that the WRDS licence allows. Experiments on free data run on GitHub Actions at no cost.

## Timeline

| Week | Work |
|---|---|
| 1 | CRSP data pipeline; fix the sample split and the tests in the decision log |
| 2–3 | Aim 1: long-horizon discovery and validation runs |
| 4–5 | Aim 2: repeated runs and the second model family |
| 6 | Aim 3: safeguard ablation |
| 7 | Aim 4: open the 2000–2011 holdout once; score the crypto combination on new data |
| 8 | Extended paper draft; arXiv submission with mentor endorsement |
| 9–10 | Prepare the research presentation: slides, figures, practice talks with the mentor, poster for the URCC Symposium |

## Deliverables

- An extended paper on arXiv (q-fin.ST, cross-listed to cs.LG). The current results are planned for arXiv and the FinNLP workshop at ACL 2027 this spring (deadline April 23, 2027), before the fellowship begins.
- A conference submission of the extended paper, with ACM ICAIF 2027 as the first target if its deadline allows.
- A URCC Symposium presentation.
- Open-source code with a full trial log for reproducibility.

## Mentoring plan

[To complete with the mentor.] Proposed: weekly one-hour meetings to review results and methodology decisions, mentor review of the experiment plan before week 2 and of the paper draft in week 8, and arXiv endorsement by the mentor.

## Resources

No budget is required. Compute runs on free GitHub Actions and on computers the WRDS licence allows; the models are accessed through free NVIDIA and Google APIs; data comes from free public sources plus CRSP through Brandeis WRDS access (pending confirmation).
