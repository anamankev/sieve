# Summer Provost's Undergraduate Research Fellowship: proposal draft

**Title:** Do AI agents discover real trading signals? An audit of LLM-driven alpha mining
**Applicant:** [name, class year, major]
**Faculty mentor:** [name, department]
**Duration:** 9–10 weeks, summer 2027: 7–8 weeks of research and 2 weeks preparing the research presentation

## Summary (≤250 words)

Large language models (LLMs) are now being sold as automated researchers that can discover profitable stock-trading signals. NVIDIA's Quantitative Signal Discovery Agent is one example. These systems report discoveries using evaluation methods that finance research has long recognized as producing false positives. The errors include testing on stocks that survived to today, ignoring trading costs, and selecting the best of hundreds of attempts without correcting for multiple testing.

I built *sieve*, an open-source research harness that runs such an agent under rigorous conditions:
- point-in-time data that includes delisted companies;
- realistic transaction costs;
- statistics that correct for overlapping returns and for every trial ever run;
- a sealed final test period that can be opened only once.

Preliminary results across 1,100+ logged trials on US stocks and cryptocurrency are striking. None of the agent's candidate signals survived out-of-sample validation. More surprisingly, a random formula generator given the same budget passed the in-sample screen at least as often as the LLM.

This summer I will test whether these results hold over decades of data rather than a few years, compare LLMs of different sizes, and measure how much each safeguard matters. The output will be an arXiv preprint, a conference submission, and a presentation at the Brandeis URCC Symposium.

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
- **Practitioners:** the field's first measured comparison of LLM search against a random baseline under identical controls.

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
  1. 0 of 6 stock candidates survived validation on 2022–23.
  2. Commonly used range-based spread estimators overstate large-cap trading costs about 40×. Apple in 2019 reads 40bp against roughly 1bp actual.
  3. A two-year validation window can confirm only very strong signals (Sharpe ≳ 1.5).
  4. Random formulas passed the in-sample screen at 6.5–10.2%, against 5.9% for the LLM.

## Research aims

1. **Long-horizon replication.**
   - Rerun the study on CRSP data from 1963 onward via WRDS, with multi-decade development, validation and holdout periods.
   - This tests whether the null result reflects a short sample or a real absence of discoverable signal.
2. **Generator ablation.**
   - Compare three groups at equal trial budgets: a large LLM (Nemotron Ultra, 550B), a small LLM (Nemotron Lightning, 30B), and two random baselines.
   - Measure in-sample pass rate, out-of-sample survival, and net-of-cost Sharpe ratio.
3. **Safeguard ablation.** Remove each control one at a time (costs, multiple-testing correction, point-in-time universe, novelty filter) and measure how many false "discoveries" each lets through.
4. **Final holdout.** Open the sealed 2024–2026 holdout once, for the frozen best combination, and report the result whatever it shows.

## Methods

Every experiment runs through the existing harness on GitHub Actions at no cost. Every trial is logged permanently. Every methodology change is dated in a public decision log before its results are seen, which pre-registers the analysis. Statistical significance is judged by false-discovery rate across the full trial history, never by a single best result.

## Timeline

| Week | Work |
|---|---|
| 1 | CRSP data pipeline; freeze the experiment plan in the decision log |
| 2–3 | Aim 1: long-horizon discovery and validation runs |
| 4–5 | Aim 2: generator ablation (LLM sizes vs random baselines) |
| 6 | Aim 3: safeguard ablation |
| 7 | Aim 4: one-shot holdout; write up the results |
| 8 | Full paper draft; arXiv submission with mentor endorsement |
| 9–10 | Prepare the research presentation: slides, figures, practice talks with the mentor, poster for the URCC Symposium |

## Deliverables

- An arXiv preprint (q-fin.ST, cross-listed to cs.LG).
- A submission to the FinNLP workshop at ACL 2027 (deadline April 23, 2027), or to the ACM ICAIF 2027 conference.
- A URCC Symposium presentation.
- Open-source code with a full trial log for reproducibility.

## Mentoring plan

[To complete with the mentor.] Proposed: weekly one-hour meetings to review results and methodology decisions, mentor review of the experiment plan before week 2 and of the paper draft in week 8, and arXiv endorsement by the mentor.

## Resources

No budget is required. Compute runs on free GitHub Actions; the LLM is accessed through NVIDIA's free API; data comes from free public sources plus Brandeis WRDS access (pending mentor confirmation).
