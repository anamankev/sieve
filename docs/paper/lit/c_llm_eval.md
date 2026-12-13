# Lit notes C: LLM evaluation pitfalls in finance (abstracts verified 2026-12-13; full texts not read)

- **Glasserman & Lin 2023**, arXiv:2309.17322
  - Finding: GPT headline sentiment shows a distraction effect that is larger than its look-ahead bias, and look-ahead stops mattering out-of-sample.
  - Use: supports our design, since the prompt has no firm identifiers.
- **Sarkar & Vafa 2025**, ICML DataWorld workshop
  - Finding: lookahead bias exists, and prompting a model to ignore the future doesn't fix it.
  - Use: restricting the prompt's content is the safe route.
- **Gao, Jiang & Yan 2025**, arXiv:2512.23847
  - Finding: the Lookahead Propensity (LAP) test shows memorization in-sample that falls to near zero after the training cutoff.
  - Use: a possible memorization audit for us.
- **StockBench**, Chen et al. 2025, arXiv:2510.02209
  - Finding: most LLM agents fail to beat buy-and-hold.
- **LiveTradeBench**, Yu, Li & You 2025, arXiv:2511.03628
  - Setup: 21 LLMs over 50 live days.
  - Finding: LMArena rank does not predict trading.
  - Use: suggests a live forward test as future work.
- **FINSABER**, Li et al., KDD 2026 D&B, arXiv:2505.07078
  - Finding: LLM investing advantages deteriorate over a test of about 20 years and more than 100 symbols.
- **Gençay 2026**, arXiv:2608.27734
  - **Closest prior work.**
  - Setup: LLM discovery that is leakage-safe and search-aware (DSR, PBO, trial-count deflation); 453 point-in-time stocks plus 39 ETFs, with costs.
  - Finding: every LLM strategy was rejected.
- **Zhang 2026**, arXiv:2611.06607
  - **Very close prior work.**
  - Setup: a bounded LLM loop where the model proposes declarative JSON only and nothing it writes is executed; a one-shot holdout, duplicate refusal and a hash-chained ledger.
  - Finding: a survivor with Sharpe near 3 fell to 0.26 on the holdout.
- **Artificial Hivemind**, Jiang et al., NeurIPS 2025 D&B, arXiv:2510.22954
  - Finding: LM outputs are homogeneous.
  - Use: explains our 59% duplicate rate. Cite with caution, since a rebuttal exists (unverified).

Not located: FinBen, InvestorBench.
