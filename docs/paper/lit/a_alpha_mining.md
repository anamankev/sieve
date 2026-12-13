# Lit notes A: LLM and agent alpha mining (read 2026-12-13; arXiv HTML or abstract pages)

Across the set: none uses explicit point-in-time or survivorship-free data, none applies BH-FDR or the deflated Sharpe ratio, none compares against a random generator, and none covers crypto. Universes are almost all China A-shares and the S&P 500.

| Paper | Universe and split | Costs | Headline claim | Relation to sieve |
|---|---|---|---|---|
| Alpha-GPT (Wang et al. 2023, 2308.00016) | CN and US intraday; split not given | none | WorldQuant IQC: 81 alphas, mean IC 0.58→2.23% | no trial accounting; live platform OOS |
| AlphaAgent (Tang et al. KDD'25, 2502.16789) | CSI 500 and S&P 500 (Yahoo); 2015–19 / 2020 / 2021–25 | yes | S&P 500 test IC 0.0056, IR 1.05 | closest fair comparison: originality regularizer, true holdout; best-of-N not deflated |
| QuantAgent (Wang et al. 2024, 2402.03755) | 500 A-shares, 2023 only | none | no numbers | in-sample only |
| R&D-Agent(Q) (Li et al. 2025, 2505.15155) | CSI 300; 2008–14 / 15–16 / 17–20 | yes (rate unverified) | IC 0.053, ARR 14.2%, IR 1.74 | holdout and costs, but no trial deflation |
| Alpha Jungle MCTS (Shi, Duan, Li 2025, 2505.11122) | CSI 300/1000; 2011–20 / 21–24 | 0.15% | IC 0.042, IR 0.94 | targets formula homogenization (our 59% duplicates) |
| FAMA (Li et al. ACL Findings 2024) | S&P 500 (rest unverified) | ? | "Sharpe 667%" (implausible) | names LLM homogeneity |
| AlphaGen (Yu et al. KDD'23, 2306.12964) | CSI 300/500; 2009–18 / 19 / 20–21 | none | test IC 0.0725 | RL search baseline |
| AlphaForge (Shi et al. AAAI'25, 2406.18394) | CSI 300/500; test 2018–22 | none | IC 4.4% | real-money anecdote, no method |
| AutoAlpha (Zhang et al. 2020, 2002.08245) | CSI 300→800; one window | 0.3% | Sharpe 3.39 | GP baseline with a diversity step |
| 101 Formulaic Alphas (Kakushadze, Wilmott 2016) | — | — | average pairwise correlation 15.9% | origin of the formula grammar |

Excluded: Chain-of-Alpha (2508.06312), which was withdrawn by arXiv.
