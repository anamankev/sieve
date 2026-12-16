# Research direction: does LLM-agent alpha survive the model's own training cutoff?

Written 2026-12-16, before any new data was read. This note records why sieve's next study is the one below, with the sources that led to it. It replaces the reasoning behind decision 27, which named a direction without this evidence.

## What the industry is building

The clearest public window into how top systematic managers use LLMs is Man Group's AHL. Its AlphaGPT workflow splits alpha research into an idea generator, an implementer that writes code against internal tools, and an evaluator that holds machine ideas to the same statistical standards as human ones [1]. Its Alpha Assistant [2] and the AlphaTrend agentic pipeline for trend signals [3] follow the same pattern. Man's own account of what remains unsolved is specific: multiple testing and p-hacking, hallucination and drift, commoditisation of ideas, and the fact that the system cannot yet be left unsupervised [1]. Sieve already has the same three-role structure, with a parser in place of executed code and a pre-registered harness in place of the evaluator, so its results speak directly to that design.

Demand sits on the same side. Goldman Sachs' 2026 allocator surveys put quant funds among the most sought-after strategies [4], and press coverage of the same research reports demand for quant strategies exceeding available capacity [5]. The same research finds that the AI theme drove most alpha at fundamental long/short funds but mattered far less for quants [5]. Across 273 hedge funds, 73% adopt AI mainly for productivity and 18% mainly for alpha [6]. Recruiters report that applied ML for signal generation is rising in value, but that the scarce skill is still the statistical depth to tell a real signal from noise [7]. Quant researchers are among the hardest roles to fill [8].

## Where the research frontier stands at the end of 2026

Three lines of work published in the last three months converge on one unanswered question.

The first asks whether LLM agents find alpha at all. AutoAlphaBench (November 2026) has nine model configurations build factors under a fixed backtest budget and scores them on held-out data. It finds that model rankings invert between guided and free settings, and it lists training-data exposure as an open question needing separate tests. It uses no random baseline and reports no transaction costs [9]. An audit of LLM factor mining (ICAIF 2026 workshop) reanalysed 1,047 published agent factors and found that six simple untrained references, such as share volume, earn positive rank IC comparable to the agents' factors. It concludes that positive IC shows no agent skill, and that a clean out-of-sample run with matched budgets is still pending [10]. Quant-Arena (October 2026) seals 2024 and finds that no frontier model beats an equal-weight market. It cannot rule out contamination from what the models learned in training [11]. Closest to the question here, Profit Mirage (October 2025) runs five LLM trading agents on GPT-4o and finds their backtested returns largely vanish once the test window passes the model's October 2023 cutoff [22]. That design compares one model before and after its cutoff, so a regime change at the cutoff date is indistinguishable from lost memory. It also studies trading agents rather than signal search, with no untrained null.

The second line is look-ahead bias in LLMs. Engelberg, He, Lv, Manela, Mullins, Vulicevic and Wu (December 2026) survey entity masking and chronologically consistent models. They conclude that whether the bias matters is an empirical question, which "requires benchmarks themselves free of lookahead bias" [12]. Their own post-cutoff illustration is gross of costs and covers news sentiment at a daily horizon. Sarkar and Vafa [13] and Gao, Jiang and Yan [14] document the bias and propose tests, and a December 2026 survey maps the area [15]. Glasserman and Lin show that masking names trades look-ahead for a distraction effect [16], and a 2025 study finds that the information lost to anonymisation can outweigh the bias it removes [17].

The third line is decay. The latest revision of Lopez-Lira and Tang reports that returns to LLM-read news fall as LLM adoption rises [18]. A 2026 theory paper argues that AI-driven strategies speed up their own decay [19].

## The gap

No study has measured how much of an LLM agent's apparent alpha comes from history the model memorized in pre-training. Doing so needs four things together.

First, test data must lie after the model's training cutoff. Second, a second model with a different cutoff must see the same data, so the comparison is a difference-in-differences rather than a before-and-after. Third, untrained random proposals with a matched budget are needed as the null. Fourth, results must be net of realistic costs. Profit Mirage has the first but not the second or third [22]. AutoAlphaBench lacks the first, second and fourth [9]. The audit lacks all four [10]. Quant-Arena lacks the second and third [11]. Engelberg et al. call for this kind of benchmark without building it for agentic signal search [12].

The question matters to any firm running an AlphaGPT-style system. If agent-proposed signals backtest well partly because the model already knows how those years turned out, every in-sample evaluation of such agents is inflated. That includes the evaluator stage Man describes, because it tests on history the generator may have memorized.

## The study

Two models available on the free NVIDIA endpoint have documented cutoffs a year apart. Google's Gemma 3 12B has a knowledge cutoff of August 2024 [20]. NVIDIA's Nemotron 3.5 Lightning has a pre-training cutoff of September 2025 and post-training data through May 2026 [21]. Sieve's stock holdout, 2024-02 to 2026-11, has never been opened. It therefore contains three windows: months both models saw (2024-02 to 2024-08), months only Nemotron saw (2024-09 to 2025-09), and months neither saw (2026-06 to 2026-11).

Each model runs the same agentic search with the same budget, prompt and dev-only feedback (2017 to 2021). The random generators supply the untrained null. Every proposed formula, selected or not, is then scored in each holdout window, so the measurement covers each model's whole proposal distribution rather than a handful of survivors. The estimate of interest is the difference-in-differences of mean rank IC and net long-short return: Nemotron minus Gemma in the window only Nemotron saw, minus the same gap in the window neither saw. A positive value is memorized-history premium. Selected combinations are also tested net of costs and capacity under the existing harness, which answers the practitioner question of what survives where the model cannot know the answer.

The earnings-release pipeline built under decision 27 becomes the secondary arm. Both models read the same masked 8-K releases, and the same window design asks whether reading-based predictability shrinks once the model cannot know the outcome. That extends Engelberg et al. [12] to quarterly earnings text, two cutoffs and net-of-cost portfolios.

## Why this is the right finding for sieve

The study builds on sieve's existing results rather than discarding them. Sieve already showed that its LLM generator does no better than matched random search on pre-cutoff data. The new study tells whether that comparison changes, in either direction, when the model's memory is taken away. Either answer is publishable and useful. A positive premium quantifies a hidden bias in a workflow that leading firms are deploying. A null shows that agentic signal search is not contaminated by memorized history, which is itself evidence the field lacks. The harness that produces either answer is what a firm would want before trusting an agent: one that reports what an agent's signals earn where the agent could not have known the answer.

## References

[1] Fang, Z. and Moore, J. What AI can (and can't yet) do for alpha. Man Group. https://www.man.com/insights/what-ai-can-do-for-alpha
[2] Man Group. AI agents trend. https://www.man.com/insights/ai-agents-trend
[3] Man Group. AlphaTrend: agentic research workflows. https://www.man.com/insights/alphatrend-agentic-research-workflows
[4] Goldman Sachs Prime Insights & Analytics (2026). 2026 hedge fund industry outlook: Generation Alpha. https://marquee.gs.com/welcome/news/views-from-the-trading-floor/2026-hedge-fund-industry-outlook-generation-alpha
[5] Goldman Sachs Prime Insights & Analytics (2026). At the half: midyear hedge fund industry update. https://marquee.gs.com/welcome/news/views-from-the-trading-floor/at-the-half-midyear-hedge-fund-industry-update
[6] Alternative Fund Insight. Hedge funds prioritise AI productivity over investment alpha. https://alternativefundinsight.com/hedge-funds-prioritise-ai-productivity-over-investment-alpha/
[7] Selby Jennings (2026). The skills employers want in today's quant researchers. https://www.selbyjennings.com/en-ae/industry-insights/career-advice/the-skills-employers-want-in-todays-quant-researchers
[8] CQF Institute (2026). Quant finance salaries keep climbing globally, but AI is deciding who gets ahead. https://www.cqf.com/blog/quant-finance-salaries-keep-climbing-globally-ai-deciding-who-gets-ahead
[9] Deng, K. et al. (2026). AutoAlphaBench: can an agent find alpha that survives the future? arXiv:2611.37610.
[10] He, Y. (2026). Auditing LLM alpha-factor mining: metric provenance and full-cohort reanalysis. arXiv:2610.29500.
[11] Qian, H. et al. (2026). Quant-Arena: benchmarking LLM agents for quantitative trading research. arXiv:2610.30113.
[12] Engelberg, J., He, S., Lv, L., Manela, A., Mullins, W., Vulicevic, L. and Wu, J. (2026). Lookahead bias in large language models: measurement and mitigation. arXiv:2612.05165.
[13] Sarkar, S. and Vafa, K. (2024). Lookahead bias in pretrained language models. NBER conference paper; ICML 2025.
[14] Gao, Jiang and Yan (2025). Detecting lookahead bias in LLM forecasts. arXiv:2512.23847.
[15] Look-ahead bias and point-in-time modeling in LLM-based financial forecasting: a survey (2026). arXiv:2612.13003.
[16] Glasserman, P. and Lin, C. (2023). Assessing look-ahead bias in stock return predictions generated by GPT sentiment analysis. arXiv:2309.17322.
[17] Anonymization and information loss (2025). arXiv:2511.15364.
[18] Lopez-Lira, A. and Tang, Y. Can ChatGPT forecast stock price movements? Return predictability and large language models. arXiv:2304.07619 (v6, October 2025).
[19] Meng and Chen (2026). AI-driven alpha decay. arXiv:2605.23905.
[20] Google. Gemma 3 model card. https://ai.google.dev/gemma/docs/core/model_card_3
[21] NVIDIA. Nemotron 3.5 Lightning 30B-A3B model card. https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b
[22] Li, X., Zeng, Y., Xing, X., Xu, J. and Xu, X. (2025). Profit Mirage: revisiting information leakage in LLM-based financial agents. arXiv:2510.07920.

## Amendment, 2026-12-16

Google AI Studio no longer serves Gemma 3, and no other provider was added, so the study runs with two models, Gemma 4 31B (January 2025) and Nemotron 3.5 Lightning (September 2025), plus the random arms as a model-free control. Decision 29 in `docs/decisions.md` records the windows and tests, fixed before any Gemma output existed.
