# sieve

An LLM agent proposes trading signals. A test harness measures which ones survive costs, multiple-testing control and data the search never used, and compares the agent with random search on the same trial budget.

The agent loop is derived from NVIDIA's [Quantitative Signal Discovery Agent](https://github.com/NVIDIA-AI-Blueprints/quantitative-signal-discovery-agent).

## Result

**The model beats uniform random search on one market by one measure, and that edge does not hold up under stricter counting.**

One search is 200 trial formulas. The table shows how many signals per search pass validation: one-sided p ≤ 0.05, not corrected for multiple testing, and a positive Sharpe ratio after costs. The model is Nemotron 3 Ultra.

| Search | Crypto perpetuals | p against model | Crypto spot | p against model |
|---|---|---|---|---|
| Language model | 2.60 (40 searches) | | 0.20 (20 searches) | |
| Random, uniform choice of data | 1.57 (200) | 0.007 | 0.39 (200) | 0.13 |
| Random, the model's own mix of data | 2.06 (200) | 0.13 | 0.33 (200) | 0.26 |
| Random, mix from an early pilot | 3.13 (200) | 0.15 | 0.54 (200) | 0.016 |

- On perpetuals the model beats uniform random search by 1.03 signals per search (95% interval 0.32 to 1.74). This was the one primary comparison, registered before the runs.
- With false-discovery control, a secondary outcome registered in advance, that edge is not significant: 2.75 against 2.05 (p = 0.08). The pilot row then beats the model, 3.77 against 2.75 (p = 0.013).
- Against random search with the model's own mix of data, the difference is 0.54 (95% interval -0.17 to 1.25), which is inconclusive. This comparison was added after the first result was known.
- The edge depends on the bar. At a validation cutoff of 0.01 it is 0.43 (95% interval -0.03 to 0.88). At twice the modelled trading costs it is 0.41 (-0.11 to 0.93). Both checks were specified after the main result.
- Validated signals from the model and from random search are equally profitable: a mean net Sharpe ratio of 0.80 each on perpetuals, measured on the period that selected them.
- The pilot's theme was written by the researcher, so that row is not a test of the model's choice of data.
- On spot the model does not beat any random search.

## Limits

- The edge is not stable. Over four equal parts of the validation period, computed afterwards, it is 0.79, -0.17, -0.49 and 1.34.
- The model's training data cover the validation period, so its edge may partly be recall.
- The model could write longer formulas than random search: 71% of its formulas on perpetuals nest more than three operators, against 17%. Part of the edge may come from that.
- Every search is scored on one validation period per market. The p-values describe variation between searches, not between market periods.
- The crypto holdouts were scored a second time, on a crypto-only universe. That second reading is a robustness check, not independent evidence.

The [paper](docs/paper/pdf/paper_arxiv.pdf) has the methods, the US stock results and the full list of limits. The [decision log](docs/decisions.md) dates every rule, change and correction.

## Tests in progress

- **Forward test** (decision 49): signals frozen on 2026-12-23, scored on data from 2026-12-25 to 2027-12-24.
- **Century test** (decisions 50 and 53): a language model against random search on US industry portfolios in 11 periods from 1927 to 2026. It uses a smaller model, Nemotron 3.5 Super, because Nemotron 3 Ultra stopped answering on the free endpoint before any of its searches ran. The uniform random searches are done. On 2026-12-30 the endpoint began to report a different model name, so the test stopped under its own rules (decision 54). No result has been computed.

## How it works

- **Formulas, not code.** The model writes formulas in a small language. A test checks that no operator's value changes when later data are removed.
- **What the model sees.** Field and operator descriptions, the universe, and its own formulas with their development-period scores. It never sees prices, dates or validation results.
- **Delisted assets.** The crypto and US stock universes include assets that were later delisted. The S&P 500 panel used to reproduce NVIDIA's setup does not.
- **Statistics.** Newey–West t-statistics, trading costs, Benjamini–Hochberg false-discovery control and the deflated Sharpe ratio.
- **Sealed holdout.** The code refuses to open a holdout twice under the same seal and records when it was opened.

## Data

Alpaca, SEC and FINRA for US stocks, Binance for crypto, Yahoo and the Shanghai exchange for the price-gap studies, and Kenneth French's industry portfolios for the century test. All are free. Raw data are not in this repository.

## Rebuild the paper's tables and figures

```bash
mkdir -p logs && git archive origin/research-runs runs | tar -x -C logs
uv run --with matplotlib python scripts/paper_assets.py logs/runs docs/paper/generated
uv run --with matplotlib python scripts/paper_tables.py build logs/runs docs/paper/generated
uv run python scripts/check_numbers.py logs/runs docs/paper
```

The last command compares the typed tables, and the main numbers in the text, with the logs.

## Run the tests

```bash
uv sync
uv run pytest
```
