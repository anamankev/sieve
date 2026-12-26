# sieve

An LLM agent proposes stock-selection signals. A research harness decides which ones are real.

Built on NVIDIA's [Quantitative Signal Discovery Agent](https://github.com/NVIDIA-AI-Blueprints/quantitative-signal-discovery-agent) and rebuilt for research a quant desk would accept:

- **No survivorship bias:** point-in-time universes that keep delisted stocks, coins and contracts.
- **No look-ahead:** the model writes formulas in a small language, never Python. Every operator passes a truncation test.
- **Honest inference:** Newey–West t-stats, costs (spread and square-root impact), Benjamini–Hochberg FDR, deflated Sharpe. White's reality check is implemented but unused in reported results.
- **One-shot holdout:** the registry lets you open it once. A logged robustness check scored the crypto holdouts again.

Original design and acceptance tests: [docs/design.md](docs/design.md). Later changes: [docs/decisions.md](docs/decisions.md), which takes precedence.

## What it found

The main test counts signals that pass validation per 200-trial search, for the model (Nemotron 3 Ultra) and for random search.

- **Crypto perpetuals:** the model beats uniform random search, 2.60 against 1.57 (difference 1.03, 95% interval 0.32 to 1.74, p = 0.007). It does not beat random search guided by an early pilot (3.13, p = 0.15).
- **Same data fields:** inconclusive. Random search with the model's own field mix, added after seeing the first result, averages 2.06 (difference 0.54, 95% interval -0.17 to 1.25, p = 0.13).
- **Crypto spot:** the model does not beat random search (0.20 against 0.39, p = 0.13).
- **Unstable:** by validation quarter, computed afterwards, the perpetuals edge is 0.79, -0.17, -0.49 and 1.34.
- **Possible recall:** the model's training data cover the validation period, so the edge may partly be memory.

Paper: [short version](docs/paper/pdf/paper_acl.pdf), [full version](docs/paper/pdf/paper_arxiv.pdf).

## What is running

- **Forward test** (decision 49): frozen signals, scored on data from 2026-12-25 to 2027-12-24, read on or after 2027-12-27. A descriptive reading may come from 2027-04-01.
- **Century test** (decision 50): the same comparison on US industry portfolios in 11 periods from 1927 to 2026. Uniform random searches are finished; the model's wait for its free endpoint to return. No result has been looked at.

## Quick start

```bash
uv sync
uv run pytest
```

The studies use free data: Alpaca bars, SEC filings and FINRA short volume for US stocks, Binance for crypto, Yahoo and Shanghai exchange data for the gap studies, and Kenneth French's industry portfolios for the century test. A CRSP panel can be built from the companion project drift (`sieve build-panel`), but no reported result uses it. Raw data are never committed. The model only sees aggregate dev-period metrics.
