# sieve

An LLM agent proposes stock-selection signals. A research harness decides which ones are real.

Built on NVIDIA's [Quantitative Signal Discovery Agent](https://github.com/NVIDIA-AI-Blueprints/quantitative-signal-discovery-agent) and rebuilt for research a quant desk would accept:

- **No survivorship bias:** point-in-time universes that keep delisted stocks, coins and contracts.
- **No look-ahead:** the model writes formulas in a small language, never Python. Every operator passes a truncation test.
- **Honest inference:** Newey–West t-stats, costs (spread and square-root impact), Benjamini–Hochberg FDR, deflated Sharpe, White's reality check.
- **One-shot holdout:** the registry lets you open it once.

Design and acceptance tests: [docs/design.md](docs/design.md).

```bash
uv sync
uv run pytest
```

The studies use free data: Alpaca bars, SEC filings and FINRA short volume for US stocks, Binance for crypto, and Yahoo and Shanghai exchange data for the gap studies. A CRSP panel can be built from the companion project drift (`sieve build-panel`), but no reported result uses it. Raw data are never committed. The model only sees aggregate dev-period metrics.
