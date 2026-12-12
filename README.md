# sieve

An LLM agent proposes stock-selection signals. A research harness decides which ones are real.

Built on NVIDIA's [Quantitative Signal Discovery Agent](https://github.com/NVIDIA-AI-Blueprints/quantitative-signal-discovery-agent) and rebuilt for research a quant desk would accept:

- **No survivorship bias:** point-in-time CRSP universe with delisted stocks and delisting returns.
- **No look-ahead:** the model writes formulas in a small language, never Python. Every operator passes a truncation test.
- **Honest inference:** Newey–West t-stats, costs (spread and square-root impact), Benjamini–Hochberg FDR, deflated Sharpe, White's reality check.
- **One-shot holdout:** the registry lets you open it once.

Design and acceptance tests: [docs/design.md](docs/design.md).

```bash
uv sync
uv run pytest
```

Data comes from WRDS through the companion project drift and is never committed. The model only sees aggregate dev-period metrics.
