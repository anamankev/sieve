Development-period scores of published signals on the US equity panel, copied from the log of GitHub Actions run 49071858829 (`scripts/known_anomalies.py`).

| anomaly | formula | mean IC 5d | HAC t | gross SR | net SR |
| --- | --- | --- | --- | --- | --- |
| one-week reversal (Jegadeesh 1990) | `-TS_Return(close, 5)` | 0.0143 | 1.70 | 0.57 | -1.22 |
| 12-1 momentum (Jegadeesh-Titman 1993) | `Delay(TS_Return(close, 231), 21)` | 0.0130 | 1.16 | 0.38 | 0.11 |
| low volatility (Ang et al. 2006) | `-TS_Std(returns, 60)` | 0.0176 | 1.39 | -0.28 | -0.50 |
| illiquidity (Amihud 2002) | `TS_Mean(Abs(returns) / dollar_volume, 60)` | -0.0207 | -2.60 | -0.23 | -0.61 |
| max daily return (Bali et al. 2011) | `-TS_Max(returns, 21)` | 0.0159 | 1.60 | -0.12 | -0.63 |
| value (Fama-French 1992) | `book_to_market` | -0.0226 | -2.40 | -0.50 | -0.66 |
| gross profitability (Novy-Marx 2013) | `gross_profitability` | 0.0131 | 2.32 | 0.50 | 0.27 |
| investment (Cooper et al. 2008) | `-asset_growth` | -0.0150 | -2.71 | -0.34 | -0.60 |
| accruals (Sloan 1996) | `-accruals` | 0.0041 | 0.78 | 0.55 | 0.24 |
| post-earnings drift, SUE (Bernard-Thomas 1989) | `sue` | 0.0117 | 2.19 | -0.18 | -0.58 |
| high short volume, lower returns (Diether-Lee-Werner 2009) | `-short_volume_ratio` | 0.0070 | 2.47 | 0.70 | -3.51 |
| size (Banz 1981) | `-Log(mktcap)` | -0.0226 | -2.88 | -0.09 | -0.39 |
