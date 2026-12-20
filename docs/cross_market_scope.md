# Cross-market gaps: scope brief (20 December 2026)

This brief answers the advice to pursue one structural edge rather than more features: find a gap between markets and test whether it survives costs, funding, FX and access limits. The owner chose commodities across exchanges, US against other countries, with US-listed country ETFs against their home markets as a second line. Five research passes and a live data probe (`.github/workflows/data-probe.yml`) informed it. Claims rest on the sources listed at the end; figures marked "reported" come from press or industry commentary and must be checked against primary data before they enter a paper.

## What is known

Gaps between US and foreign prices for the same commodity are large and episodic. Shanghai gold traded more than $40 an ounce over London in August 2023 after China cut bank import quotas and reached a reported record near $120 in September 2023 [1][2]; it was negative for half of November 2025 [3]. The World Gold Council attributes the spread to supply shortage, import costs and import restrictions [4]. In 2025 US tariff policy opened a gap between COMEX and London: a reported $40 to $50 in February, a collapse after the April exemption, and a reported jump above $100 after the customs ruling of 31 July 2025 that classed 1 kg and 100 oz bars as tariffable, reversed by the executive order of 5 September 2025 [5][6][7][8]. In copper, the 50 percent Section 232 tariff on semi-finished products from 1 August 2025 excluded refined cathode [9][10], and the COMEX premium over London was reported at $400 to $690 a tonne in June 2026 while a decision on refined copper was pending [11][12]. SHFE silver traded about 12 to 13 percent above London in early 2026 (reported) [13].

The academic work concerns price discovery and information flow, with LME and COMEX leading SHFE in copper and two-way flow between Dalian and CBOT soybeans [14][15][16]. We found no journal paper that tests these gaps against a cost-built no-arbitrage band, and none on the 2025 tariff episodes; this rests on a limited search and must be confirmed before it is claimed.

For country ETFs, Levy and Lieberman (2013) show that while the home market is closed, US returns dominate country-ETF prices and the ETFs overreact [17]. Petajisto (2017) finds funds with international holdings trade within a 100 to 200 basis point band of fair value and reports about 7 percent abnormal returns before costs [18]. Engle and Sarkar (2006) show much of the measured premium is stale-NAV error [19]. The newest of these samples ends in 2014; we found no test after 2020.

## Constraints that shape the design

A US retail trader cannot reach the Chinese exchanges, and Interactive Brokers excludes US residents from LME products [20][21]. Hong Kong USD gold, SGX iron ore and Osaka gold are plausible through a US broker but unconfirmed, because broker pages blocked automated reads; the owner must check them in an account. Every Chinese and Indian leg also faces quotas, VAT or import duty (India raised its gold and silver duty to 15 percent plus 3 percent GST on 13 May 2026, reported) [22][23]. A futures-only convergence trade pays cents to a few dollars per contract in fees but carries basis and policy risk, and CME sets precious-metals margin as a share of notional and changes it under stress [24][25]. Delivery specifications differ across venues (London 400 oz bars, COMEX 100 oz and 1 kg, SGE 1 kg 99.99), so futures need not converge [26].

On data, the live probe from a GitHub runner found SHFE and INE per-contract daily prices back to 2015 through akshare, SGE gold and silver from December 2016, COMEX gold, silver and copper and CME Nikkei continuous series back to 2000 and 2004 through Yahoo, the country ETFs back to their listings, and daily JPX commodity PDFs. Dalian blocks automated access, LBMA history moved behind a members' portal in November 2025, LME history is paid, and FRED refused the runner after one request, so FX must come from a FRED API key or another source. London is therefore not usable as the foreign leg without an LBMA educational licence; Shanghai is.

## Recommended first study

The first study should measure the COMEX–Shanghai gap in gold, silver and copper from 2015 to 2026 against a no-arbitrage band built from its cost components (VAT or exemption, import cost, financing, FX, delivery-spec differences), report how often and how far the gap leaves the band, and test whether exits coincide with dated policy events: Chinese quota cuts, the November 2025 VAT reform, and the 2025 to 2026 US tariff decisions on copper and gold. Because a US retail trader cannot hold the Shanghai leg, the study should then ask the question that is tradable: whether a gap outside the band predicts subsequent COMEX returns, so that the edge can be captured with US futures alone, net of costs, margin and roll. This answers the advice directly: it states what the gap is, what it costs to close, who can close it, and what a US-only trader can earn from it.

The second study, which needs no foreign access at all, should test EWJ against a fair value implied by CME Nikkei futures, which trade nearly around the clock, asking whether EWJ's gap to that value predicts the next Tokyo open and whether the effect survives costs after 2020. Korea and Taiwan, which lack a CME futures hedge, serve as contrasts.

Both studies reuse sieve's discipline: pre-registered tests in the decision log, Newey–West inference, liquidity-scaled costs, and a holdout period sealed before any test is run. Neither has been run; the numbers above are leads, not results.

## Decisions needed from the owner

The owner should confirm which of Hong Kong USD gold, SGX iron ore and Osaka gold appear as tradable in a US-resident brokerage account, and whether a free FRED API key may be created for FX history.

## Sources

[1] Mining.com/Bloomberg, Aug 2023. https://www.mining.com/web/chinas-gold-prices-rising-higher-than-rest-of-world-due-to-import-curbs/
[2] Mining.com, Sep 2023. https://www.mining.com/web/china-gold-premium-hits-record-as-beijing-defends-yuan
[3] World Gold Council, Dec 2025. https://www.gold.org/goldhub/gold-focus/2025/12/china-gold-market-update-november-demand-feels-vat-reform
[4] World Gold Council, drivers of the Shanghai–London discount. https://gold.org/goldhub/research/market-update/drivers-of-the-shanghai-london-gold-price-discount
[5] World Gold Council, Feb 2025. https://www.gold.org/goldhub/gold-focus/2025/02/you-asked-we-answered-threat-us-tariffs-moving-gold-market
[6] BNN Bloomberg, Apr 2025. https://bnnbloomberg.ca/tariffs/2025/04/03/rush-to-get-gold-to-the-us-halts-abruptly-with-tariff-exemption
[7] US CBP ruling N351466, Jul 2025. https://rulings.cbp.gov/api/getdoc/ny/2025/N351466.pdf
[8] LBMA, Sep 2025. https://www.lbma.org.uk/articles/good-news-for-gold-us-reciprocal-tariff-update
[9] Federal Register, 5 Aug 2025. https://www.federalregister.gov/documents/full_text/html/2025/08/05/2025-14893.html
[10] S&P Global Market Intelligence, 2025. https://www.spglobal.com/market-intelligence/en/news-insights/research/prices-decline-as-us-50-tariff-excludes-refined-copper
[11] Congressional Research Service IN12614. https://www.everycrsreport.com/reports/IN12614.html
[12] SMM, Jun 2026. https://news.metal.com/newscontent/103977267-smm-analysis-section-232-copper-investigation-what-june-30-could-mean-for-global-copper-markets
[13] SMM, 2026. https://news.metal.com/en/newscontent/103872654-Silver-market-2026-Asia-pays-record-premiums-–-is-the-next-price-surge-now-looming
[14] Han, Liang and Tang (2013), Quantitative Finance 13(4). https://ideas.repec.org/a/taf/quantf/v13y2013i4p613-626.html
[15] Hua and Lu, copper price discovery. https://msbfile03.usc.edu/digitalmeasures/baizhu/intellcont/price_discovery_process_in_the_copper%20revised%2012-15-09-1.pdf
[16] Journal of Futures Markets 44(2), 2024, on the INE bonded copper contract. https://ideas.repec.org/a/wly/jfutmk/v44y2024i2p281-301.html
[17] Levy and Lieberman (2013), Journal of Banking & Finance 37(5). https://ideas.repec.org/a/eee/jbfina/v37y2013i5p1412-1421.html
[18] Petajisto (2017), Financial Analysts Journal 73(1). http://www.petajisto.net/papers/etf26.pdf
[19] Engle and Sarkar (2006), Journal of Derivatives 13(4). https://web-static.stern.nyu.edu/rengle/jod.2006.635418.pdf
[20] CFTC, foreign futures sales to US customers. https://www.cftc.gov/International/ForeignMarketsandProducts/foreignprodsales
[21] Interactive Brokers, LME-linked products. https://www.interactivebrokers.com/en/index.php?f=31402
[22] World Gold Council, May 2026. https://www.gold.org/goldhub/gold-focus/2026/05/india-gold-market-update-import-tightening
[23] Kitco, May 2026. https://www.kitco.com/news/article/2026-05-13/indias-15-import-tariffs-gold-and-silver-will-impact-precious-metals-demand-prices-currency-experts
[24] CME fee schedules. https://www.cmegroup.com/company/clearing-fees.html
[25] Kitco, Jan 2026, CME margin methodology. https://www.kitco.com/news/off-the-wire/2026-01-13/cme-changes-margin-setting-methodology-precious-metals
[26] MetalCharts, Shanghai vs London. https://metalcharts.org/shanghai/vs-london
