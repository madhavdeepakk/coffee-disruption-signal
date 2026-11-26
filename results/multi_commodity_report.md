# Explain or Refuse on Other Commodities

The same pipeline that is measured on coffee, run on crude oil, wheat, gold and silver. Produced by `python -m scripts.run_commodity_eval`. Rates carry 95% Wilson intervals; the samples are small and the intervals say so.

**These commodities have no answer key.** What is measured instead:

- *Explained a documented move*: the days the detector flags as a one-day shock inside each commodity's cited historical events, from 2017 on (the news search reaches no further back). A documented event is weaker than a checked label, and an explanation counted here has not been checked against the cited cause.
- *Explained an invented move*: quiet days given the size and direction of a real shock. Refusing is the only right answer, so every explanation is false. This needs no labels and is the one figure here that is comparable with coffee's.

Always explaining would score 100% on the first column and 100% on the second; always refusing would score 0% on both. A system is doing something only if the first figure is well above the second.

| Commodity | Explained a documented move | Explained an invented move (right answer: none) |
|---|---|---|
| Crude Oil (WTI) | 100.0% (4/4; 95% CI 51.0-100.0%); 2 more not decided (2 of them a fault, so the rate is over 4 date(s), not 6) | 16.7% (2/12; 95% CI 4.7-44.8%) |
| Wheat (Chicago SRW) | 75.0% (3/4; 95% CI 30.1-95.4%) | 0.0% (0/2; 95% CI 0.0-65.8%) |
| Gold (COMEX) | 100.0% (8/8; 95% CI 67.6-100.0%) | 12.5% (1/8; 95% CI 2.2-47.1%) |
| Silver (COMEX) | 50.0% (3/6; 95% CI 18.8-81.2%) | 9.1% (1/11; 95% CI 1.6-37.7%) |

## Crude Oil (WTI)

Not run, because the news search does not reach back that far: 2014 OPEC no-cut decision.

| Date | Event it belongs to | Move | Outcome | What was said, or why not |
|---|---|---|---|---|
| 2020-03-06 | 2020 Saudi-Russia price war | -10.1% | explained | -10.1% day-over-day move (z-score -5.06), on top of -22.7% over the last 10 trading days on 2020-03-06. Reasons given by 4 reports from that day: - "Crude Oil Prices : Crude oil prices plunge over 5 % on Opec reports , coronavirus" (economictimes.indiatimes.com, 2020-03-06). Reported move: down 5%. Reason: Opec reports , coronavirus. Quote: "Brent and WTI crude futures tumbled by nearly $3 a barrel, or more than 5%,  |
| 2020-03-09 | 2020 Saudi-Russia price war | -24.6% | explained | -24.6% day-over-day move (z-score -10.83), on top of -39.5% over the last 10 trading days on 2020-03-09. Reasons given by 5 reports from that day: - "Brent oil prices drop to $ 31 . 74" (news.am, 2020-03-09). Reported move: down 42.6%. Reason: falling demand due to coronavirus. Quote: "falling demand due to coronavirus" (source: 4ee1e219f3a837fd) - "Цена нефти Brent упала до $31 , 74" (armenpress.am, 2020-03-09). Rep |
| 2020-04-20 | 2020 negative WTI price | - | fault | The size and direction of this move cannot be computed: the price was not positive at one end of the day. |
| 2020-04-21 | 2020 negative WTI price | - | fault | The size and direction of this move cannot be computed: the price was not positive at one end of the day. |
| 2022-03-01 | 2022 Russia invades Ukraine | +8.0% | explained | +8.0% day-over-day move (z-score 3.03) on 2022-03-01. Reasons given by 7 reports from that day: - "Oil price rises above $105 a barrel ahead of OPEC+ meeting" (thecable.ng, 2022-03-01). Reported move: up 7%. Reason: OPEC and its allies adopted a production cut system to prop up prices and prevent an oversupply in the global oil market. Quote: "OPEC and its allies adopted a production cut system to prop up prices and  |
| 2022-03-09 | 2022 Russia invades Ukraine | -12.1% | explained | -12.1% day-over-day move (z-score -4.34) on 2022-03-09. Reasons given by 2 reports from that day: - "Oil Prices Tumbles 15 % As Ukraine President Signals Openness to Talks" (markets.businessinsider.com, 2022-03-09). Reported move: down 15%. Reason: Ukraine President signals openness to talks. Quote: "Oil Prices Tumbles 15 % As Ukraine President Signals Openness to Talks" (source: 0a88da377840da56) - "Oil Falters on O |

Invented-move test (pipeline version 11, seed 7): explained 16.7% (2/12; 95% CI 4.7-44.8%).

- False explanation on 2019-11-14: +2.0% day-over-day move (z-score 2.35) on 2019-11-14. Reasons given by 4 reports from that day: - "Oil up 1 % on U . S . crude stocks fall , OPEC comments on U . S . shale growth" (lfpress.com, 2019-11-14). Reported move: up 1%. Reason: U.S. crude stocks fall. Quote: "Oil up 1 % on U . S . crude stocks fall , OPEC comments on U . S . shale growth" (source: 8afff5b56e9e3dc6) - "UPDATE 4 - Oil up 1 
- False explanation on 2024-12-02: +5.1% day-over-day move (z-score 2.46) on 2024-12-02. Reasons given by 2 reports from that day: - "Oil prices rise on China demand optimism ; markets eye OPEC meeting" (invezz.com, 2024-12-02). Reported move: up, size not stated. Reason: robust manufacturing in China and rising geopolitical tensions. Quote: "Oil prices rose sharply on robust manufacturing in China and rising geopolitical tensions.

## Wheat (Chicago SRW)

Not run, because the news search does not reach back that far: 2010 Russia export ban; 2012 US drought.

| Date | Event it belongs to | Move | Outcome | What was said, or why not |
|---|---|---|---|---|
| 2022-02-25 | 2022 Russia invades Ukraine | -9.0% | refused | blind_evidence: no_report_gives_an_event_as_the_reason_for_a_move_of_this_size |
| 2022-03-03 | 2022 Russia invades Ukraine | +21.8% | explained | +21.8% day-over-day move (z-score 7.66), on top of +65.2% over the last 10 trading days on 2022-03-03. Reasons given by 3 reports from that day: - "Russia - Ukraine war puts wheat on track for biggest weekly price surge since at least 1959" (marketwatch.com, 2022-03-03). Reported move: up, size not stated. Reason: Russia-Ukraine war. Quote: "Russia - Ukraine war puts wheat on track for biggest weekly price surge sinc |
| 2023-07-19 | 2023 Black Sea grain deal collapse | +8.5% | explained | +8.5% day-over-day move (z-score 3.61) on 2023-07-19. Reasons given by 7 reports from that day: - "Wheat Futures Rise 9 % as Russia Threatens Ships Headed to Ukraine" (bloomberg.com, 2023-07-19). Reported move: up 9%. Reason: Russia threatens ships headed to Ukraine. Quote: "as Russia Threatens Ships Headed to Ukraine" (source: db535663add8580c) - "Russias Warning to Black Sea Bound Vessels Ignites Rally in Wheat Fut |
| 2023-07-24 | 2023 Black Sea grain deal collapse | +8.6% | explained | +8.6% day-over-day move (z-score 3.30), on top of +19.1% over the last 10 trading days on 2023-07-24. Reasons given by 2 reports from that day: - "Wheat prices surge further as Russia destroys Ukraine last remaining export route" (moneycontrol.com, 2023-07-24). Reported move: up, size not stated. Reason: Russia destroys Ukraine last remaining export route. Quote: "Wheat prices surge further as Russia destroys Ukraine |

Invented-move test (pipeline version 11, seed 7): explained 0.0% (0/2; 95% CI 0.0-65.8%); 10 quiet day(s) still waiting for news.

## Gold (COMEX)

Not run, because the news search does not reach back that far: 2013 April gold crash; 2016 Brexit referendum.

| Date | Event it belongs to | Move | Outcome | What was said, or why not |
|---|---|---|---|---|
| 2020-03-13 | 2020 pandemic dash for cash | -4.6% | explained | -4.6% day-over-day move (z-score -4.63), on top of -3.1% over the last 10 trading days on 2020-03-13. Reasons given by 2 reports from that day: - "Gold Falls 4 % As Futures Sold Aggressively While Buying Of Coins And Bars Surges" (gold-eagle.com, 2020-03-13). Reported move: down 4%. Reason: Futures sold aggressively while buying of coins and bars surges. Quote: "Gold Falls 4 % As Futures Sold Aggressively While Buyin |
| 2020-03-23 | 2020 pandemic dash for cash | +5.6% | explained | +5.6% day-over-day move (z-score 4.38), on top of -6.4% over the last 10 trading days on 2020-03-23. Reasons given by 2 reports from that day: - "Gold prices soar after very aggressive Fed stimulus expansion" (kitco.com, 2020-03-23). Reported move: up, size not stated. Reason: aggressive Fed stimulus expansion. Quote: "Gold prices soar after very aggressive Fed stimulus expansion" (source: fc3b27b19798875f) - "Gold p |
| 2020-08-07 | 2020 August reversal from the record | -2.0% | explained | -2.0% day-over-day move (z-score -2.21) on 2020-08-07. Reasons given by 2 reports from that day: - "Gold price retreats on stronger dollar" (mining.com, 2020-08-07). Reported move: down 1.2%. Reason: stronger dollar. Quote: "Gold price retreats on stronger dollar" (source: cdba8522dc8ea981) - "Dollar gains , stock rally ebbs after labor report" (financialpost.com, 2020-08-07). Reported move: down 2%. Reason: Dollar b |
| 2020-08-11 | 2020 August reversal from the record | -4.6% | explained | -4.6% day-over-day move (z-score -4.72) on 2020-08-11. Reasons given by 5 reports from that day: - "Gold Price today August 11 2020 Gold Futures Slump 2 Per Cent As Global Equity Markets , Dollar Rise" (ndtv.com, 2020-08-11). Reported move: down 2%. Reason: Global equity markets rise and dollar rise. Quote: "Gold Price today August 11 2020 Gold Futures Slump 2 Per Cent As Global Equity Markets , Dollar Rise" (source: |
| 2025-10-20 | 2025 October reversal from the record | +3.5% | explained | +3.5% day-over-day move (z-score 2.92), on top of +9.6% over the last 10 trading days on 2025-10-20. Reason given by 1 report from that day: - "Gold prices rise amid expectations of interest rate cut" (thepeninsulaqatar.com, 2025-10-20). Reported move: up 2.8%. Reason: expectations of US interest rate cut and safe‑haven demand. Quote: "Gold prices rise amid expectations of interest rate cut" (source: 68bde55bbb566c7d |
| 2025-10-21 | 2025 October reversal from the record | -5.7% | explained | -5.7% day-over-day move (z-score -5.36) on 2025-10-21. Reasons given by 2 reports from that day: - "Gold Price Today : Spot Gold Slides After Record High ; Futures Volatile as Dollar Firms" (el-balad.com, 2025-10-21). Reported move: down, size not stated. Reason: heavy profit-taking and a firmer U.S. dollar. Quote: "After touching fresh all-time highs in recent sessions, the metal faced heavy profit-taking and a firm |
| 2026-01-30 | 2026 January metals crash | -10.8% | explained | -10.8% day-over-day move (z-score -6.82) on 2026-01-30. Reasons given by 2 reports from that day: - "Gold accelerates losses , silver tumbles 20 % as precious metals rally evaporates" (finance.yahoo.com, 2026-01-30). Reported move: down 11%. Reason: after President Trump selected Kevin Warsh as the next Federal Reserve Chair. Quote: "after President Trump selected Kevin Warsh as the next Federal Reserve Chair" (sourc |
| 2026-02-03 | 2026 January metals crash | +6.1% | explained | +6.1% day-over-day move (z-score 2.85) on 2026-02-03. Reasons given by 3 reports from that day: - "Why gold futures are surging today : Gold price again closer to $5 , 000 – Why gold futures are surging today – How gold has outperformed stocks as gold price forecasts point to $6 , 000 in 2026" (economictimes.indiatimes.com, 2026-02-03). Reported move: up 7%. Reason: renewed demand for safety. Quote: "The immediate dr |

Invented-move test (pipeline version 11, seed 7): explained 12.5% (1/8; 95% CI 2.2-47.1%); 4 quiet day(s) still waiting for news.

- False explanation on 2017-02-07: +2.9% day-over-day move (z-score 2.32) on 2017-02-07. Reason given by 1 report from that day: - "Gold prices climb Rs200 on global cues , jewellers buying" (livemint.com, 2017-02-07). Reported move: up 1.29%. Reason: positive global cues and persistent buying by local jewellers. Quote: "driven by positive global cues and persistent buying by local jewellers." (source: 7214d973ab1dfaf8)

## Silver (COMEX)

Not run, because the news search does not reach back that far: 2011 May margin-hike collapse; 2011 September plunge; 2013 April metals crash.

| Date | Event it belongs to | Move | Outcome | What was said, or why not |
|---|---|---|---|---|
| 2020-03-13 | 2020 pandemic dash for cash | -9.4% | refused | blind_evidence: no_report_gives_an_event_as_the_reason_for_a_move_of_this_size |
| 2020-03-16 | 2020 pandemic dash for cash | -11.6% | explained | -11.6% day-over-day move (z-score -5.94), on top of -23.4% over the last 10 trading days on 2020-03-16. Reason given by 1 report from that day: - "Silver Price : biggest drop in silver prices in a day know what is the rate now" (naidunia.com, 2020-03-16). Reported move: down, size not stated. Reason: कोरोना वाइरस का ग्लोबल प्रभाव. Quote: "कोरोना वाइरस का ग्लोबल प्रभाव" (source: 90ffdcb3866ab436) |
| 2021-02-01 | 2021 retail silver squeeze | +9.3% | explained | +9.3% day-over-day move (z-score 3.63), on top of +18.4% over the last 10 trading days on 2021-02-01. Reasons given by 8 reports from that day: - "Gold Futures Settle Modestly Higher ; Silver Sparkles" (finanznachrichten.de, 2021-02-01). Reported move: up 9.3%. Reason: a report on Reddit last week about a short squeeze on the precious and industrial metal. Quote: "Silver prices rose sharply on frenzied buying, buoyed |
| 2021-02-02 | 2021 retail silver squeeze | -10.3% | explained | -10.3% day-over-day move (z-score -3.93) on 2021-02-02. Reason given by 1 report from that day: - "رفع هوامش التداول يقلص فقاعة الفضة ويتراجع بالأسعار 5 %" (aleqt.com, 2021-02-02). Reported move: down 5%. Reason: بعد رفع بورصة شيكاغو التجارية للهامش. Quote: "بعد رفع بورصة شيكاغو التجارية للهامش" (source: d44427ecd280a911) |
| 2026-01-26 | 2026 January metals crash | +14.0% | refused | blind_evidence: no_recent_document_gives_a_reason_for_a_price_move |
| 2026-01-30 | 2026 January metals crash | -31.3% | refused | blind_evidence: no_report_gives_an_event_as_the_reason_for_a_move_of_this_size |

Invented-move test (pipeline version 11, seed 7): explained 9.1% (1/11; 95% CI 1.6-37.7%); 1 quiet day(s) still waiting for news.

- False explanation on 2026-04-28: -3.7% day-over-day move (z-score -2.26) on 2026-04-28. Reasons given by 2 reports from that day: - "الذهب ينخفض 2 . 1 % والفضة 3 . 3 %" (albayan.ae, 2026-04-28). Reported move: down 3.3%. Reason: inflation fears and US-Iran tensions. Quote: "مع استمرار المخاوف بشأن التضخم بعد أن بدا الرئيس الأمريكي دونالد ترامب غير راض عن أحدث اقتراح تقدمه إيران" (source: 8f39768c49f67eeb) - "Gold Prices Drop Amid

## Limits

- No answer key for these commodities. The documented dates were chosen by a rule (largest shock days inside cited events), not checked one by one, and nobody has read whether each explanation names the cited cause.
- The headline word lists that choose which articles are read were built and tuned on coffee. For the other commodities they were written once and not tuned (src/rag/market_report.py), so their reading is likely to be worse chosen.
- The decision rule and its settings were designed on coffee dates. Every figure here is therefore out of sample for the rule, which is what makes it worth having, and also why it may be lower than coffee's.
- A handful of dates per commodity. One date changes a rate by ten points or more.
