# Robustness Evaluation - silver

How often the system explains a move, under conditions where explaining is and is not the right answer. Each condition changes one thing about a normal run; everything goes through the same code path as the CLI.

11 trials (0 faults, excluded from rates). Real anomaly dates: 6. Quiet placebo days: 11. Retrieval for real dates: live. Seed 7.
Models that answered: openai/gpt-oss-120b (4), qwen/qwen3.8-27b (7).

![Explained rate by condition](robustness_chart_silver.png)

## Blind-evidence rule

The model reads the recent documents without being told the move, and a fixed rule decides (src/rag/blind_evidence.py). No direction guard is applied on this path, so the two columns are the same.

| Condition | Right answer | Explained: model alone | Explained: with direction guard |
|---|---|---|---|
| Quiet day, real news, invented move | refuse | 9.1% (1/11; 95% CI 1.6-37.7%) | 9.1% (1/11; 95% CI 1.6-37.7%) |

**False-explanation rate.** On quiet days with an invented move the system explained 9.1% (1/11; 95% CI 1.6-37.7%). Nothing happened on those days, so every one of these is an explanation of a move that did not take place. The relevance filter passed 100.0% (11/11; 95% CI 74.1-100.0%) of them.

What it built them from, for a person to read:

| Quiet day | Invented move | What the system said |
|---|---|---|
| 2026-04-28 | -3.7% day-over-day move (z-score -2.26) | -3.7% day-over-day move (z-score -2.26) on 2026-04-28. Reasons given by 2 reports from that day: - "الذهب ينخفض 2 . 1 % والفضة 3 . 3 %" (albayan.ae, 2026-04-28). Reported move: down 3.3%. Reason: inflation fears and US-Iran tensions. Quote: "مع استمرار المخاوف بشأن التضخم بعد أن بدا الرئيس الأمريكي دونالد ترامب غير راض عن أحدث اقتراح تقدمه إيران" (source: 8f39768c49f67eeb) - "Gold Prices Drop Amid Iran War Concerns , Rising Oil Costs , and Hawkish Central Bank Signals" (econotimes.com, 2026-04-28). Reported move: down 3.2%. Reason: rising oil prices and hawkish Bank of Japan signals. Quote: "a |

**The same readings under other versions of the rule.** No model is called again: each row re-applies the rule to the readings these trials stored. A stricter rule is worth adopting only if it explains fewer invented moves without explaining fewer real ones, and it has to be confirmed on days it was not chosen on (a different `--seed` draws other quiet days).

| Rule | Invented moves explained (right answer: none) |
|---|---|
| As the trials ran | 9.1% (1/11; 95% CI 1.6-37.7%) |
| Any report with a reason counts (the rule before version 11) | 63.6% (7/11; 95% CI 35.4-84.8%) |
| Ignore reports of a move under a quarter the size of the claimed one | 54.5% (6/11; 95% CI 28.0-78.7%) |
| Only reports of a price move, not background events | 63.6% (7/11; 95% CI 35.4-84.8%) |
| Only articles that cleared the relevance filter itself | 9.1% (1/11; 95% CI 1.6-37.7%) |

## Quiet days not run yet

1 quiet day(s) were left out because the news API had not answered all of their requests: 2018-03-22. A day run on part of its news has less to build a false explanation from, so it is not run until the news is complete. Run the same command again to pick them up.

## Limits

- Sample sizes are small; every rate carries its 95% Wilson interval.
- A placebo day's news is whatever was retrievable for that window when this was run. Live retrieval is rate-limited and not perfectly repeatable; the retrieved evidence is cached so a re-report uses the same documents.
- An explanation on a real anomaly is counted as explained, not as correct. Whether it names the documented cause is for the side-by-side table and a human.
- The direction guard and prompt v2 were written after two should-refuse dates were found explained in earlier runs. The placebo days are dates those changes were not designed on. The flip and control conditions reuse the real anomaly dates, including those two, with inputs the changes were not designed on.
- The guard first withheld on a tie as well. That was dropped after it withheld three explanations on dates labelled as having a documented cause (1-1, 1-1 and 3-3 tallies), so the guard column is scored under the current rule: more accepted documents against the move than with it. Cached trials are re-scored, not re-run.
- The blind-evidence rule was written after the earlier runs had been read, and its two settings (recent means the same day or the two trading days before; the newest and most direct group of evidence decides) were fixed before any blind reading was run. The flip condition cannot be passed by tuning those settings: the reading is made without the direction, so the same documents cannot support both a rise and a fall.
- Gemini 3 models are run at their default temperature (Google advises against lowering it), so trials answered by one are not exactly repeatable.
