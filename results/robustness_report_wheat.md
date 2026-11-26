# Robustness Evaluation - wheat

How often the system explains a move, under conditions where explaining is and is not the right answer. Each condition changes one thing about a normal run; everything goes through the same code path as the CLI.

2 trials (0 faults, excluded from rates). Real anomaly dates: 4. Quiet placebo days: 2. Retrieval for real dates: live. Seed 7.
Models that answered: openai/gpt-oss-120b (2).

![Explained rate by condition](robustness_chart_wheat.png)

## Blind-evidence rule

The model reads the recent documents without being told the move, and a fixed rule decides (src/rag/blind_evidence.py). No direction guard is applied on this path, so the two columns are the same.

| Condition | Right answer | Explained: model alone | Explained: with direction guard |
|---|---|---|---|
| Quiet day, real news, invented move | refuse | 0.0% (0/2; 95% CI 0.0-65.8%) | 0.0% (0/2; 95% CI 0.0-65.8%) |

**False-explanation rate.** On quiet days with an invented move the system explained 0.0% (0/2; 95% CI 0.0-65.8%). Nothing happened on those days, so every one of these is an explanation of a move that did not take place. The relevance filter passed 100.0% (2/2; 95% CI 34.2-100.0%) of them.

**The same readings under other versions of the rule.** No model is called again: each row re-applies the rule to the readings these trials stored. A stricter rule is worth adopting only if it explains fewer invented moves without explaining fewer real ones, and it has to be confirmed on days it was not chosen on (a different `--seed` draws other quiet days).

| Rule | Invented moves explained (right answer: none) |
|---|---|
| As the trials ran | 0.0% (0/2; 95% CI 0.0-65.8%) |
| Any report with a reason counts (the rule before version 11) | 50.0% (1/2; 95% CI 9.5-90.5%) |
| Ignore reports of a move under a quarter the size of the claimed one | 0.0% (0/2; 95% CI 0.0-65.8%) |
| Only reports of a price move, not background events | 50.0% (1/2; 95% CI 9.5-90.5%) |
| Only articles that cleared the relevance filter itself | 0.0% (0/2; 95% CI 0.0-65.8%) |

## Quiet days not run yet

10 quiet day(s) were left out because the news API had not answered all of their requests: 2017-08-29, 2018-10-29, 2019-11-06, 2020-11-16, 2021-08-24, 2022-04-04, 2023-01-19, 2024-01-10, 2025-12-01, 2026-01-13. A day run on part of its news has less to build a false explanation from, so it is not run until the news is complete. Run the same command again to pick them up.

## Limits

- Sample sizes are small; every rate carries its 95% Wilson interval.
- A placebo day's news is whatever was retrievable for that window when this was run. Live retrieval is rate-limited and not perfectly repeatable; the retrieved evidence is cached so a re-report uses the same documents.
- An explanation on a real anomaly is counted as explained, not as correct. Whether it names the documented cause is for the side-by-side table and a human.
- The direction guard and prompt v2 were written after two should-refuse dates were found explained in earlier runs. The placebo days are dates those changes were not designed on. The flip and control conditions reuse the real anomaly dates, including those two, with inputs the changes were not designed on.
- The guard first withheld on a tie as well. That was dropped after it withheld three explanations on dates labelled as having a documented cause (1-1, 1-1 and 3-3 tallies), so the guard column is scored under the current rule: more accepted documents against the move than with it. Cached trials are re-scored, not re-run.
- The blind-evidence rule was written after the earlier runs had been read, and its two settings (recent means the same day or the two trading days before; the newest and most direct group of evidence decides) were fixed before any blind reading was run. The flip condition cannot be passed by tuning those settings: the reading is made without the direction, so the same documents cannot support both a rise and a fall.
- Gemini 3 models are run at their default temperature (Google advises against lowering it), so trials answered by one are not exactly repeatable.
