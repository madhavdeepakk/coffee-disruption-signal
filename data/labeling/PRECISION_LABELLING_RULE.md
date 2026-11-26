# Labelling rule: was a flagged day a real disruption?

Written before any day was labelled. The rule exists because the obvious
protocol does not work, and knowing why is the point of this file.

## Why "search the news and see if there was a cause" fails

This project measured what happens when somebody looks for a reason for a move
that did not occur. Given twelve quiet days and told a shock had happened, a
rule that accepted any recent report giving a reason found one **8 times out of
12** (`results/robustness_report.md`). Market reports are written every trading
day and attach a reason to whatever the price did.

So a labeller who searches the news for each flagged day, finds a market
commentary, and marks the day "real" will mark almost every day real. The
resulting precision figure would be close to 100% and would measure the
availability of financial journalism, not the detector.

The rule below exists to stop that.

## The distinction that matters

**An attested event** is something that happened in the world, reported as an
event in its own right, independently of the price move:

  a frost or drought with crop damage reported; an OPEC or OPEC+ decision; an
  export ban or tariff; an invasion or blockade; an exchange margin change; a
  central-bank or government announcement; a named policy, strike, accident or
  infrastructure failure; a scheduled statistical release that surprised.

**A market narrative** is a commentary that explains the move by describing the
trading:

  "profit-taking", "technical adjustment", "position squaring", "a stronger
  dollar weighed on commodities", "investors moved to safe havens", "the market
  was oversold", "fund buying", "pre-holiday thinning".

A narrative is not evidence that something happened. It is evidence that a
journalist had a column to file.

## The verdicts

Label each day with exactly one:

| Verdict | Meaning |
|---|---|
| `attested` | An attested event, dated on the flagged day or the two trading days before it, affecting THIS market. Give the source. |
| `narrative_only` | Reports exist and give reasons, but every reason is a description of trading, not an event. |
| `macro` | The move is a market-wide repricing: at least two other watched commodities flagged the same day, or the move is clearly a dollar or risk-appetite event, and nothing specific to this market is attested. |
| `artefact` | Not a real move in any contract: a futures roll, a price passing through zero, a data error. Decidable from the price series alone. |
| `nothing_found` | No reports located. **Not the same as `narrative_only`.** |

## What counts as a false alarm

For the precision figure, count as **correct** a day labelled `attested`.
Count as a **false alarm** a day labelled `narrative_only` or `artefact`.

`macro` and `nothing_found` are reported **separately and are not scored**,
for two different reasons:

- `macro` is a real move with a real cause that is simply not about this
  commodity. Scoring it as a false alarm would punish the detector for a
  question it was never asked; scoring it as correct would overstate what a
  commodity-specific alert means. The cross-commodity and factor-model layers
  exist to handle these days, and the honest treatment is to report the share.
- `nothing_found` is a failure of the search, not of the detector. It is
  heavily biased by date: the news index this project uses reaches back only to
  2017, and general web search for a specific commodity date years ago is thin.
  **Expect `nothing_found` to rise sharply for older dates, and do not read
  that as the detector getting worse with age.**

Report all five counts. A precision figure quoted without the
`nothing_found` share beside it is not interpretable.

## Blindness

The labeller must not look at what the pipeline decided for that date before
labelling it. For most sampled days no pipeline output exists at all, since the
pipeline has been run on roughly thirty dates and the detector has flagged over
two thousand. Where an output does exist, label the date first and compare
afterwards.

## Who may label

Anyone may **propose** a label. A proposed label is not a verified one.

A machine-proposed label is marked `proposed_by: machine` and is never
reported as a verified label, never aggregated into a published precision
figure on its own, and never described as checked. A person confirming or
overturning it records their own name in `confirmed_by`. Only rows with a
`confirmed_by` entry count towards a published figure.

This is the same discipline the project applies to its own outputs: a reason
is not accepted because something plausible was produced, but because the
quote was located in the source.
