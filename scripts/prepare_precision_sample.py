"""
The sheet a person needs to estimate the detector's precision.

The detector flags about one trading day in eight and most of those days carry
no label, so "when this alerts me, how often is it nothing?" has never been
answered. Answering it needs people, and this prepares their work: a random
sample of flagged days, each row carrying every piece of evidence the project
already holds, so the only thing left to do is the part that needs judgement.

Read data/labeling/PRECISION_LABELLING_RULE.md before labelling. The short
version: searching the news and marking a day real whenever a reason turns up
returns about 100% by construction, because market reports give a reason every
day - this project measured that, at 8 of 12 on days when nothing happened.
The rule separates an attested event from a market narrative, and that
distinction is the whole exercise.

Columns written from data, no judgement needed:

    pct_move, cumulative_pct_move, z_score, cumulative_z, anomaly_type
    contract_switch        a roll shows a move no contract made
    price_not_positive     a percentage change through zero has no meaning
    in_cited_event         the event window this day falls inside, if any
    other_markets_flagged  how many of the other four flagged the same day
    factor_class           the factor model's verdict, where it has run
    numeraire_reading      whether the move survived translation
    fwd_5d, fwd_20d        what followed, for context

Columns for the labeller:

    verdict          one of: attested, narrative_only, macro, artefact,
                     nothing_found
    event            what happened, in a few words, if attested
    source_url       where that is reported
    proposed_by      machine, or a person's name
    confirmed_by     a person's name. ONLY rows with this count.
    notes

Sampling is uniform at random within each commodity. It is deliberately NOT
weighted towards large moves: a sample of the biggest flags would return a
flattering precision figure that says nothing about the eight days in ten that
are not dramatic.

Usage:
    python -m scripts.prepare_precision_sample --n 60
    python -m scripts.prepare_precision_sample --n 100 --seed 11
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config.commodities import COMMODITIES, get_commodity   # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
OUT_CSV = REPO_ROOT / "data" / "labeling" / "precision_sample.csv"
RULE = REPO_ROOT / "data" / "labeling" / "PRECISION_LABELLING_RULE.md"
MACRO_OTHERS = 2          # other markets flagging the same day to call it macro


def load(key: str) -> pd.DataFrame:
    path = RESULTS_DIR / get_commodity(key).anomalies_file
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def flagged_dates(key: str) -> set:
    df = load(key)
    return set(df.loc[df["anomaly_flag"].fillna(False).astype(bool), "date"])


def factor_classes(key: str) -> dict:
    path = RESULTS_DIR / f"{key}_factor_adjusted.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "factor_class" not in df.columns:
        return {}
    df["date"] = pd.to_datetime(df["date"])
    return dict(zip(df["date"], df["factor_class"].fillna("")))


def numeraire_readings(key: str) -> dict:
    path = RESULTS_DIR / f"{key}_numeraire.json"
    if not path.exists():
        return {}
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return {pd.Timestamp(r["date"]): r.get("reading", "") for r in rows if r.get("date")}


def build(keys: list, n: int, seed: int) -> list:
    rng = random.Random(seed)
    others = {k: flagged_dates(k) for k in keys}
    per = max(1, n // max(1, len(keys)))
    out = []
    for key in keys:
        cfg = get_commodity(key)
        df = load(key)
        price = df["price"].astype(float)
        move = price.pct_change() * 100
        fwd5 = (price.shift(-5) / price - 1) * 100
        fwd20 = (price.shift(-20) / price - 1) * 100
        switch = (df["contract_switch"].fillna(False).astype(bool)
                  if "contract_switch" in df.columns
                  else pd.Series(False, index=df.index))
        bad_price = (price <= 0) | (price.shift() <= 0)
        flagged = df["anomaly_flag"].fillna(False).astype(bool)
        fclass = factor_classes(key)
        numer = numeraire_readings(key)

        event_of = {}
        for event in cfg.known_events:
            window = (df["date"] >= event[1]) & (df["date"] <= event[2])
            for d in df.loc[window, "date"]:
                event_of[d] = event[0]

        rows = list(df.index[flagged])
        rng.shuffle(rows)
        for i in rows[:per]:
            day = df.loc[i, "date"]
            n_others = sum(1 for o in keys if o != key and day in others[o])
            # Pre-fill only the verdicts that need no judgement at all.
            proposed = ""
            if bool(switch.iloc[i]) or bool(bad_price.iloc[i]):
                proposed = "artefact"
            out.append({
                "commodity": key,
                "date": day.date().isoformat(),
                "pct_move": None if pd.isna(move.iloc[i]) else round(float(move.iloc[i]), 2),
                "cumulative_pct_move": (None if "cumulative_return" not in df.columns
                                        or pd.isna(df.loc[i, "cumulative_return"])
                                        else round(100 * float(df.loc[i, "cumulative_return"]), 2)),
                "z_score": None if pd.isna(df.loc[i, "z_score"]) else round(float(df.loc[i, "z_score"]), 2),
                "cumulative_z": (None if pd.isna(df.loc[i, "cumulative_z_score"])
                                 else round(float(df.loc[i, "cumulative_z_score"]), 2)),
                "anomaly_type": df.loc[i, "anomaly_type"],
                "contract_switch": bool(switch.iloc[i]),
                "price_not_positive": bool(bad_price.iloc[i]),
                "in_cited_event": event_of.get(day, ""),
                "other_markets_flagged": n_others,
                "looks_macro": n_others >= MACRO_OTHERS,
                "factor_class": fclass.get(day, ""),
                "numeraire_reading": numer.get(day, ""),
                "fwd_5d_pct": None if pd.isna(fwd5.iloc[i]) else round(float(fwd5.iloc[i]), 2),
                "fwd_20d_pct": None if pd.isna(fwd20.iloc[i]) else round(float(fwd20.iloc[i]), 2),
                "verdict": proposed,
                "event": "",
                "source_url": "",
                "proposed_by": "machine" if proposed else "",
                "confirmed_by": "",
                "notes": "artefact from the price series; no research needed" if proposed else "",
            })
    out.sort(key=lambda r: (r["commodity"], r["date"]))
    return out


def summarise(rows: list) -> str:
    L = ["", "Sample composition, before any research:"]
    total = len(rows)
    pre = sum(1 for r in rows if r["verdict"])
    macro = sum(1 for r in rows if not r["verdict"] and r["looks_macro"])
    cited = sum(1 for r in rows if not r["verdict"] and not r["looks_macro"]
                and r["in_cited_event"])
    rest = total - pre - macro - cited
    L.append(f"  {total:4d} flagged days sampled")
    L.append(f"  {pre:4d} already decidable as artefacts from the price series")
    L.append(f"  {macro:4d} flagged by {MACRO_OTHERS}+ other markets the same day (likely macro)")
    L.append(f"  {cited:4d} inside a cited event window")
    L.append(f"  {rest:4d} need research  <- this is the work")
    L.append("")
    L.append("Read data/labeling/PRECISION_LABELLING_RULE.md first. Marking a day")
    L.append("real because a market report gave a reason returns about 100% and")
    L.append("measures nothing; the rule says what to do instead.")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description="Prepare the precision-labelling sheet")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--commodity", default=None)
    args = p.parse_args()
    keys = ([args.commodity] if args.commodity else
            [k for k in COMMODITIES if (RESULTS_DIR / get_commodity(k).anomalies_file).exists()])
    rows = build(keys, args.n, args.seed)
    if not rows:
        raise SystemExit("no flagged days found; run the detector first")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {OUT_CSV}: {len(rows)} rows")
    print(summarise(rows))
    if not RULE.exists():
        print(f"\nWARNING: {RULE} is missing. The sheet is not usable without it.")


if __name__ == "__main__":
    main()
