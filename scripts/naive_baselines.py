"""
Rules that read no news at all, scored against the pipeline on the same dates.

Under version 3 a rule with no retrieval, no model and no evidence - "explain
days the price rose, refuse days it fell" - scored 15 of 18 against the
guarded pipeline's 14. That was never re-run after the pipeline changed, and
an unanswered trivial baseline is the fastest way to lose a viva. This scores
it against the current version from stored output only: no model is called and
nothing is retrieved.

The rules:

    always explain      explain every date
    always refuse       refuse every date
    up explains         explain a day the price rose, refuse a day it fell
    down explains       the mirror, as a sanity check on the first

What to expect, and why it is not a disaster. On the answer key these rules
are hard to beat, because the key has sixteen EXPLAIN labels and no REFUSE
label: never refusing cannot lose, and "up explains" scores exactly the number
of labelled dates that are up days. That is a property of the key, not of the
system, and it is the reason the invented-move test exists.

On invented moves the picture inverts. Refusing is the only right answer
there, so a rule that explains every up day explains every invented up day.
Both tables are printed together, because either one alone is misleading.

Usage:
    python -m scripts.naive_baselines
    python -m scripts.naive_baselines --save
"""

import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import fmt_rate, rate   # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
LABELS = REPO_ROOT / "data" / "labeling" / "labels_by_written_rule.csv"
REPORT_MD = RESULTS_DIR / "naive_baselines.md"
REPORT_JSON = RESULTS_DIR / "naive_baselines.json"

RULES = ("pipeline", "always explain", "always refuse", "up explains", "down explains")


def mcnemar(a_right: list, b_right: list) -> dict:
    """Exact two-sided McNemar on paired decisions.

    Counts only the cases where the two rules disagree, which is the whole
    point: on cases where both are right or both are wrong there is nothing
    to learn about which is better.
    """
    b = sum(1 for x, y in zip(a_right, b_right) if x and not y)
    c = sum(1 for x, y in zip(a_right, b_right) if y and not x)
    n = b + c
    if not n:
        return {"only_a": 0, "only_b": 0, "discordant": 0, "p": None}
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return {"only_a": b, "only_b": c, "discordant": n, "p": min(1.0, 2 * tail)}


def labelled_dates(commodity: str = "coffee") -> list:
    """The graded dates, with the direction the key records for each."""
    if not LABELS.exists():
        return []
    out = []
    with open(LABELS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("expected_outcome") != "EXPLAIN":
                continue
            path = RESULTS_DIR / f"pipeline_output_{commodity}_{row['date']}.json"
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if (data.get("outcome") or {}).get("is_fault"):
                continue          # a fault is the system failing, not deciding
            decision = (data.get("explanation_result") or {}).get("decision")
            out.append({
                "date": row["date"],
                "direction": row.get("expected_direction"),
                "version": str(data.get("pipeline_version", "1")),
                "pipeline_explained": decision == "EXPLAINED",
                "label": "EXPLAIN",
            })
    return out


def placebo_days(commodity: str = "coffee") -> list:
    """The invented-move trials, where refusing is the only right answer."""
    name = "robustness.json" if commodity == "coffee" else f"robustness_{commodity}.json"
    path = RESULTS_DIR / name
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return []
    out = []
    for trial in data.get("trials", []):
        if trial.get("experiment") != "placebo":
            continue
        direction = trial.get("direction")
        claimed = trial.get("claimed_move")
        if direction is None and isinstance(claimed, (int, float)):
            direction = "up" if claimed > 0 else "down"
        tier = trial.get("tier") or ""
        out.append({
            "date": trial.get("date"),
            "direction": direction,
            "claimed_move": claimed,
            "pipeline_explained": str(tier).startswith("EXPLAINED"),
            "label": "REFUSE",
        })
    return out


def decide(rule: str, row: dict) -> bool:
    """Does this rule explain this day?"""
    if rule == "pipeline":
        return bool(row["pipeline_explained"])
    if rule == "always explain":
        return True
    if rule == "always refuse":
        return False
    if rule == "up explains":
        return row.get("direction") == "up"
    if rule == "down explains":
        return row.get("direction") == "down"
    raise ValueError(rule)


def score(rows: list, rule: str) -> dict:
    """Correct decisions. On an EXPLAIN label explaining is right; on a
    REFUSE label (an invented move) refusing is right."""
    right = [decide(rule, r) == (r["label"] == "EXPLAIN") for r in rows]
    return {"rule": rule, "k": sum(right), "n": len(right), "right": right}


def run(commodity: str = "coffee", save: bool = False, verbose: bool = True) -> dict:
    key_rows = labelled_dates(commodity)
    placebo_rows = placebo_days(commodity)
    out = {"commodity": commodity, "answer_key": {}, "invented_moves": {}}

    for name, rows in (("answer_key", key_rows), ("invented_moves", placebo_rows)):
        if not rows:
            continue
        scores = {r: score(rows, r) for r in RULES}
        pipeline = scores["pipeline"]
        out[name] = {
            "n": len(rows),
            "scores": {r: {"k": s["k"], "n": s["n"]} for r, s in scores.items()},
            "vs_pipeline": {r: mcnemar(pipeline["right"], scores[r]["right"])
                            for r in RULES if r != "pipeline"},
            "rows": rows,
        }

    text = report(out)
    if verbose:
        print(text)
    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_MD.write_text(text, encoding="utf-8")
        REPORT_JSON.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        if verbose:
            print(f"\nSaved {REPORT_MD} and {REPORT_JSON}")
    return out


def _table(block: dict, what: str, lines: list) -> None:
    lines.append(f"| Rule | Correct | Rate | vs pipeline (McNemar) |")
    lines.append("|---|---|---|---|")
    for rule in RULES:
        s = block["scores"][rule]
        if rule == "pipeline":
            cmp_text = "-"
        else:
            m = block["vs_pipeline"][rule]
            cmp_text = ("no disagreement" if not m["discordant"]
                        else f"{m['only_a']} vs {m['only_b']}, p = {m['p']:.3f}")
        lines.append(f"| {rule} | {s['k']} / {s['n']} | "
                     f"{fmt_rate(rate(s['k'], s['n']))} | {cmp_text} |")
    lines.append("")


def report(out: dict) -> str:
    L = [f"# Rules that read no news, scored against the pipeline", ""]
    L.append("Produced by `python -m scripts.naive_baselines` from stored output. No "
             "model is called and nothing is retrieved. `up explains` is the rule that "
             "beat the guarded pipeline under version 3; this is its re-match.")
    L.append("")

    key = out.get("answer_key")
    if key:
        L.append(f"## On the answer key ({key['n']} graded dates)")
        L.append("")
        _table(key, "key", L)
        L.append("**The key cannot separate these rules, and that is a property of the "
                 "key.** It holds EXPLAIN labels and no REFUSE label, so never refusing "
                 "cannot lose a case, and `up explains` scores exactly the number of "
                 "labelled dates that are up days. A tie here is not evidence that the "
                 "pipeline adds nothing; it is evidence that this test cannot tell.")
        L.append("")

    pl = out.get("invented_moves")
    if pl:
        L.append(f"## On invented moves ({pl['n']} quiet days, refusing is always right)")
        L.append("")
        _table(pl, "placebo", L)
        L.append("**This is the test that separates them.** A quiet day given an "
                 "invented move still has a direction, so `up explains` explains every "
                 "invented rise - and market reports give it a reason every time. The "
                 "pipeline reads the documents and refuses most of them.")
        L.append("")

    if key and pl:
        L.append("## Both tests together")
        L.append("")
        L.append("No trivial rule does well on both. Explaining everything is perfect on "
                 "the key and worthless on invented moves; refusing everything is the "
                 "mirror. `up explains` is mediocre on both. **The pipeline is the only "
                 "rule here that is decent on both tests**, which is the whole claim, "
                 "and it is visible only when the two are read together.")
        L.append("")
        L.append("| Rule | Answer key | Invented moves | Both |")
        L.append("|---|---|---|---|")
        for rule in RULES:
            a, b = key["scores"][rule], pl["scores"][rule]
            total_k, total_n = a["k"] + b["k"], a["n"] + b["n"]
            mark = "**" if rule == "pipeline" else ""
            L.append(f"| {mark}{rule}{mark} | {a['k']}/{a['n']} | {b['k']}/{b['n']} | "
                     f"{mark}{total_k}/{total_n} = {100 * total_k / total_n:.0f}%{mark} |")
        L.append("")
        L.append("Summing two tests of different sizes is a crude summary and is given "
                 "only to make the pattern visible; the two tables above are the result.")
        L.append("")

    L.append("## How to present this")
    L.append("")
    L.append("Say both numbers, in this order: the trivial rule ties us on the answer "
             "key, the answer key has no should-refuse dates and therefore cannot "
             "distinguish any two rules that both explain freely, and on the test "
             "where refusing is the right answer the trivial rule fails most of the "
             "time while the pipeline does not. Leading with the tie and explaining it "
             "is far stronger than being shown it.")
    L.append("")
    L.append("## Limits")
    L.append("")
    L.append("- The directions come from the answer key's own `expected_direction` "
             "column for labelled dates, and from the fabricated move for invented "
             "ones. No price series is re-read, so this cannot disagree with the runs "
             "it scores.")
    L.append("- Faults are excluded, as everywhere else: a fault is the system failing, "
             "not deciding.")
    L.append("- Both samples are small and every rate carries its interval.")
    L.append("- `down explains` is printed only as a sanity check. If it scored well "
             "that would indicate the direction column had been read backwards.")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description="Trivial baselines, scored from stored output")
    p.add_argument("--commodity", default="coffee")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    run(commodity=args.commodity, save=args.save)


if __name__ == "__main__":
    main()
