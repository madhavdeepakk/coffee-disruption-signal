"""The trivial baselines exist to be beaten, or to be reported honestly.

These tests guard the reporting, not the result: the failure mode is a report
that shows only the test the pipeline wins.
"""
import json

import pytest

from scripts import naive_baselines as nb


def _key(n_up, n_down, pipeline_explains):
    rows = []
    for i in range(n_up):
        rows.append({"date": f"2020-01-{i+1:02d}", "direction": "up",
                     "label": "EXPLAIN", "pipeline_explained": pipeline_explains[i]})
    for j in range(n_down):
        i = n_up + j
        rows.append({"date": f"2020-02-{j+1:02d}", "direction": "down",
                     "label": "EXPLAIN", "pipeline_explained": pipeline_explains[i]})
    return rows


def test_on_a_key_with_no_refuse_labels_always_explaining_cannot_lose():
    """The reason a tie on the key proves nothing."""
    rows = _key(3, 2, [True] * 5)
    assert nb.score(rows, "always explain")["k"] == 5
    assert nb.score(rows, "always refuse")["k"] == 0


def test_up_explains_scores_exactly_the_number_of_up_days():
    rows = _key(3, 2, [True] * 5)
    assert nb.score(rows, "up explains")["k"] == 3


def test_on_invented_moves_refusing_is_the_only_right_answer():
    rows = [{"date": "x", "direction": "up", "label": "REFUSE",
             "pipeline_explained": False}] * 4
    assert nb.score(rows, "always refuse")["k"] == 4
    assert nb.score(rows, "always explain")["k"] == 0
    assert nb.score(rows, "up explains")["k"] == 0


def test_mcnemar_counts_only_the_cases_where_the_rules_disagree():
    a = [True, True, False, False, True]
    b = [True, False, True, False, True]
    out = nb.mcnemar(a, b)
    assert out["only_a"] == 1 and out["only_b"] == 1
    assert out["discordant"] == 2
    assert out["p"] == pytest.approx(1.0)


def test_two_identical_rules_have_no_discordant_pairs_and_no_p_value():
    a = [True, False, True]
    out = nb.mcnemar(a, list(a))
    assert out["discordant"] == 0
    assert out["p"] is None


def test_a_fault_is_excluded_rather_than_scored(tmp_path, monkeypatch):
    """A fault is the system failing, not the system deciding, everywhere."""
    monkeypatch.setattr(nb, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(nb, "LABELS", tmp_path / "labels.csv")
    (tmp_path / "labels.csv").write_text(
        "date,expected_outcome,expected_direction\n"
        "2020-04-20,EXPLAIN,down\n2020-05-01,EXPLAIN,up\n", encoding="utf-8")
    (tmp_path / "pipeline_output_coffee_2020-04-20.json").write_text(json.dumps(
        {"pipeline_version": "11", "outcome": {"is_fault": True},
         "explanation_result": {"decision": "SYSTEM_ERROR"}}), encoding="utf-8")
    (tmp_path / "pipeline_output_coffee_2020-05-01.json").write_text(json.dumps(
        {"pipeline_version": "11", "outcome": {"is_fault": False},
         "explanation_result": {"decision": "EXPLAINED"}}), encoding="utf-8")
    rows = nb.labelled_dates("coffee")
    assert [r["date"] for r in rows] == ["2020-05-01"]


def test_the_report_never_shows_one_test_without_the_other():
    """Showing only the invented-move table would hide the tie on the key;
    showing only the key would hide what separates the rules."""
    out = {
        "commodity": "coffee",
        "answer_key": {"n": 16,
                       "scores": {r: {"k": 10, "n": 16} for r in nb.RULES},
                       "vs_pipeline": {r: {"only_a": 3, "only_b": 3,
                                           "discordant": 6, "p": 1.0}
                                       for r in nb.RULES if r != "pipeline"}},
        "invented_moves": {"n": 12,
                           "scores": {r: {"k": 10, "n": 12} for r in nb.RULES},
                           "vs_pipeline": {r: {"only_a": 8, "only_b": 1,
                                               "discordant": 9, "p": 0.039}
                                           for r in nb.RULES if r != "pipeline"}},
    }
    text = nb.report(out)
    assert "On the answer key" in text
    assert "On invented moves" in text
    assert "Both tests together" in text
    assert "cannot separate these rules" in text


def test_the_report_says_the_tie_is_a_property_of_the_key():
    out = {"commodity": "coffee",
           "answer_key": {"n": 16,
                          "scores": {r: {"k": 10, "n": 16} for r in nb.RULES},
                          "vs_pipeline": {r: {"only_a": 0, "only_b": 0,
                                              "discordant": 0, "p": None}
                                          for r in nb.RULES if r != "pipeline"}},
           "invented_moves": {}}
    text = nb.report(out)
    assert "property of the key" in text
    assert "no REFUSE label" in text
