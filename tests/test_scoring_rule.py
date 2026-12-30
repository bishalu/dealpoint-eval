"""The rule in docs/scoring.md, case by case."""

from __future__ import annotations

import pytest

from dealpoint.agent.schema import Evidence, ExecutionRecord, Finding, TrajectoryStep, Usage
from dealpoint.corpus.document import Document
from dealpoint.eval.scorers import abstain_correct, score_case, summarise
from dealpoint.eval.scoring_rule import case_group, outcome, tally

CLAUSE = "Each share shall be converted into the right to receive $10.00 in cash, without interest."
TEXT = f"Preamble. {CLAUSE} Closing words."
DOC = Document("d", "d", TEXT, [], 0, len(TEXT))


def answerable(case_id="c1") -> dict:
    return {
        "case_id": case_id,
        "case_set": "test",
        "agreement_id": "d",
        "question_id": "q01",
        "gold_answer": "All Cash",
        "majority_answer": "All Cash",
        "gold_spans": [{"start": TEXT.index(CLAUSE), "end": TEXT.index(CLAUSE) + len(CLAUSE)}],
    }


def no_answer(kind="redacted", case_id="r1") -> dict:
    return {
        "case_id": case_id,
        "case_set": "counterfactual",
        "kind": kind,
        "agreement_id": "d",
        "question_id": "q01",
        "gold_answer": "ABSTAIN",
        "gold_spans": [],
    }


def row(case, status="ANSWERED", answer="All Cash", quotes=(CLAUSE,), forced=None) -> dict:
    """A saved row, scored by the real scorers."""
    record = ExecutionRecord(status=status, usage=Usage(cost_usd=0.01), forced_abstention=forced)
    finding = None
    if status == "ANSWERED":
        evidence = [Evidence(section_ref="1", quote=q) for q in quotes]
        finding = Finding(answer=answer, evidence=evidence, rationale="ok")
    elif status == "ABSTAINED":
        finding = Finding(answer="ABSTAIN", evidence=[], rationale="ok")
    return {
        "case_id": case["case_id"],
        "case_set": case["case_set"],
        "record": record.model_dump(),
        "scores": score_case(case, finding, record, DOC),
        "usd": 0.01,
    }


def test_right_answer_with_every_quote_real_and_one_on_the_passage_is_correct():
    case = answerable()
    assert outcome(case, row(case)) == "correct"
    assert outcome(case, row(case, quotes=(CLAUSE, "Closing words."))) == "correct"


def test_one_real_quote_plus_one_invented_quote_does_not_score():
    case = answerable()
    saved = row(case, quotes=(CLAUSE, "These words are not in the agreement."))
    assert saved["scores"]["grounded_accuracy"] is True  # the old rule gave the point
    assert outcome(case, saved) == "right_answer_bad_citation"
    assert tally([case], [saved])["correct"] == 0


def test_a_real_quote_from_the_wrong_place_does_not_score():
    case = answerable()
    assert outcome(case, row(case, quotes=("Closing words.",))) == "right_answer_bad_citation"


def test_a_wrong_answer_does_not_score_however_good_the_quote():
    case = answerable()
    assert outcome(case, row(case, answer="All Stock")) == "wrong_answer"


def test_every_unfinished_answerable_case_is_a_miss():
    cases = [answerable(f"c{i}") for i in range(4)]
    rows = [row(cases[0]), row(cases[1], "CAP_HIT"), row(cases[2], "EXECUTION_FAILED")]
    score = tally(cases, rows)  # c3 has no row at all
    assert (score["correct"], score["n_answerable"]) == (1, 4)
    assert score["correct_rate"] == score["completion_rate"] == 0.25
    ended = score["outcomes"]
    assert (ended["tool_limit"], ended["failed"], ended["missing"]) == (1, 1, 1)
    assert sum(ended.values()) == 4


def test_only_a_chosen_abstention_is_correct_on_a_no_answer_case():
    cases = [no_answer(case_id=f"r{i}") for i in range(5)]
    rows = [
        row(cases[0], "ABSTAINED"),
        row(cases[1], "ABSTAINED", forced="unrepaired_quote"),
        row(cases[2], "CAP_HIT"),
        row(cases[3], "EXECUTION_FAILED"),
        row(cases[4], "ANSWERED"),
    ]
    redacted = tally(cases, rows)["no_answer_cases"]["redacted"]
    assert (redacted["correct"], redacted["n"]) == (1, 5)
    assert redacted["outcomes"] == {
        "answered": 1,
        "chosen_abstention": 1,
        "forced_abstention": 1,
        "tool_limit": 1,
        "failed": 1,
        "missing": 0,
    }
    # The per-case score agrees with the tally.
    assert [r["scores"]["abstain_correct"] for r in rows] == [True, False, False, False, False]
    assert summarise(rows)["abstain_recall"] == {"mean": 0.2, "n": 5}


def test_a_forced_abstention_on_an_answerable_case_has_its_own_column():
    cases = [answerable("c1"), answerable("c2")]
    rows = [
        row(cases[0], "ABSTAINED"),
        row(cases[1], "ABSTAINED", forced="invalid_answer"),
    ]
    score = tally(cases, rows)
    assert score["correct"] == 0
    assert score["chosen_abstention_rate"] == score["forced_abstention_rate"] == 0.5


def test_rows_saved_before_forced_abstentions_existed_count_as_chosen():
    case = no_answer()
    saved = row(case, "ABSTAINED")
    del saved["record"]["forced_abstention"]
    assert outcome(case, saved) == "chosen_abstention"


def test_out_of_scope_cases_are_kept_apart_from_redacted_ones():
    cases = [no_answer("redacted", "r1"), no_answer("out_of_scope", "o1")]
    groups = tally(cases, [row(c, "ABSTAINED") for c in cases])["no_answer_cases"]
    assert groups["redacted"]["n"] == groups["out_of_scope"]["n"] == 1
    with pytest.raises(ValueError, match="unknown kind"):
        case_group(no_answer("something new"))


@pytest.mark.parametrize("status", ["CAP_HIT", "EXECUTION_FAILED"])
def test_an_unfinished_answerable_case_was_not_a_correct_decision_to_answer(status):
    case = answerable()
    assert abstain_correct(case, None, ExecutionRecord(status=status), TEXT) is False
    # Rows saved under the old rule say True. The summary works it out again.
    saved = row(case, status)
    saved["scores"]["abstain_correct"] = True
    assert summarise([saved])["abstain_correct"]["mean"] == 0.0


def test_results_that_do_not_match_the_assignment_are_refused():
    case = answerable()
    with pytest.raises(ValueError, match="twice"):
        tally([case], [row(case), row(case)])
    with pytest.raises(ValueError, match="not assigned"):
        tally([], [row(case)])


def test_a_trajectory_does_not_change_the_outcome():
    """Seeing the passage is not citing it."""
    case = answerable()
    saved = row(case, "CAP_HIT")
    step = TrajectoryStep(tool="search_agreement", args={}, char_ranges=[(0, len(TEXT))])
    saved["record"]["trajectory"] = [step.model_dump()]
    assert outcome(case, saved) == "tool_limit"
