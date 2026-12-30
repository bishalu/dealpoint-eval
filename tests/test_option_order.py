"""The order in which the allowed answers are shown must not give away the common one."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from agent_fakes import DOC, DONE_SEARCHING, GLM, StubRetriever, answer

from dealpoint.agent.harness import HARNESS_1, HARNESS_2
from dealpoint.agent.session import shown_question
from dealpoint.agent.versions import run_version
from dealpoint.config import ARMS
from dealpoint.data.questions import QUESTION_BY_ID, QUESTION_SPEC
from dealpoint.eval.blinding import build_packet
from dealpoint.eval.cases import load_case_set
from dealpoint.eval.deepeval_adapter import row_to_test_case
from dealpoint.llm.client import FakeClient

INVALID_TWICE = [DONE_SEARCHING, answer("x"), answer("x"), answer("x"), answer("x")]


def _orders_sent(client: FakeClient, options: tuple[str, ...]) -> set[tuple[str, ...]]:
    """Every order in which a request lists the answers: in the prompt and in the schema."""
    orders = set()
    for call in client.calls:
        for message in call["messages"]:
            blocks = message["content"]
            prompt = blocks if isinstance(blocks, str) else blocks[0]["text"]
            lines = [
                line.strip().removeprefix('- "')[:-1]
                for line in prompt.splitlines()
                if '- "' in line[:5]
            ]
            if listed := tuple(line for line in lines if line in options):
                orders.add(listed)
        if call["response_format"]:
            schema = call["response_format"]["json_schema"]["schema"]
            entries = schema["properties"].get("entries")  # the weighing of version E
            enum = (entries["items"] if entries else schema)["properties"]["answer"]["enum"]
            orders.add(tuple(option for option in enum if option != "ABSTAIN"))
    return orders


def _run(arm, question, case_id, harness=HARNESS_2):
    client = FakeClient(INVALID_TWICE)
    _, record = run_version(
        arm, {"case_id": case_id}, DOC, StubRetriever(), client, question, GLM, harness=harness
    )
    return record, client


@pytest.mark.parametrize("question", QUESTION_SPEC, ids=lambda q: q.id)
def test_no_answer_comes_first_by_rule(question):
    n = 600
    first = Counter(
        shown_question(question, f"contract_{i}__{question.id}", HARNESS_2).options[0]
        for i in range(n)
    )
    expected = n / len(question.options)
    for option in question.options:
        assert first[option] == pytest.approx(expected, abs=0.35 * expected)


def test_the_common_answer_comes_first_in_the_development_cases_as_often_as_chance():
    cases = load_case_set("dev")
    n_first, expected = 0, 0.0
    for case in cases:
        question = QUESTION_BY_ID[case["question_id"]]
        shown = shown_question(question, case["case_id"], HARNESS_2).options
        n_first += shown[0] == case["majority_answer"]
        expected += 1 / len(shown)
    assert len(cases) == 58
    assert abs(n_first - expected) <= 8  # about two standard deviations; by rule it would be 58


@pytest.mark.parametrize("question", [QUESTION_SPEC[0], QUESTION_SPEC[1]], ids=lambda q: q.id)
def test_every_version_shows_and_records_the_same_order_everywhere(question, saved_queries):
    seen = set()
    for i in range(8):
        case_id = f"contract_{i}__{question.id}"
        shown = shown_question(question, case_id, HARNESS_2).options
        assert sorted(shown) == sorted(question.options)
        for arm in ARMS:
            record, client = _run(arm, question, case_id)
            assert _orders_sent(client, question.options) == {shown}
            assert record.options_shown == list(shown)
        seen.add(shown[0])
    assert len(seen) > 1


def test_harness_1_keeps_the_order_that_the_saved_runs_had():
    question = QUESTION_SPEC[0]
    record, client = _run("C", question, "contract_1__q01", HARNESS_1)
    assert _orders_sent(client, question.options) == {question.options}
    assert record.options_shown == []


def test_judges_see_the_order_that_the_model_saw():
    question = QUESTION_SPEC[0]
    shown = list(reversed(question.options))
    case = {"case_id": "doc__q01", "question_id": "q01", "case_set": "test", "gold_spans": []}
    row = {"record": {"status": "ANSWERED", "options_shown": shown}, "finding": None}
    assert build_packet(row, case, DOC, variant_id="v")["options"] == shown
    assert ", ".join(shown) in row_to_test_case(row, case, None)["input"]

    del row["record"]["options_shown"]
    old = build_packet(row, case, DOC, variant_id="v")["options"]
    assert json.dumps(old) == json.dumps(list(question.options))
