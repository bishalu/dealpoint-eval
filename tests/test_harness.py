"""The settings that all versions share, and the label that keeps old and new runs apart."""

from __future__ import annotations

import hashlib
import json

import pytest
from agent_fakes import (
    CASE,
    CUT_OFF,
    DOC,
    DONE_SEARCHING,
    GLM,
    INVALID,
    QUESTION,
    REAL_QUOTE,
    StubRetriever,
    answer,
    search,
)

from dealpoint.agent.graph import run_graph
from dealpoint.agent.harness import HARNESS_1, HARNESS_2, harness_version
from dealpoint.agent.loop import run_agent
from dealpoint.agent.pipeline import run_pipeline
from dealpoint.eval.paired_comparison import compare
from dealpoint.llm.client import ApiError, FakeClient, ScriptedToolCall, ScriptedTurn

LOOPS = pytest.mark.parametrize("loop", [run_agent, run_graph])


def run(loop, *turns, harness=HARNESS_2, model=GLM):
    client = FakeClient(list(turns))
    _, record = loop(CASE, DOC, StubRetriever(), client, QUESTION, model, harness=harness)
    return record, client


@LOOPS
def test_a_cut_off_tool_step_is_asked_for_again_with_more_room(loop):
    record, client = run(loop, CUT_OFF, search(), DONE_SEARCHING, answer(REAL_QUOTE))
    assert len(record.trajectory) == 1
    assert record.status == "ANSWERED"
    assert record.harness_steps == {"cut_off_step_repeated": 1}
    first, second = client.calls[:2]
    assert second["messages"] == first["messages"]
    assert second["max_tokens"] == 2 * first["max_tokens"]


@LOOPS
def test_a_cut_off_step_is_given_up_on_the_record(loop):
    record, client = run(loop, CUT_OFF, CUT_OFF, CUT_OFF, answer(REAL_QUOTE))
    assert record.status == "ANSWERED"
    assert record.harness_steps == {"cut_off_step_repeated": 2, "cut_off_step_dropped": 1}
    assert [call["max_tokens"] for call in client.calls] == [1000, 2000, 4000, 4000]


@LOOPS
def test_a_tool_call_that_lost_its_arguments_to_the_limit_is_not_run(loop):
    broken = ScriptedTurn(
        tool_calls=[ScriptedToolCall("search_agreement", {})], finish_reason="length"
    )
    record, _ = run(loop, broken, search(), DONE_SEARCHING, answer(REAL_QUOTE))
    assert [step.args for step in record.trajectory] == [{"query": "q0"}]


def test_harness_1_still_takes_a_cut_off_step_for_finished_searching():
    record, client = run(run_agent, CUT_OFF, answer(REAL_QUOTE), harness=HARNESS_1)
    assert record.trajectory == []
    assert record.harness_steps == {}
    assert [call["max_tokens"] for call in client.calls] == [300, 1200]


@pytest.mark.parametrize(
    ("loop", "turns", "requests", "saved_record"),
    [
        (run_pipeline, [INVALID, answer(REAL_QUOTE)], "705e4991784150f6", "247cf2223c78e9ec"),
        (
            run_agent,
            [search(2), DONE_SEARCHING, INVALID, answer(REAL_QUOTE)],
            "ed4540dd585c27c1",
            "62db571824a8f7db",
        ),
    ],
)
def test_harness_1_sends_and_saves_exactly_what_it_always_did(loop, turns, requests, saved_record):
    """The hashes cover every argument of every request, and the whole record but its times."""
    record, client = run(loop, *turns, harness=HARNESS_1)
    saved = record.model_dump()
    saved["wall_ms"] = saved["usage"]["wall_ms"] = 0
    for step in saved["trajectory"]:
        step["t_ms"] = 0

    def digest(value) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]

    assert digest(client.calls) == requests
    assert digest(saved) == saved_record


def test_an_answer_cut_off_by_the_limit_gets_more_room():
    record, client = run(run_pipeline, CUT_OFF, answer(REAL_QUOTE))
    assert record.status == "ANSWERED"
    assert [call["max_tokens"] for call in client.calls] == [4000, 8000]
    assert "token limit" in client.calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize("loop", [run_pipeline, run_agent, run_graph])
def test_every_version_limits_hidden_reasoning_alike(loop):
    turns = (
        [DONE_SEARCHING, answer(REAL_QUOTE)] if loop is not run_pipeline else [answer(REAL_QUOTE)]
    )
    _, client = run(loop, *turns)
    # This model refuses to turn its reasoning off, so the least it accepts is asked for.
    assert [call["extra_body"] for call in client.calls] == [
        {"reasoning": {"effort": "low"}} for _ in turns
    ]
    _, client = run(loop, *turns, model="anthropic/claude-haiku-4.5")
    assert {call["extra_body"] for call in client.calls} == {None}
    if loop is not run_graph:
        _, client = run(loop, *turns, harness=HARNESS_1)
        assert {call["extra_body"] for call in client.calls} == {None}


class Rejected(Exception):
    status_code = 400


@pytest.mark.parametrize(
    ("error", "expected"),
    [(ApiError("down"), True), (Rejected("bad request"), False), (ValueError("a bug"), False)],
    ids=["outage", "rejected request", "our own fault"],
)
def test_only_the_services_own_failures_are_marked_as_such(error, expected):
    record, _ = run(run_agent, *[ScriptedTurn(error=error)] * 4)
    assert record.status == "EXECUTION_FAILED"
    assert record.provider_failure is expected


def test_rows_saved_before_the_label_existed_belong_to_harness_1():
    assert harness_version({"case_id": "c"}) == 1
    assert harness_version({"case_id": "c", "harness_version": 2}) == 2


def _leg(name: str, harness: int | None) -> dict:
    case = {"case_id": "c", "case_set": "test", "agreement_id": "d"}
    scores = {"answer_correct": True, "citation_verbatim": True, "citation_gold_overlap": True}
    row = {"case_id": "c", "record": {"status": "ANSWERED"}, "scores": scores}
    if harness is not None:
        row["harness_version"] = harness
    return {"name": name, "cases": [case], "rows": [row]}


def test_runs_on_different_harnesses_cannot_be_compared():
    assert compare(_leg("A", 2), _leg("B", 2))["n_shared"] == 1
    assert compare(_leg("A", None), _leg("B", 1))["n_shared"] == 1
    with pytest.raises(ValueError, match="different harness versions"):
        compare(_leg("A", None), _leg("B", 2))
