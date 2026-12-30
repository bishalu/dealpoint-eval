"""The versions that use no tools: A and A1 search once, W reads the whole agreement."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from agent_fakes import CASE, DOC, GLM, INVALID, QUESTION, REAL_QUOTE, StubRetriever, answer

from dealpoint.agent.harness import CURRENT
from dealpoint.agent.prompts import question_spec_block, system_prompt
from dealpoint.agent.session import shown_question
from dealpoint.agent.skill import notes_block
from dealpoint.agent.versions import build_version_retriever, run_version
from dealpoint.config import ARMS
from dealpoint.eval import run as runner
from dealpoint.eval.cases import load_case_set, resolve_document_id, resolve_question
from dealpoint.eval.query_writer import QueryError, load_queries
from dealpoint.eval.scorers import gold_seen
from dealpoint.llm.client import ApiError, FakeClient, ScriptedTurn


class Search(StubRetriever):
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, agreement_id, query, k=5):
        self.queries.append(query)
        return super().search(agreement_id, query, k)


def run(arm: str, *turns: ScriptedTurn, doc=DOC):
    client, search = FakeClient(list(turns) or [answer(REAL_QUOTE)]), Search()
    finding, record = run_version(arm, CASE, doc, search, client, QUESTION, GLM)
    return finding, record, client, search


def test_a1_searches_once_with_the_saved_query(saved_queries):
    finding, record, client, search = run("A1")
    query = load_queries()[QUESTION.id]
    assert search.queries == [query] != [QUESTION.canonical_query]
    assert record.trajectory[0].args["query"] == query
    assert (record.status, record.arm, len(client.calls)) == ("ANSWERED", "A1", 1)
    assert finding is not None


def test_a_still_searches_with_the_prepared_text(saved_queries):
    _, _, client_a, search = run("A")
    assert search.queries == [QUESTION.canonical_query]
    # With the same passages found, the notes are all that A1's request has and A's has not.
    _, _, client_a1, _ = run("A1")
    (a,), (a1,) = client_a.calls, client_a1.calls
    notes = "\n\n" + notes_block(QUESTION.id)
    text, text_a1 = (call["messages"][0]["content"][0].pop("text") for call in (a, a1))
    assert notes in text_a1 and text_a1.replace(notes, "") == text
    assert a == a1


def test_a1_uses_both_kinds_of_search():
    assert type(build_version_retriever("A1", dense=StubRetriever())) is type(
        build_version_retriever("E", dense=StubRetriever())
    )
    assert type(build_version_retriever("A1", dense=StubRetriever())) is not type(
        build_version_retriever("A", dense=StubRetriever())
    )


def test_a1_without_its_query_is_an_error_and_not_an_empty_search(monkeypatch, tmp_path):
    monkeypatch.setattr("dealpoint.eval.query_writer.MODEL_QUERIES_PATH", tmp_path / "none.json")
    with pytest.raises(QueryError, match="missing"):
        run("A1")


def test_a_run_of_a1_without_its_queries_stops_before_any_case(monkeypatch, tmp_path):
    monkeypatch.setattr("dealpoint.eval.query_writer.MODEL_QUERIES_PATH", tmp_path / "none.json")
    monkeypatch.setattr("dealpoint.corpus.retrievers.index_version", lambda: "index")
    monkeypatch.setattr("dealpoint.eval.spend.per_case_usd", lambda *_, **__: (0.0, "test"))
    out = tmp_path / "out"
    with pytest.raises(QueryError):
        runner.run_eval_set("dev", "A1", GLM, case_rows=[{"case_id": "c"}], out_dir=out)
    assert list(out.iterdir()) == []


def test_w_sends_the_whole_agreement_first_and_the_question_after_it():
    finding, record, client, search = run("W")
    (call,) = client.calls
    system, user = call["messages"]
    (block,) = system["content"]
    assert block["text"].startswith(system_prompt())
    assert block["text"].endswith(DOC.text)
    assert block["cache_control"]
    shown = shown_question(QUESTION, CASE["case_id"], CURRENT)
    assert user["content"].startswith(question_spec_block(shown, whole_clause=True))
    assert json.dumps(call["messages"]).count(DOC.text) == 1
    assert QUESTION.gloss not in block["text"]
    assert call["tools"] is None
    assert search.queries == []
    assert finding is not None and record.status == "ANSWERED"


def test_two_questions_about_one_agreement_share_everything_but_the_question():
    client = FakeClient([answer(REAL_QUOTE)] * 2)
    other = replace(QUESTION, gloss="Another question?")
    for question in (QUESTION, other):
        run_version("W", CASE, DOC, None, client, question, GLM)
    first, second = (call["messages"] for call in client.calls)
    assert first[0] == second[0]
    assert first[1] != second[1]


def test_the_record_of_w_says_that_the_whole_text_was_shown():
    _, record, _, _ = run("W")
    (shown,) = record.trajectory
    assert (shown.tool, shown.char_ranges) == ("whole_agreement", [(0, len(DOC.text))])
    assert record.usage.tool_calls == 0
    case = {**CASE, "case_set": "test", "gold_spans": [{"start": 0, "end": len(DOC.text)}]}
    assert gold_seen(case, None, record, DOC.text) is True


def test_w_ends_like_the_other_versions_that_answer_once():
    _, record, client, _ = run("W", INVALID, answer(REAL_QUOTE))
    assert record.status == "ANSWERED" and len(client.calls) == 2
    _, record, _, _ = run("W", INVALID, INVALID)
    assert record.failure_reason == "schema_invalid_after_retry"
    _, record, _, _ = run("W", *[ScriptedTurn(error=ApiError("down"))] * 4)
    assert (record.status, record.provider_failure) == ("EXECUTION_FAILED", True)


def test_w_reads_a_redacted_agreement_without_the_removed_clause(require_derived_data):
    from dealpoint.corpus.document import load_document

    cases = [case for case in load_case_set("counterfactual") if case["kind"] == "redacted"]
    assert cases
    for case in cases:
        redacted, original = (
            load_document(name).text for name in (resolve_document_id(case), case["agreement_id"])
        )
        assert len(redacted) < len(original)
        client = FakeClient([answer(REAL_QUOTE)])
        doc = load_document(resolve_document_id(case))
        run_version("W", case, doc, None, client, resolve_question(case), GLM)
        sent = client.calls[0]["messages"][0]["content"][0]["text"]
        assert sent.endswith(redacted) and original not in sent


@pytest.mark.parametrize("arm", ARMS)
def test_every_version_is_asked_for_the_whole_deciding_clause(arm, saved_queries):
    client = FakeClient([answer(REAL_QUOTE)] * 5)
    question = resolve_question({"question_id": QUESTION.id})
    run_version(arm, CASE, DOC, Search(), client, question, GLM)
    assert "Quote the whole clause that decides" in json.dumps(client.calls[0]["messages"])


@pytest.mark.parametrize("arm", ["A1", "E1", "E", "W"])
def test_the_notes_reach_the_model_once(arm, saved_queries):
    client = FakeClient([answer(REAL_QUOTE)] * 5)
    run_version(arm, CASE, DOC, Search(), client, QUESTION, GLM)
    sent = "".join(json.dumps(m, ensure_ascii=False) for m in client.calls[0]["messages"])
    assert sent.count(json.dumps(notes_block(QUESTION.id), ensure_ascii=False)[1:-1]) == 1


@pytest.mark.parametrize("arm", ["A", "B", "C", "D"])
def test_the_other_versions_do_not_get_the_notes(arm, saved_queries):
    client = FakeClient([answer(REAL_QUOTE)] * 5)
    run_version(arm, CASE, DOC, Search(), client, QUESTION, GLM)
    assert "Notes on this question" not in json.dumps(client.calls[0]["messages"])
