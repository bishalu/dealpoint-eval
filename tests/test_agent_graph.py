"""Versions E1 and E: they always end, with real quotes or a labelled ending, and E weighs."""

from __future__ import annotations

import json
import random
from functools import partial
from types import SimpleNamespace

import pytest
from agent_fakes import (
    CASE,
    DOC,
    DONE_SEARCHING,
    GLM,
    INVALID,
    INVENTED_QUOTE,
    QUESTION,
    REAL_QUOTE,
    StubRetriever,
    answer,
    search,
    weighing,
)

from dealpoint.agent.graph import MAX_NODES, run_graph
from dealpoint.agent.loop import run_agent
from dealpoint.agent.schema import ExecutionRecord
from dealpoint.agent.versions import run_version
from dealpoint.config import ARMS, MAX_QUOTE_REPAIRS, MAX_TOOL_CALLS
from dealpoint.eval.scorers import score_case
from dealpoint.eval.scoring_rule import ending
from dealpoint.llm.client import ApiError, FakeClient, OpenRouterClient, ScriptedTurn

run_weighing = partial(run_graph, arm="E", weighs=True)


def run(*turns: ScriptedTurn, loop=run_graph):
    client = FakeClient(list(turns))
    finding, record = loop(CASE, DOC, StubRetriever(), client, QUESTION, GLM)
    return finding, record, client


@pytest.mark.parametrize(
    "turns", [[search(8), search(1)], [search(9)], [search(5), search(7)]], ids=str
)
def test_a_ninth_tool_call_leads_to_an_answer_and_is_not_run(turns):
    finding, record, client = run(*turns, answer(REAL_QUOTE))
    assert record.status == "ANSWERED"
    assert finding is not None and finding.answer == "All Cash"
    assert record.usage.tool_calls == len(record.trajectory) == MAX_TOOL_CALLS
    assert record.harness_steps == {"answered_at_tool_limit": 1}

    # Every requested call has a reply, which model services insist on.
    messages = client.calls[-1]["messages"]
    asked = [call["id"] for m in messages for call in m.get("tool_calls", [])]
    replied = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    assert asked == replied

    _, base, _ = run(*turns, loop=run_agent)
    assert base.status == "CAP_HIT"


def test_eight_tool_calls_do_not_count_as_reaching_the_limit():
    _, record, _ = run(search(8), DONE_SEARCHING, answer(REAL_QUOTE))
    assert record.status == "ANSWERED"
    assert record.harness_steps == {}


def test_an_invented_quote_goes_back_and_is_repaired():
    finding, record, client = run(
        search(), DONE_SEARCHING, answer(REAL_QUOTE, INVENTED_QUOTE), answer(REAL_QUOTE)
    )
    assert record.status == "ANSWERED"
    assert finding is not None and [e.quote for e in finding.evidence] == [REAL_QUOTE]
    assert record.harness_steps == {"quotes_returned": 1}

    previous, complaint = client.calls[-1]["messages"][-2:]
    assert INVENTED_QUOTE in previous["content"] and previous["role"] == "assistant"
    assert INVENTED_QUOTE in complaint["content"]
    assert REAL_QUOTE not in complaint["content"]
    # The check must not steer the model towards an answer.
    assert "abstain" not in complaint["content"].lower()


def test_a_quote_that_is_never_repaired_ends_in_a_labelled_abstention():
    bad = answer(INVENTED_QUOTE)
    finding, record, client = run(DONE_SEARCHING, *[bad] * (1 + MAX_QUOTE_REPAIRS))
    assert finding is not None and (finding.answer, finding.evidence) == ("ABSTAIN", [])
    assert (record.status, record.forced_abstention) == ("ABSTAINED", "unrepaired_quote")
    assert record.harness_steps == {"quotes_returned": MAX_QUOTE_REPAIRS}
    assert INVENTED_QUOTE in (record.failure_detail or "")
    assert INVENTED_QUOTE in (record.raw_final_text or "")
    assert len(client.calls) == 2 + MAX_QUOTE_REPAIRS

    redacted = {**CASE, "case_set": "counterfactual", "kind": "redacted", "gold_answer": "ABSTAIN"}
    assert score_case(redacted, finding, record, DOC)["abstain_correct"] is False
    assert ending({"record": record.model_dump()}) == "forced_abstention"


def test_two_invalid_answers_end_in_a_labelled_abstention():
    finding, record, client = run(DONE_SEARCHING, INVALID, INVALID)
    assert finding is not None and finding.answer == "ABSTAIN"
    assert (record.status, record.forced_abstention) == ("ABSTAINED", "invalid_answer")
    assert record.raw_final_text == "not JSON"
    assert len(client.calls) == 3

    _, base, _ = run(DONE_SEARCHING, INVALID, INVALID, loop=run_agent)
    assert base.status == "EXECUTION_FAILED"


def test_an_abstention_that_the_model_chose_is_not_marked_as_forced():
    chosen = json.dumps({"answer": "ABSTAIN", "evidence": [], "rationale": "Not there."})
    _, record, _ = run(DONE_SEARCHING, ScriptedTurn(content=chosen))
    assert (record.status, record.forced_abstention) == ("ABSTAINED", None)


@pytest.mark.parametrize("before", [[], [search()], [DONE_SEARCHING, answer(INVENTED_QUOTE)]])
def test_a_provider_failure_is_a_failure_and_never_an_abstention(before):
    outage = [ScriptedTurn(error=ApiError("the service is down"))] * 4
    finding, record, _ = run(*before, *outage)
    assert finding is None
    assert (record.status, record.failure_reason) == ("EXECUTION_FAILED", "api_error")
    assert record.provider_failure is True
    assert record.forced_abstention is None
    assert "the service is down" in (record.failure_detail or "")


def test_the_graph_always_ends():
    """Whatever the model does, including its worst case, which uses every node."""
    worst = [*[search(1)] * 9, answer(INVENTED_QUOTE), INVALID, *[answer(INVENTED_QUOTE)] * 2]
    _, record, client = run(*worst)
    assert record.forced_abstention == "unrepaired_quote"
    assert len(client.calls) == len(worst)

    # The same after a weighing, which is the longest path there is. Its nodes: a step and
    # its tools nine times, a draft and its check, the weighing, then as above.
    weighed = [*worst[:9], answer(REAL_QUOTE), INVALID, weighing(), *worst[9:]]
    _, record, client = run(*weighed, loop=run_weighing)
    assert record.forced_abstention == "unrepaired_quote"
    assert 2 * 9 + 2 + 1 + 4 * 2 + 3 == MAX_NODES - 1
    assert len(client.calls) == len(weighed)

    turns = [search(1), search(3), DONE_SEARCHING, INVALID, answer(INVENTED_QUOTE)]
    turns += [answer(REAL_QUOTE), ScriptedTurn(content="", finish_reason="length"), weighing()]
    for seed in range(600):
        choose = random.Random(seed)
        script = [choose.choice(turns) for _ in range(60)]
        finding, record, _ = run(*script, loop=[run_graph, run_weighing][seed % 2])
        assert record.status in ("ANSWERED", "ABSTAINED")
        assert record.usage.tool_calls <= MAX_TOOL_CALLS
        if record.status == "ANSWERED":
            assert finding is not None
            assert {e.quote for e in finding.evidence} == {REAL_QUOTE}


def test_every_model_call_adds_one_ledger_row(tmp_path, monkeypatch):
    script = [search(9), INVALID, answer(INVENTED_QUOTE), answer(REAL_QUOTE)]
    replies = iter([FakeClient([turn]).chat([], GLM) for turn in script])

    def create(**_):
        reply = next(replies)
        calls = [
            SimpleNamespace(
                id=c.id,
                function=SimpleNamespace(name=c.name, arguments=json.dumps(c.arguments)),
            )
            for c in reply.tool_calls
        ]
        message = SimpleNamespace(content=reply.content, tool_calls=calls)
        choice = SimpleNamespace(message=message, finish_reason=reply.finish_reason)
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10, cost=0.01)
        return SimpleNamespace(choices=[choice], usage=usage)

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: sdk)
    monkeypatch.setattr("dealpoint.llm.client._maybe_wrap_openai", lambda client: client)
    ledger = tmp_path / "ledger.jsonl"
    client = OpenRouterClient(api_key="not-a-key", ledger_path=ledger)

    _, record = run_graph(CASE, DOC, StubRetriever(), client, QUESTION, GLM)
    assert record.status == "ANSWERED"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert len(rows) == len(script) == len(record.finish_reasons)
    assert record.usage.cost_usd == pytest.approx(sum(row["usd"] for row in rows))


@pytest.mark.parametrize(
    ("pair", "changed"), [(("C", "E1"), ["loop", "skill"]), (("E1", "E"), ["loop"])]
)
def test_what_each_step_from_c_to_e_changes(pair, changed):
    base, other = (ARMS[arm] for arm in pair)
    assert [key for key in base if base[key] != other[key]] == changed


@pytest.mark.parametrize(
    "turns",
    [
        [search(2), DONE_SEARCHING, answer(REAL_QUOTE)],
        [DONE_SEARCHING, INVALID, answer(REAL_QUOTE)],
    ],
    ids=["answer", "one invalid answer"],
)
def test_without_a_fault_to_repair_e1_sends_exactly_what_c_sends(turns):
    finding_e1, record_e1, client_e1 = run(*turns)
    finding_c, record_c, client_c = run(*turns, loop=run_agent)
    assert client_e1.calls == client_c.calls
    assert finding_e1 == finding_c
    assert record_e1.harness_steps == record_c.harness_steps


def test_nothing_goes_to_langsmith_even_if_the_environment_turns_it_on(monkeypatch):
    from langsmith import Client, utils
    from langsmith.run_trees import RunTree

    sent = []
    for owner, name in ((Client, "create_run"), (Client, "update_run"), (RunTree, "post")):
        monkeypatch.setattr(owner, name, lambda *a, _name=name, **k: sent.append(_name))
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "not-a-key")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    utils.get_env_var.cache_clear()
    try:
        assert utils.tracing_is_enabled(), "the test must switch tracing on to prove anything"
        run(search(), DONE_SEARCHING, answer(REAL_QUOTE))
    finally:
        monkeypatch.undo()
        utils.get_env_var.cache_clear()
    assert sent == []


# --- weighing (version E) ---------------------------------------------------


def _asks_to_weigh(call: dict) -> bool:
    wanted = call["response_format"]
    return bool(wanted) and wanted["json_schema"]["name"] == "weighing"


def test_a_ninth_tool_call_still_leads_to_a_draft_a_weighing_and_an_answer():
    script = [search(9), answer(REAL_QUOTE), weighing(), answer(REAL_QUOTE)]
    finding, record, client = run(*script, loop=run_weighing)
    assert record.status == "ANSWERED"
    assert finding is not None and finding.answer == "All Cash"
    assert [_asks_to_weigh(call) for call in client.calls] == [False, False, True, False]
    assert record.harness_steps == {"answered_at_tool_limit": 1}


def test_the_weighing_covers_every_allowed_answer_and_the_record_holds_it():
    script = [DONE_SEARCHING, answer(REAL_QUOTE), weighing(), answer(REAL_QUOTE)]
    _, record, client = run(*script, loop=run_weighing)
    request = client.calls[2]["messages"][-1]["content"]
    for option in QUESTION.options:
        assert request.count(f'- "{option}"') == 1
    assert record.weighing is not None and record.weighing.error is None
    assert [entry.answer for entry in record.weighing.entries] == record.options_shown
    assert sorted(record.options_shown) == sorted(QUESTION.options)
    assert record.weighing.entries[0].wording_for == [REAL_QUOTE]
    assert client.calls[3]["messages"][-2]["content"] == script[2].content


def test_the_weighing_pushes_towards_no_answer():
    script = [DONE_SEARCHING, answer(REAL_QUOTE), weighing(), answer(REAL_QUOTE)]
    _, _, client = run(*script, loop=run_weighing)
    # The model never sees its draft again, so nothing can hold it to it or against it.
    for call in client.calls[2:]:
        assert script[1].content not in [message["content"] for message in call["messages"]]
    added = client.calls[2]["messages"][-1]["content"] + client.calls[3]["messages"][-1]["content"]
    for word in ("abstain", "draft", "previous", "reconsider", "change your", "are you sure"):
        assert word not in added.lower()


@pytest.mark.parametrize(("second", "changed"), [("All Stock", True), ("All Cash", False)])
def test_the_record_holds_the_draft_and_the_answer_and_says_whether_it_changed(second, changed):
    script = [DONE_SEARCHING, answer(REAL_QUOTE), weighing(), answer(REAL_QUOTE, choice=second)]
    finding, record, _ = run(*script, loop=run_weighing)
    saved = record.weighing
    assert saved is not None and saved.draft and saved.draft.finding
    assert saved.draft.finding.answer == "All Cash"
    assert saved.draft.finding.evidence[0].quote == REAL_QUOTE
    assert saved.first is not None and saved.first.finding == finding
    assert saved.final is not None and saved.final.finding == finding
    assert finding is not None and finding.answer == second
    assert saved.changed is changed


def test_the_answer_after_weighing_and_the_repaired_one_are_kept_apart():
    script = [DONE_SEARCHING, answer(INVENTED_QUOTE), weighing()]
    script += [answer(INVENTED_QUOTE, choice="All Stock"), answer(REAL_QUOTE, choice="All Stock")]
    finding, record, _ = run(*script, loop=run_weighing)
    saved = record.weighing
    assert saved is not None and saved.draft and saved.first and saved.final
    assert saved.draft.bad_quotes == saved.first.bad_quotes == [INVENTED_QUOTE]
    assert saved.first.finding and saved.first.finding.evidence[0].quote == INVENTED_QUOTE
    assert saved.final.finding == finding
    assert saved.final.bad_quotes == []
    assert record.harness_steps == {"quotes_returned": 1}
    row = json.loads(json.dumps(record.model_dump()))
    assert ExecutionRecord.model_validate(row).weighing == saved


def test_a_forced_abstention_is_the_final_state_and_the_earlier_ones_stay():
    script = [DONE_SEARCHING, answer(REAL_QUOTE), weighing(), INVALID, INVALID]
    finding, record, _ = run(*script, loop=run_weighing)
    assert record.forced_abstention == "invalid_answer"
    saved = record.weighing
    assert saved is not None and saved.draft and saved.first and saved.final
    assert saved.draft.finding is not None
    assert saved.first.finding is None and saved.first.error
    assert saved.final.finding == finding and finding is not None and finding.answer == "ABSTAIN"
    assert saved.changed is None


def test_an_unusable_draft_does_not_stop_the_weighing_or_use_up_a_retry():
    script = [DONE_SEARCHING, INVALID, weighing(), INVALID, answer(REAL_QUOTE)]
    _, record, _ = run(*script, loop=run_weighing)
    assert record.status == "ANSWERED"
    assert record.weighing is not None and record.weighing.draft is not None
    assert record.weighing.draft.finding is None and record.weighing.draft.error
    assert record.harness_steps == {"invalid_answer_returned": 1}


INCOMPLETE = weighing(*QUESTION.options[:-1])


def test_a_weighing_that_leaves_out_an_answer_goes_back_once():
    script = [DONE_SEARCHING, answer(REAL_QUOTE), INCOMPLETE, weighing(), answer(REAL_QUOTE)]
    _, record, client = run(*script, loop=run_weighing)
    assert QUESTION.options[-1] in client.calls[3]["messages"][-1]["content"]
    assert record.harness_steps == {"weighing_returned": 1}
    assert record.weighing is not None and len(record.weighing.entries) == len(QUESTION.options)


@pytest.mark.parametrize(
    "bad", [INCOMPLETE, INVALID, weighing(*QUESTION.options, QUESTION.options[0])], ids=str
)
def test_without_a_usable_weighing_the_draft_stands_and_the_record_says_so(bad):
    script = [DONE_SEARCHING, answer(INVENTED_QUOTE), bad, bad, answer(REAL_QUOTE)]
    _, record, client = run(*script, loop=run_weighing)
    assert record.status == "ANSWERED"
    assert record.harness_steps == {
        "weighing_returned": 1,
        "weighing_dropped": 1,
        "quotes_returned": 1,
    }
    saved = record.weighing
    assert saved is not None and saved.error and saved.entries == []
    assert saved.first == saved.draft
    assert saved.changed is None

    # From there on E does exactly what E1 does with the same draft.
    _, _, e1 = run(DONE_SEARCHING, answer(INVENTED_QUOTE), answer(REAL_QUOTE))
    assert client.calls[-1] == e1.calls[-1]


def test_a_weighing_cut_off_by_the_limit_gets_more_room():
    cut = ScriptedTurn(content='{"entries": [', finish_reason="length")
    script = [DONE_SEARCHING, answer(REAL_QUOTE), cut, weighing(), answer(REAL_QUOTE)]
    _, _, client = run(*script, loop=run_weighing)
    assert client.calls[3]["max_tokens"] == 2 * client.calls[2]["max_tokens"]
    assert "token limit" in client.calls[3]["messages"][-1]["content"]


@pytest.mark.parametrize(
    "before",
    [[], [answer(REAL_QUOTE)], [answer(REAL_QUOTE), INVALID], [answer(REAL_QUOTE), weighing()]],
    ids=["draft", "weighing", "second weighing", "answer"],
)
def test_a_service_failure_at_any_step_of_e_is_a_failure(before):
    outage = [ScriptedTurn(error=ApiError("the service is down"))] * 4
    finding, record, _ = run(DONE_SEARCHING, *before, *outage, loop=run_weighing)
    assert finding is None
    assert (record.status, record.failure_reason) == ("EXECUTION_FAILED", "api_error")
    assert record.provider_failure is True
    assert record.forced_abstention is None
    assert record.weighing is not None
    assert (record.weighing.draft is not None) == bool(before)
    assert record.weighing.final is None


@pytest.mark.parametrize("turns", [[], [search(9)], [answer(INVENTED_QUOTE)]], ids=str)
def test_e1_never_asks_for_a_weighing(turns):
    first = [] if turns and turns[0].tool_calls else [DONE_SEARCHING]
    _, record, client = run(*first, *turns, answer(REAL_QUOTE))
    assert not any(_asks_to_weigh(call) for call in client.calls)
    assert record.weighing is None
    assert "weighing" not in record.model_dump()


def test_e_sends_what_e1_sends_up_to_its_draft():
    script = [search(2), DONE_SEARCHING, answer(REAL_QUOTE)]
    _, _, e1 = run(*script)
    _, _, e = run(*script, weighing(), answer(REAL_QUOTE), loop=run_weighing)
    assert e.calls[: len(script)] == e1.calls


def test_the_version_table_decides_who_weighs():
    script = [DONE_SEARCHING, answer(REAL_QUOTE), weighing(), answer(REAL_QUOTE)]
    for arm, calls in (("E1", 2), ("E", 4)):
        client = FakeClient(script)
        run_version(arm, CASE, DOC, StubRetriever(), client, QUESTION, GLM)
        assert len(client.calls) == calls
