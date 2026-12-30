"""Version A1's search text is written from what version E sees, and from nothing else."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from agent_fakes import CASE, DOC, DONE_SEARCHING, GLM, StubRetriever, answer

from dealpoint.agent.prompts import question_block
from dealpoint.agent.skill import notes_block
from dealpoint.agent.versions import run_version
from dealpoint.config import MODEL_QUERIES_PATH, TOURNAMENT_QUERIES_PATH
from dealpoint.data.questions import QUESTION_SPEC
from dealpoint.eval import query_writer
from dealpoint.eval.query_writer import QueryError, generate, load_queries, main
from dealpoint.llm import claude_cli
from dealpoint.llm.client import FakeClient, ScriptedTurn

REPLY = ScriptedTurn(content=json.dumps({"query": "one"}))


def _first_request_of_e(question) -> str:
    client = FakeClient([DONE_SEARCHING, answer("x"), *[answer("x")] * 9])
    run_version("E", CASE, DOC, StubRetriever(), client, question, GLM)
    return client.calls[0]["messages"][0]["content"][0]["text"]


def test_the_writer_sees_the_question_block_that_e_sees_and_nothing_prepared(tmp_path):
    client = FakeClient([REPLY] * len(QUESTION_SPEC))
    generate(client, "z-ai/glm-5.3-flash", tmp_path / "queries.json")
    prepared = json.loads(TOURNAMENT_QUERIES_PATH.read_text(encoding="utf-8"))
    assert len(client.calls) == len(QUESTION_SPEC)
    for question, call in zip(QUESTION_SPEC, client.calls, strict=True):
        system, shown = [message["content"] for message in call["messages"]]
        assert system == query_writer.PROMPT
        # The same lines as in E's first request. Only the order of the answers differs.
        lines = shown.splitlines()
        assert question.gloss in shown and question.maud_question in shown
        expected = f"{question_block(question)}\n\n{notes_block(question.id)}"
        assert sorted(lines) == sorted(expected.splitlines())
        assert set(lines) <= set(_first_request_of_e(question).splitlines())
        for text in (question.canonical_query, *_strings(prepared)):
            assert text in (question.gloss, question.maud_question) or text not in shown
        assert DOC.text not in shown


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value] if len(value) > 20 else []
    parts = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [text for part in parts for text in _strings(part)]


def test_the_order_the_writer_sees_does_not_depend_on_which_answer_is_common(monkeypatch):
    before = query_writer.question_texts()
    turned = tuple(replace(q, options=tuple(reversed(q.options))) for q in QUESTION_SPEC)
    monkeypatch.setattr(query_writer, "QUESTION_SPEC", turned)
    assert query_writer.question_texts() == before


def test_saved_queries_carry_where_they_came_from_and_load_by_question(tmp_path):
    path = tmp_path / "queries.json"
    saved = generate(FakeClient([REPLY] * len(QUESTION_SPEC)), "some/model", path)
    assert saved["model"] == "some/model"
    assert saved["prompt_hash"] == query_writer.prompt_hash()
    assert saved["generated_at"][:2] == "20"
    assert load_queries(path) == {question.id: "one" for question in QUESTION_SPEC}


def test_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(QueryError, match="missing"):
        load_queries(tmp_path / "none.json")


def test_queries_from_another_prompt_are_refused(saved_queries, monkeypatch):
    monkeypatch.setattr(query_writer, "PROMPT", "Another prompt.")
    with pytest.raises(QueryError, match="another prompt"):
        load_queries(saved_queries)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [("question", "Another question?", "other questions"), ("query", " ", "no query for q03")],
)
def test_a_file_that_was_edited_or_is_outdated_is_refused(saved_queries, field, value, error):
    payload = json.loads(saved_queries.read_text(encoding="utf-8"))
    payload["questions"]["q03"][field] = value
    saved_queries.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(QueryError, match=error):
        load_queries(saved_queries)


@pytest.mark.parametrize("content", ["", "no JSON", '{"query": ["one"]}', '{"query": " "}', "{}"])
def test_an_unusable_reply_saves_nothing(tmp_path, content):
    path = tmp_path / "queries.json"
    with pytest.raises(QueryError):
        generate(FakeClient([ScriptedTurn(content=content)]), "some/model", path)
    assert not path.exists()


def test_saved_queries_are_never_written_again(saved_queries):
    before = saved_queries.read_bytes()
    client = FakeClient([REPLY] * len(QUESTION_SPEC))
    with pytest.raises(QueryError, match="only once"):
        generate(client, "some/model", saved_queries)
    assert client.calls == []
    assert main([*MODEL, "--yes"], make_client=_no_client) == 1
    assert saved_queries.read_bytes() == before


MODEL = ["--model", "z-ai/glm-5.3-flash"]


def _no_client(**_):
    raise AssertionError("a model client was made")


@pytest.fixture
def prices(monkeypatch):
    table = {"z-ai/glm-5.3-flash": {"prompt": 1e-7, "completion": 3e-7}}
    monkeypatch.setattr(query_writer, "fetch_prices", lambda: (table, "test"))


def test_without_yes_it_only_prints_the_estimate(tmp_path, capsys, prices):
    out = tmp_path / "queries.json"
    assert main([*MODEL, "--out", str(out)], make_client=_no_client) == 0
    assert "at most about $0.00" in capsys.readouterr().out
    assert not out.exists()


def test_it_stops_at_the_spending_cap(tmp_path, monkeypatch, capsys, prices):
    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "0.0001")
    out = tmp_path / "queries.json"
    assert main([*MODEL, "--yes", "--out", str(out)], make_client=_no_client) == 1
    assert not out.exists()


def test_a_dry_run_is_free_and_needs_its_own_file(tmp_path):
    out = tmp_path / "queries.json"
    assert main(["--fake", "--out", str(out)], make_client=_no_client) == 0
    assert main(["--fake", "--out", str(out)], make_client=_no_client) == 1
    assert len(load_queries(out)) == len(QUESTION_SPEC)
    with pytest.raises(SystemExit):
        main(["--fake"], make_client=_no_client)
    with pytest.raises(SystemExit):
        main(["--fake", "--out", str(MODEL_QUERIES_PATH)], make_client=_no_client)


def test_the_model_has_to_be_named(tmp_path):
    with pytest.raises(SystemExit):
        main(["--yes", "--out", str(tmp_path / "queries.json")], make_client=_no_client)


def test_paid_queries_are_not_overwritten(tmp_path, capsys):
    out = tmp_path / "queries.json"
    out.write_text("{}")
    assert main([*MODEL, "--yes", "--out", str(out)], make_client=_no_client) == 1
    assert "exists already" in capsys.readouterr().err


# --- through the `claude` tool ---------------------------------------------

CLAUDE = ["--model", "claude-haiku-5-5", "--yes"]


@pytest.fixture
def claude(monkeypatch, tmp_path):
    """The tool's replies, made up. Holds the usage ledger and what it was asked."""
    monkeypatch.setattr(claude_cli, "claude_program", lambda: "/nowhere/claude")
    monkeypatch.setattr(claude_cli, "tool_version", lambda _: "9.9.9")
    monkeypatch.setattr(query_writer, "USAGE_LEDGER_PATH", tmp_path / "usage.jsonl")
    monkeypatch.setenv("MAX_CLAUDE_USAGE_USD", "1")
    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "0")
    reply = {
        "num_turns": 2,
        "structured_output": {"query": "one"},
        "modelUsage": {"claude-haiku-5-5": {"inputTokens": 9000, "costUSD": 0.001}},
    }
    monkeypatch.setattr(claude_cli.ClaudeClient, "_run", lambda *_: reply)
    return reply


def test_a_claude_model_writes_through_the_tool_and_says_how(claude, tmp_path):
    out = tmp_path / "queries.json"
    assert main([*CLAUDE, "--out", str(out)]) == 0
    saved = json.loads(out.read_text())
    assert (saved["model"], saved["effort"]) == ("claude-haiku-5-5", "medium")
    assert saved["tool_version"] == "9.9.9"
    assert load_queries(out)["q01"] == "one"
    calls = (tmp_path / "usage.jsonl").read_text().splitlines()
    assert [json.loads(call)["question_id"] for call in calls] == [q.id for q in QUESTION_SPEC]


def test_the_usage_cap_holds_for_the_writer(claude, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MAX_CLAUDE_USAGE_USD", "0.05")
    out = tmp_path / "queries.json"
    assert main([*CLAUDE, "--out", str(out)]) == 1
    assert "MAX_CLAUDE_USAGE_USD" in capsys.readouterr().err
    assert not out.exists() and not (tmp_path / "usage.jsonl").exists()


def test_a_usage_limit_saves_no_queries(claude, tmp_path, capsys):
    claude |= {"is_error": True, "result": "You've hit your limit", "api_error_status": 429}
    out = tmp_path / "queries.json"
    assert main([*CLAUDE, "--out", str(out)]) == 1
    assert "hit your limit" in capsys.readouterr().err
    assert not out.exists()


def test_the_tool_does_not_write_over_saved_queries_either(claude, tmp_path):
    out = tmp_path / "queries.json"
    out.write_text("{}")
    assert main([*CLAUDE, "--out", str(out)]) == 1
    assert out.read_text() == "{}"
    assert not (tmp_path / "usage.jsonl").exists()
