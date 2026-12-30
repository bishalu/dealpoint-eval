"""Search queries that a model writes see the plain question, and nothing that gives it away."""

from __future__ import annotations

import inspect
import json

import pytest

from dealpoint.config import TOURNAMENT_QUERIES_PATH
from dealpoint.data.questions import QUESTION_SPEC
from dealpoint.eval import query_writer
from dealpoint.eval.query_writer import QueryError, generate, load_queries, main, write_queries
from dealpoint.llm.client import FakeClient, ScriptedTurn

REPLY = ScriptedTurn(content=json.dumps({"queries": ["one", "two"]}))


def test_the_model_sees_only_the_plain_question(tmp_path):
    client = FakeClient([REPLY] * len(QUESTION_SPEC))
    generate(client, "z-ai/glm-5.3-flash", tmp_path / "queries.json")
    variants = json.loads(TOURNAMENT_QUERIES_PATH.read_text(encoding="utf-8"))
    sent = [json.dumps(call, ensure_ascii=False).lower() for call in client.calls]
    assert len(sent) == len(QUESTION_SPEC)
    for question, call, text in zip(QUESTION_SPEC, client.calls, sent, strict=True):
        assert [m["content"] for m in call["messages"]] == [query_writer.PROMPT, question.gloss]
        assert question.canonical_query.lower() not in text
        assert question.maud_question.lower() not in text
        assert question.canonical_query not in variants.get(question.id, [])
        for option in question.options:
            if option.lower() not in question.gloss.lower() and len(option) > 4:
                assert option.lower() not in text


def test_the_writer_cannot_be_given_a_case():
    assert list(inspect.signature(write_queries).parameters) == [
        "client",
        "model",
        "plain_question",
    ]
    assert query_writer.plain_questions() == {q.id: q.gloss for q in QUESTION_SPEC}


def test_saved_queries_carry_where_they_came_from_and_load_by_question(tmp_path):
    path = tmp_path / "queries.json"
    saved = generate(FakeClient([REPLY] * len(QUESTION_SPEC)), "some/model", path)
    assert saved["model"] == "some/model"
    assert saved["prompt_hash"] == query_writer.prompt_hash()
    assert saved["generated_at"][:2] == "20"
    assert load_queries(path)[QUESTION_SPEC[0].gloss] == ["one", "two"]


def test_queries_from_another_prompt_are_refused(tmp_path, monkeypatch):
    path = tmp_path / "queries.json"
    generate(FakeClient([REPLY] * len(QUESTION_SPEC)), "some/model", path)
    monkeypatch.setattr(query_writer, "PROMPT", "Another prompt.")
    with pytest.raises(QueryError, match="another prompt"):
        load_queries(path)


@pytest.mark.parametrize("content", ["", "no JSON", '{"queries": "one"}', '{"queries": []}', "{}"])
def test_an_unusable_reply_saves_nothing(tmp_path, content):
    path = tmp_path / "queries.json"
    with pytest.raises(QueryError):
        generate(FakeClient([ScriptedTurn(content=content)]), "some/model", path)
    assert not path.exists()


def _no_client(**_):
    raise AssertionError("a model client was made")


@pytest.fixture
def prices(monkeypatch):
    table = {"z-ai/glm-5.3-flash": {"prompt": 1e-7, "completion": 3e-7}}
    monkeypatch.setattr(query_writer, "fetch_prices", lambda: (table, "test"))


def test_without_yes_it_only_prints_the_estimate(tmp_path, capsys, prices):
    out = tmp_path / "queries.json"
    assert main(["--out", str(out)], make_client=_no_client) == 0
    assert "at most about $0.00" in capsys.readouterr().out
    assert not out.exists()


def test_it_stops_at_the_spending_cap(tmp_path, monkeypatch, capsys, prices):
    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "0.0001")
    out = tmp_path / "queries.json"
    assert main(["--yes", "--out", str(out)], make_client=_no_client) == 1
    assert not out.exists()


def test_a_dry_run_is_free_and_needs_its_own_file(tmp_path):
    out = tmp_path / "queries.json"
    assert main(["--fake", "--out", str(out)], make_client=_no_client) == 0
    assert len(load_queries(out)) == len(QUESTION_SPEC)
    with pytest.raises(SystemExit):
        main(["--fake"], make_client=_no_client)


def test_paid_queries_are_not_overwritten(tmp_path, capsys):
    out = tmp_path / "queries.json"
    out.write_text("{}")
    assert main(["--yes", "--out", str(out)], make_client=_no_client) == 1
    assert "exists already" in capsys.readouterr().err
