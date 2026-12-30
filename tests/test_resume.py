"""An interrupted run loses nothing, and no finished case is paid for twice."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from dealpoint.agent.harness import HARNESS_1
from dealpoint.corpus.document import Document
from dealpoint.eval import results_file
from dealpoint.eval import run as runner
from dealpoint.eval.results_file import ResultsFileError, ResumeError, read_rows, recover_rows
from dealpoint.llm.client import ApiError, FakeClient, ScriptedTurn

TEXT = "Each share shall be converted into the right to receive cash. " * 10
ANSWER = json.dumps(
    {
        "answer": "All Cash",
        "evidence": [{"section_ref": "1", "quote": TEXT[:61]}],
        "rationale": "It says so.",
    }
)
CASES = [
    {
        "case_id": f"c{i}",
        "case_set": "test",
        "agreement_id": "d",
        "question_id": "q01",
        "gold_answer": "All Cash",
        "majority_answer": "All Cash",
        "gold_spans": [{"start": 0, "end": 61}],
    }
    for i in range(5)
]
COST = 0.01


class PaidClient(FakeClient):
    """Costs a cent a call, and can lose power during a case."""

    def __init__(self, spent: list[float], interrupt_at: int | None = None) -> None:
        super().__init__([ScriptedTurn(content=ANSWER) for _ in CASES])
        self.spent = spent
        self.failing: dict[str, Exception] = {}
        self.interrupt_at = interrupt_at
        self.context: dict = {}
        self.ran: list[str] = []

    def chat(self, *args, **kwargs):
        if len(self.ran) == self.interrupt_at:
            raise KeyboardInterrupt
        self.ran.append(self.context["case_id"])
        self.spent.append(COST)
        if error := self.failing.get(self.context["case_id"]):
            raise error
        return replace(super().chat(*args, **kwargs), cost_usd=COST)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run version A for real but for the model, the agreement and the ledger."""
    spent: list[float] = []
    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "1")
    monkeypatch.setattr("dealpoint.eval.spend.realized_usd", lambda *_: sum(spent))
    monkeypatch.setattr("dealpoint.eval.spend.per_case_usd", lambda *_, **__: (COST, "test"))
    monkeypatch.setattr(runner, "_build_retriever", lambda *_: type("R", (), {"search": _none})())
    monkeypatch.setattr(
        "dealpoint.corpus.document.load_document",
        lambda _: Document("d", "d", TEXT, [], 0, len(TEXT)),
    )
    monkeypatch.setattr(results_file, "git_sha7", lambda: "aaaaaaa")

    monkeypatch.setattr("dealpoint.agent._common.API_RETRY_BASE_DELAY_S", 0)

    def start(interrupt_at=None, cases=CASES, model="m", failing=None, arm="A", **options):
        client = PaidClient(spent, interrupt_at)
        client.failing = failing or {}
        start.ran = client.ran
        return runner.run_eval_set(
            "test", arm, model, case_rows=cases, client=client, out_dir=tmp_path, **options
        )

    start.spent = spent
    start.saved = lambda: [
        json.loads(line)["case_id"]
        for path in tmp_path.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    return start


def _none(self, *args, **kwargs):
    return []


def _interrupt_after_three(run) -> None:
    with pytest.raises(KeyboardInterrupt):
        run(interrupt_at=3)
    assert run.saved() == ["c0", "c1", "c2"]


def test_a_run_stopped_after_three_cases_resumes_with_only_the_rest(run):
    _interrupt_after_three(run)
    summary = run()
    assert run.ran == ["c3", "c4"]
    assert run.saved() == ["c0", "c1", "c2", "c3", "c4"]
    assert (summary["n_cases"], summary["n_resumed"]) == (5, 3)
    assert summary["headline"]["correct"] == 5
    assert summary["realized_usd"] == pytest.approx(5 * COST)


def test_repeating_a_finished_run_pays_nothing(run):
    first = run()
    again = run()
    assert run.ran == []
    assert again["headline"] == first["headline"]


class Rejected(Exception):
    status_code = 400


@pytest.mark.parametrize("arm", ["A", "C", "E"])
def test_only_a_provider_failure_is_run_again_and_it_leaves_a_trace(run, tmp_path, arm):
    outage = {"c1": ApiError("the service is down"), "c2": Rejected("bad request")}
    first = run(failing=outage, arm=arm)
    assert first["n_to_retry"] == 1
    paid_for_c1 = run.ran.count("c1") * COST

    second = run(arm=arm)
    assert set(run.ran) == {"c1"}
    assert run.saved() == ["c0", "c1", "c2", "c3", "c4"]
    assert (second["n_retried"], second["n_to_retry"]) == (1, 0)
    (path,) = tmp_path.glob("*.jsonl")
    rows = {row["case_id"]: row for row in read_rows(path)}
    (attempt,) = rows["c1"]["earlier_attempts"]
    assert "the service is down" in attempt["failure_detail"]
    assert rows["c1"]["usd"] == pytest.approx(attempt["usd"] + run.ran.count("c1") * COST)
    assert rows["c1"]["record"]["status"] == "ANSWERED"
    assert rows["c2"]["record"]["status"] == "EXECUTION_FAILED"
    assert paid_for_c1 > 0


def test_a_provider_failure_is_run_again_at_most_twice(run):
    outage = {"c1": ApiError("the service is down")}
    for _ in range(3):
        summary = run(failing=outage)
        assert "c1" in run.ran
    assert summary["n_to_retry"] == 0
    run(failing=outage)
    assert run.ran == []


def test_harness_1_never_runs_a_saved_case_again(run):
    outage = {"c1": ApiError("the service is down")}
    run(failing=outage, harness=HARNESS_1)
    run(failing=outage, harness=HARNESS_1)
    assert run.ran == []


def test_a_run_cannot_be_continued_on_another_harness(run):
    with pytest.raises(KeyboardInterrupt):
        run(interrupt_at=3, harness=HARNESS_1)
    with pytest.raises(ResumeError, match="harness: 1 then, 2 now"):
        run()


def test_a_case_listed_twice_is_paid_for_once(run):
    summary = run(cases=[CASES[0], CASES[0], CASES[1]])
    assert run.ran == ["c0", "c1"]
    assert summary["n_cases"] == 2


def test_a_half_written_last_line_is_dropped_and_its_case_run_again(run, tmp_path):
    _interrupt_after_three(run)
    (path,) = tmp_path.glob("*.jsonl")
    path.write_bytes(path.read_bytes()[:-40])
    run()
    assert run.ran == ["c2", "c3", "c4"]
    assert run.saved() == ["c0", "c1", "c2", "c3", "c4"]


def test_a_complete_last_line_without_its_line_break_is_kept(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text('{"case_id": "c0"}\n{"case_id": "c1"}')
    assert [row["case_id"] for row in recover_rows(path)] == ["c0", "c1"]
    assert path.read_text().endswith("}\n")


def test_the_cap_reached_midway_stops_with_the_finished_rows_saved(run, monkeypatch):
    # The estimate is a cent, and each case really costs three.
    monkeypatch.setattr("dealpoint.eval.spend.realized_usd", lambda *_: 3 * sum(run.spent))
    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "0.08")
    with pytest.raises(runner.RunStoppedError, match="3 of 5 cases finished") as stopped:
        run()
    assert "MAX_OPENROUTER_SPEND_USD" in str(stopped.value)
    assert run.saved() == ["c0", "c1", "c2"]

    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "1")
    run()
    assert run.ran == ["c3", "c4"]


def test_a_small_run_does_not_start_beyond_the_cap(run, monkeypatch):
    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "0.03")
    with pytest.raises(runner.SpendCapError):
        run()
    assert run.saved() == []


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda m: m.setattr(results_file, "git_sha7", lambda: "bbbbbbb"), "commit: aaaaaaa"),
        (
            lambda m: m.setattr("dealpoint.corpus.retrievers.index_version", lambda: "other-index"),
            "search index: ",
        ),
        (lambda m: m.setattr(results_file, "digest", lambda _: "edited"), "prompt: "),
    ],
    ids=["commit", "index", "prompt"],
)
def test_resuming_with_other_settings_is_refused_and_says_what_differs(
    run, monkeypatch, change, named
):
    _interrupt_after_three(run)
    change(monkeypatch)
    with pytest.raises(ResumeError, match=named):
        run()
    assert run.ran == []
    assert run.saved() == ["c0", "c1", "c2"]


@pytest.mark.parametrize(
    ("setting", "named"),
    [("effort", "effort: medium then, high now"), ("tool_version", "claude tool: 1.0 then, 2.0")],
)
def test_a_claude_run_cannot_be_continued_with_other_settings(run, monkeypatch, setting, named):
    settings = {"effort": "medium", "tool_version": "1.0"}
    monkeypatch.setattr(results_file, "run_settings", lambda _: dict(settings))
    _interrupt_after_three(run)
    settings[setting] = {"effort": "high", "tool_version": "2.0"}[setting]
    with pytest.raises(ResumeError, match=named):
        run()
    assert run.ran == []


def test_only_claude_rows_record_effort_and_tool_version(monkeypatch):
    monkeypatch.setattr("dealpoint.llm.claude_cli.claude_program", lambda: None)

    def settings(model):
        return results_file.current_settings("A", model, "i", "c", 2)

    added = settings("claude-haiku-5-5").keys() - settings("anthropic/claude-haiku-4.5").keys()
    assert added == {"effort", "tool_version"}
    assert settings("claude-haiku-5-5")["effort"] == "medium"


def test_start_over_keeps_the_old_rows_beside_the_new_run(run, tmp_path, monkeypatch):
    _interrupt_after_three(run)
    monkeypatch.setattr(results_file, "git_sha7", lambda: "bbbbbbb")
    run(start_over=True)
    assert len(run.ran) == 5
    (kept,) = tmp_path.glob("*.jsonl.1")
    assert len(read_rows(kept)) == 3


def test_an_unfinished_run_of_another_model_is_left_alone(run):
    _interrupt_after_three(run)
    run(model="m_2")
    assert len(run.ran) == 5


def test_adding_cases_to_a_finished_run_pays_only_for_the_new_ones(run, tmp_path):
    run(cases=CASES[:2])
    with pytest.raises(KeyboardInterrupt):
        run(interrupt_at=1)
    assert not list(tmp_path.glob("*_summary.json"))  # the run is unfinished again
    run()
    assert run.ran == ["c3", "c4"]


def test_reports_refuse_a_missing_empty_or_damaged_file(tmp_path):
    path = tmp_path / "run.jsonl"
    with pytest.raises(ResultsFileError, match="missing"):
        read_rows(path)
    path.write_text("\n")
    with pytest.raises(ResultsFileError, match="empty"):
        read_rows(path)
    path.write_text('{"a": 1}\n{"a"')
    with pytest.raises(ResultsFileError, match="line 2"):
        read_rows(path)


def test_a_line_separator_inside_a_quote_does_not_split_the_row(tmp_path):
    path = tmp_path / "run.jsonl"
    row = {"quote": "one\u2028two\x85three"}
    results_file.append_row(path, row)
    assert read_rows(path) == recover_rows(path) == [row]
