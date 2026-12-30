"""Cases of a Claude model side by side: nothing is mixed up, and a pause loses no row."""

from __future__ import annotations

import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest
from claude_fakes import CLAUSE, LIMIT, ClaudeRuns, case, finding

from dealpoint.config import FINAL_MODEL
from dealpoint.eval import results_file
from dealpoint.eval import run as runner
from dealpoint.eval.paired_comparison import compare
from dealpoint.eval.results_file import ResumeError, append_row
from dealpoint.eval.scorers import SCORE_FIELD_NAMES
from dealpoint.eval.scoring_rule import tally
from dealpoint.llm import claude_cli
from dealpoint.llm.client import ChatResult, FakeClient

GLM = "z-ai/glm-5.3-flash"
MISQUOTE = "Each share shall be converted into shares of Parent."


@pytest.fixture
def claude(monkeypatch, tmp_path) -> ClaudeRuns:
    return ClaudeRuns(monkeypatch, tmp_path)


def test_side_by_side_every_case_gets_one_row_and_its_own_calls(claude):
    cases = [case(n) for n in range(40)]
    for n in range(0, 40, 3):  # some cases need a second call
        claude.answers[f"c{n}"] = [finding(answer="Not allowed"), finding()]
    summary = claude.start(cases, workers=8)

    assert 2 <= claude.most_at_once <= 8
    rows = {row["case_id"]: row for row in claude.rows()}
    assert len(claude.rows()) == len(rows) == summary["n_cases"] == 40
    calls = Counter()
    for line in claude.calls():
        # The reply's length says which agreement was really sent.
        assert line["case_id"] == f"c{line['output_tokens']}"
        assert (line["arm"], line["case_set"]) == ("A", "trial")
        calls[line["case_id"]] += 1
    assert calls == {case_id: len(row["record"]["calls"]) for case_id, row in rows.items()}
    assert calls["c3"] == 2 and calls["c4"] == 1


def test_the_number_of_workers_is_a_limit(claude):
    claude.start([case(n) for n in range(12)], workers=2)
    assert claude.most_at_once == 2


def _limit_during_c2(claude: ClaudeRuns) -> list[dict]:
    """Six cases, three at a time. c2 meets the limit after one call, with c0 and c1 running."""
    reached = threading.Event()

    def after_the_limit() -> dict:
        assert reached.wait(5)
        return finding()

    def limit() -> dict:
        reached.set()
        return LIMIT

    claude.answers = {"c0": [after_the_limit], "c1": [after_the_limit], "c2": [limit]}
    cases = [case(n) for n in range(6)]
    with pytest.raises(runner.RunStoppedError) as stopped:
        claude.start(cases, "C", workers=3)
    assert "2 of 6 cases finished" in str(stopped.value)
    assert "You've hit your 5-hour limit" in str(stopped.value)
    return cases


def test_a_usage_limit_saves_the_running_cases_and_starts_no_more(claude):
    _limit_during_c2(claude)
    assert set(claude.started) == {"c0", "c1", "c2"}
    assert sorted(row["case_id"] for row in claude.rows()) == ["c0", "c1"]
    assert not list(claude.folder.glob("*_summary.json"))


def test_the_same_command_runs_only_what_is_missing(claude):
    cases = _limit_during_c2(claude)
    summary = claude.start(cases, "C", workers=3)
    assert set(claude.started) == {"c2", "c3", "c4", "c5"}
    assert sorted(row["case_id"] for row in claude.rows()) == [f"c{n}" for n in range(6)]
    assert (summary["n_cases"], summary["n_resumed"], summary["n_retried"]) == (6, 2, 0)
    assert summary["headline"]["correct"] == 6
    assert len(claude.pauses()) == 1


def test_a_pause_is_written_down_with_the_usage_that_it_lost(claude):
    earlier = {"run_id": "earlier", "case_id": "c2", "results_file": "another", "usd": 5}
    claude.ledger.write_text(json.dumps(earlier) + "\n")
    _limit_during_c2(claude)
    (pause,) = claude.pauses()
    assert pause["time"][:2] == "20"
    assert "5-hour limit" in pause["reason"]
    assert "example.com" not in json.dumps(pause)
    assert (pause["n_finished"], pause["n_cases"]) == (2, 6)
    # c2 had made one step. The call that met the limit used nothing.
    (lost,) = pause["cases_to_run_again"]
    assert (lost["case_id"], lost["calls"], lost["usd"]) == ("c2", 2, 0.01)
    assert pause["usd_lost"] == 0.01


def test_a_run_that_was_killed_is_written_down_by_the_next_one(claude):
    cases = _limit_during_c2(claude)
    first = claude.calls()[0]
    killed = {**first, "run_id": "killed", "ts": "2027-01-01", "usd": 0.02}
    with open(claude.ledger, "a") as fh:
        fh.write(json.dumps({**killed, "case_id": "c4"}) + "\n")
        fh.write(json.dumps({**killed, "case_id": "c0"}) + "\n")  # had finished
        fh.write(json.dumps({**killed, "case_id": "c5", "results_file": "another"}) + "\n")
    claude.start(cases, "C")
    claude.start(cases, "C")
    _, pause = claude.pauses()
    assert (pause["run_id"], pause["time"]) == ("killed", "2027-01-01")
    assert [(c["case_id"], c["usd"]) for c in pause["cases_to_run_again"]] == [("c4", 0.02)]


def test_starting_over_says_what_the_first_run_had_used(claude):
    cases = [case(n) for n in range(3)]
    claude.start(cases)
    claude.start(cases, start_over=True)
    (pause,) = claude.pauses()
    assert (pause["reason"], pause["usd_lost"]) == ("started over", 0.03)
    assert len(claude.rows()) == 3


def test_a_missing_tool_is_no_result_of_any_case(claude, monkeypatch):
    monkeypatch.setattr(claude_cli, "claude_program", lambda: None)
    with pytest.raises(runner.RunStoppedError, match="not installed"):
        claude.start([case(0), case(1)])
    assert claude.rows() == []


def test_the_usage_cap_stops_new_cases_and_leaves_whole_rows(claude, monkeypatch):
    cases = [case(n) for n in range(20)]
    claude.start(cases[:1])  # a case now counts as a cent
    monkeypatch.setenv("MAX_CLAUDE_USAGE_USD", "0.21")
    for each in cases[1:]:  # but costs two
        claude.answers[each["case_id"]] = [finding(answer="Not allowed"), finding()]
    with pytest.raises(runner.RunStoppedError, match="MAX_CLAUDE_USAGE_USD"):
        claude.start(cases, workers=4)
    rows = claude.rows()  # every line can be read
    assert 5 <= len(rows) < 20
    assert all(set(row["scores"]) == set(SCORE_FIELD_NAMES) for row in rows)
    assert sum(call["usd"] for call in claude.calls()) <= 0.21 + 4 * 0.02
    assert claude.pauses()[0]["cases_to_run_again"] == []

    monkeypatch.setenv("MAX_CLAUDE_USAGE_USD", "10")
    claude.start(cases, workers=4)
    assert Counter(row["case_id"] for row in claude.rows()) == {f"c{n}": 1 for n in range(20)}


def test_the_cap_also_reserves_for_the_cases_that_are_running(claude, monkeypatch):
    reserved = []
    monkeypatch.setattr(runner, "_assert_affordable", lambda usd, _: reserved.append(usd))
    monkeypatch.setattr("dealpoint.eval.spend.usage_per_case", lambda *_: (1.0, "test"))
    claude.start([case(n) for n in range(5)], workers=3)
    assert reserved[:4] == [5, 1, 2, 3]  # the whole run, then one more running case each time


def test_claude_usage_never_touches_the_openrouter_cap(claude, monkeypatch):
    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "0")
    claude.start([case(0)])
    monkeypatch.setenv("MAX_CLAUDE_USAGE_USD", "0")
    with pytest.raises(runner.SpendCapError, match="MAX_CLAUDE_USAGE_USD"):
        claude.start([case(1)])


def test_ctrl_c_lets_the_running_cases_finish(claude, monkeypatch):
    real_wait, pressed = runner.wait, []

    def wait(*args, **kwargs):
        if not pressed:
            pressed.append(True)
            raise KeyboardInterrupt
        return real_wait(*args, **kwargs)

    monkeypatch.setattr(runner, "wait", wait)
    with pytest.raises(KeyboardInterrupt, match="3 of 9 cases finished"):
        claude.start([case(n) for n in range(9)], workers=3)
    assert sorted(row["case_id"] for row in claude.rows()) == ["c0", "c1", "c2"]
    assert claude.pauses()[0]["reason"] == "stopped with Ctrl-C"


def test_ctrl_c_while_a_row_is_saved_does_not_count_the_case_as_lost(claude, monkeypatch):
    def append(path, row):
        append_row(path, row)
        if row["case_id"] == "c1":
            raise KeyboardInterrupt

    monkeypatch.setattr(runner, "append_row", append)
    with pytest.raises(KeyboardInterrupt):
        claude.start([case(n) for n in range(4)], workers=1)
    assert [row["case_id"] for row in claude.rows()] == ["c0", "c1"]
    assert claude.pauses()[0]["cases_to_run_again"] == []


def test_a_fault_of_ours_ends_the_run_but_loses_no_finished_case(claude, monkeypatch):
    def score(case, *_):
        if case["case_id"] == "c0":
            raise ZeroDivisionError
        return {"scored": True}

    monkeypatch.setattr(runner, "score_case", score)
    with pytest.raises(ZeroDivisionError):
        claude.start([case(0), case(1), case(2)], workers=3)
    assert sorted(row["case_id"] for row in claude.rows()) == ["c1", "c2"]


# --- the version that reads the whole agreement ----------------------------


def test_w_asks_about_one_agreement_at_a_time_in_turn(claude, monkeypatch):
    now, most, order = Counter(), Counter(), []
    lock = threading.Lock()
    real = runner.run_version

    def run_version(arm, case, *args):
        agreement = case["agreement_id"]
        with lock:
            now[agreement] += 1
            most[agreement] = max(most[agreement], now[agreement])
            order.append(case["case_id"])
        try:
            return real(arm, case, *args)
        finally:
            with lock:
                now[agreement] -= 1

    monkeypatch.setattr(runner, "run_version", run_version)
    cases = [case(n, agreement=f"d{n % 3}") for n in range(12)]
    redacted = case(12, agreement="d0", kind="redacted", case_set="counterfactual")
    claude.start([*cases[:5], redacted, *cases[5:]], "W", workers=6)
    assert most == {"d0": 1, "d1": 1, "d2": 1}
    assert claude.most_at_once >= 2
    # The redacted text is another text, so it does not come between the others.
    of_d0 = [case_id for case_id in order if case_id in {"c0", "c3", "c6", "c9", "c12"}]
    assert "c12" in (of_d0[0], of_d0[-1])


# --- resuming at another commit --------------------------------------------


def test_a_commit_of_the_first_rows_does_not_end_the_run(claude, monkeypatch):
    cases = _limit_during_c2(claude)
    monkeypatch.setattr(results_file, "git_sha7", lambda: "bbbbbbb")
    claude.start(cases, "C")
    assert "c0" not in claude.started
    assert Counter(row["git_sha7"] for row in claude.rows()) == {"aaaaaaa": 2, "bbbbbbb": 4}
    claude.start(cases, "C")
    assert claude.started == []


def test_other_code_still_cannot_continue_the_run(claude, monkeypatch):
    cases = _limit_during_c2(claude)
    monkeypatch.setattr(results_file, "digest", lambda _: "edited")
    with pytest.raises(ResumeError, match="code or case files"):
        claude.start(cases, "C")


# --- the answers that E passed through -------------------------------------


def test_e_saves_the_scores_of_its_draft_and_of_its_first_answer(claude):
    claude.answers["c0"] = [finding("All Stock"), finding(quote=MISQUOTE), finding()]
    claude.start([case(0)], "E")
    (row,) = claude.rows()
    draft, first = row["weighing_scores"]["draft"], row["weighing_scores"]["first"]
    assert draft.keys() == first.keys() == row["scores"].keys()
    assert (draft["answer_correct"], draft["citation_verbatim"]) == (False, True)
    # Nobody has asked for a better quote yet, so the answer stands with a bad citation.
    assert (first["answer_correct"], first["citation_verbatim"]) == (True, False)
    assert (row["scores"]["answer_correct"], row["scores"]["citation_verbatim"]) == (True, True)
    # A step and an answer, then the weighing and an answer, then the repair.
    assert [round(s["usd"], 2) for s in (draft, first, row["scores"])] == [0.02, 0.04, 0.05]


def test_an_unread_draft_counts_as_a_forced_abstention(claude):
    claude.answers["c0"] = [finding("Not allowed"), finding()]
    claude.start([case(0, case_set="counterfactual", kind="redacted")], "E")
    draft = claude.rows()[0]["weighing_scores"]["draft"]
    assert draft["answer_correct"] is None
    assert draft["abstain_correct"] is False


def test_an_answer_that_e_did_not_reach_has_no_scores(claude):
    outage = {**LIMIT, "result": "bad request", "api_error_status": 400}
    claude.answers["c0"] = [outage]
    claude.answers["c1"] = [finding(), outage]
    claude.start([case(0), case(1)], "E")
    scores = {row["case_id"]: row["weighing_scores"] for row in claude.rows()}
    assert scores["c0"] == {"draft": None, "first": None}
    assert scores["c1"]["draft"]["answer_correct"] is True
    assert scores["c1"]["first"] is None


@pytest.mark.parametrize("arm", ["A", "C", "E1", "W"])
def test_no_other_version_has_scores_for_a_weighing(claude, arm):
    claude.start([case(0)], arm)
    assert "weighing_scores" not in claude.rows()[0]


# --- the order of the rows, other clients, the search ----------------------


def test_the_order_of_the_rows_changes_nothing(claude):
    cases = [case(n, agreement=f"d{n % 4}") for n in range(16)]
    for n in range(0, 16, 3):
        claude.answers[f"c{n}"] = [finding("All Stock")]
    before = claude.start(cases)
    (path,) = claude.folder.glob("*.jsonl")
    rows = claude.rows()
    mixed = random.Random(1).sample(rows, len(rows))
    assert mixed != rows
    path.unlink()
    for row in mixed:
        append_row(path, row)

    after = claude.start(cases)
    assert claude.started == []
    assert (after["headline"], after["scores"]) == (before["headline"], before["scores"])
    assert tally(cases, mixed) == tally(cases, rows)
    others = [{**row, "scores": {**row["scores"], "answer_correct": True}} for row in rows]
    b = {"name": "b", "cases": cases, "rows": others}
    in_order = compare({"name": "a", "cases": cases, "rows": rows}, b)
    assert compare({"name": "a", "cases": cases, "rows": mixed}, b) == in_order


@pytest.mark.parametrize("model", [FINAL_MODEL, GLM])
def test_a_dry_run_has_enough_replies_for_every_test_case_of_e(claude, model):
    cases = [case(n) for n in range(197)]
    options = {"case_rows": cases, "fake": True, "out_dir": claude.folder}
    summary = runner.run_eval_set("trial", "E", model, **options)
    assert summary["status_counts"] == {"ABSTAINED": 197}
    assert not claude.ledger.exists()


def test_openrouter_cases_share_one_client_and_run_one_after_another(claude, monkeypatch):
    class Client(FakeClient):
        made, running, side_by_side = 0, 0, False

        def __init__(self, milestone_tag):
            Client.made += 1
            super().__init__([])
            self.context = {}

        def chat(self, *_, **__):
            Client.side_by_side |= Client.running > 0
            Client.running += 1
            time.sleep(0.002)
            Client.running -= 1
            return ChatResult(content=json.dumps(finding()))

    monkeypatch.setattr("dealpoint.llm.client.OpenRouterClient", Client)
    monkeypatch.setattr("dealpoint.eval.spend.per_case_usd", lambda *_, **__: (0.0, "test"))
    monkeypatch.setenv("MAX_OPENROUTER_SPEND_USD", "1000")
    cases = [case(n) for n in range(8)]
    options = {"case_rows": cases, "out_dir": claude.folder, "workers": 6}
    assert runner.run_eval_set("trial", "A", GLM, **options)["headline"]["correct"] == 8
    assert (Client.made, Client.side_by_side) == (1, False)
    assert [row["case_id"] for row in claude.rows()] == [each["case_id"] for each in cases]
    assert not claude.ledger.exists()


def test_all_versions_take_turns_on_the_one_open_index(monkeypatch):
    class Index:
        busy, overlapped, n_dense = False, False, 0

        def __init__(self, kind):
            Index.n_dense += kind == "dense"

        def search(self, agreement_id, query, k=5):
            Index.overlapped |= Index.busy
            Index.busy = True
            time.sleep(0.001)
            Index.busy = False
            return []

    monkeypatch.setattr("dealpoint.corpus.retrievers.DenseRetriever", lambda: Index("dense"))
    monkeypatch.setattr("dealpoint.corpus.retrievers.BM25Retriever", lambda: Index("bm25"))
    monkeypatch.setattr(runner, "_RETRIEVER_CACHE", {})
    searches = [runner._build_retriever(False, arm) for arm in ("A", "B", "A1", "C")] * 10
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda each: each.search("d", CLAUSE), searches))
    assert (Index.n_dense, Index.overlapped) == (1, False)
    assert runner._build_retriever(False, "W") is None
