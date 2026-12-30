"""The final comparison: what each stage runs, and everything that keeps the test from starting."""

from __future__ import annotations

import json

import pytest
from claude_fakes import ClaudeRuns, case, finding

from dealpoint.config import ARMS, FINAL_ORDER, N_REDACTED, N_TEST_CASES
from dealpoint.eval import final_sweep as sweep
from dealpoint.eval import results_file
from dealpoint.eval import run as runner

DEV = [case(n, case_set="dev") for n in range(4)]
TEST = [case(n) for n in range(10, 13)]
REDACTED = case(13, agreement="d10", kind="redacted", case_set="counterfactual")
OUT_OF_SCOPE = {**REDACTED, "case_id": "c14", "kind": "out_of_scope"}
SETS = {"dev": DEV, "test": TEST, "counterfactual": [REDACTED, OUT_OF_SCOPE]}
WRONG = finding("All Stock")


@pytest.fixture
def final(monkeypatch, tmp_path, saved_queries) -> ClaudeRuns:
    """Real stages over four development and four test cases, with every file in a folder."""
    claude = ClaudeRuns(monkeypatch, tmp_path)
    queries = json.loads(saved_queries.read_text())
    saved_queries.write_text(json.dumps({**queries, "model": sweep.FINAL_MODEL}))
    monkeypatch.setattr(sweep, "MODEL_QUERIES_PATH", saved_queries)
    for name in ("FINAL_FREEZE_PATH", "FINAL_GO_AHEAD_PATH", "FINAL_MANIFEST_PATH"):
        monkeypatch.setattr(sweep, name, tmp_path / name)
    monkeypatch.setattr(runner, "RESULTS_DIR", claude.folder)
    monkeypatch.setattr(sweep, "USAGE_LEDGER_PATH", claude.ledger)
    monkeypatch.setattr(sweep, "load_case_set", SETS.get)
    monkeypatch.setattr(sweep, "uncommitted", lambda: "")
    monkeypatch.setattr(sweep, "agreement_texts", lambda: "texts")
    monkeypatch.setattr(sweep, "index_contents", lambda: "index")
    monkeypatch.setattr(sweep, "digest", lambda paths: paths[0].name + str(paths[0].stat().st_size))
    return claude


@pytest.fixture
def ready(final) -> ClaudeRuns:
    """E is one case ahead of A1 on the development cases, and everything is frozen."""
    develop(final, a1_wrong=1)
    assert sweep.main(["freeze"]) == 0
    final.started.clear()
    return final


def develop(claude: ClaudeRuns, a1_wrong: int = 0, e_wrong: int = 0) -> None:
    for arm, n_wrong in (("A1", a1_wrong), ("E", e_wrong)):
        # E answers twice: before and after the weighing.
        claude.answers = {f"c{n}": [WRONG, WRONG] for n in range(n_wrong)}
        assert sweep.main(["dev", "--arms", arm]) == 0
    claude.answers = {}


def rows_of_the_test(claude: ClaudeRuns) -> list[tuple[str, str]]:
    """The test cases are the ones with two digits."""
    return sorted((r["arm"], r["case_id"]) for r in claude.rows() if len(r["case_id"]) == 3)


def manifest() -> list[dict]:
    path = sweep.FINAL_MANIFEST_PATH
    return json.loads(path.read_text()) if path.exists() else []


# --- what runs -------------------------------------------------------------


def test_the_order_and_the_model_are_those_of_the_plan():
    assert FINAL_ORDER == ("A1", "A", "B", "C", "D", "E1", "E", "W")
    assert set(FINAL_ORDER) == set(ARMS)
    assert sweep.FINAL_MODEL == "claude-haiku-5-5"


def test_the_test_stage_has_all_test_cases_and_the_redacted_ones():
    cases = sweep.stage_cases("test")
    kinds = [case.get("kind") for case in cases if case["case_set"] == "counterfactual"]
    assert len(cases) == N_TEST_CASES + N_REDACTED
    assert kinds == ["redacted"] * N_REDACTED


def test_every_version_runs_every_case_once(ready):
    assert sweep.main(["test"]) == 0
    entries = [entry for entry in manifest() if entry["stage"] == "test"]
    assert [entry["arm"] for entry in entries] == list(FINAL_ORDER)
    expected = [(arm, f"c{n}") for arm in FINAL_ORDER for n in (10, 11, 12, 13)]
    assert rows_of_the_test(ready) == sorted(expected)
    ready.started.clear()
    assert sweep.main(["test"]) == 0
    assert ready.started == []


def test_a_test_run_that_stopped_continues_after_a_commit(ready, monkeypatch):
    used = sum(call["usd"] for call in ready.calls())
    monkeypatch.setenv("MAX_CLAUDE_USAGE_USD", str(used + 0.13))
    assert sweep.main(["test"]) == 1
    assert rows_of_the_test(ready)
    ready.started.clear()
    monkeypatch.setenv("MAX_CLAUDE_USAGE_USD", "1000")
    monkeypatch.setattr(results_file, "git_sha7", lambda: "bbbbbbb")
    assert sweep.main(["test"]) == 0
    rows = rows_of_the_test(ready)
    assert len(rows) == len(set(rows)) == 8 * 4


def test_a_small_check_has_files_of_its_own_and_never_passes_for_a_run(final):
    assert sweep.main(["dev", "--arms", "E,A1", "--cases", "c1,c2"]) == 0
    assert sorted({(row["arm"], row["case_id"]) for row in final.rows()}) == [
        ("A1", "c1"), ("A1", "c2"), ("E", "c1"), ("E", "c2"),
    ]  # fmt: skip
    assert manifest() == []
    assert all(path.name.startswith("final_check_") for path in final.folder.iterdir())


@pytest.mark.parametrize("wrong", [["--arms", "Z"], ["--cases", "c10"]])
def test_an_unknown_version_or_case_is_named(final, capsys, wrong):
    try:
        assert sweep.main(["dev", *wrong]) == 1
    except SystemExit as stopped:
        assert stopped.code == 2
    assert wrong[1] in capsys.readouterr().err
    assert final.started == []


def test_a_dry_run_cannot_write_into_the_repository():
    with pytest.raises(SystemExit):
        sweep.main(["dev", "--fake"])


@pytest.mark.parametrize("stage", ["dev", "test"])
def test_a_dry_run_needs_no_freeze_and_leaves_everything_in_its_folder(final, tmp_path, stage):
    out = tmp_path / "dry"
    assert sweep.main([stage, "--fake", "--out-dir", str(out)]) == 0
    listed = json.loads((out / "FINAL_MANIFEST_PATH").read_text())
    assert [entry["n_cases"] for entry in listed] == [4] * 8
    assert manifest() == [] and final.started == []


# --- the freeze ------------------------------------------------------------


def test_the_test_waits_for_the_freeze(final, capsys):
    develop(final, a1_wrong=1)
    final.started.clear()
    assert sweep.main(["test"]) == 1
    assert "just final freeze" in capsys.readouterr().err
    assert final.started == []


def test_the_freeze_names_everything_that_decides_a_result(ready):
    frozen = json.loads(sweep.FINAL_FREEZE_PATH.read_text())
    assert frozen["arms"] == {arm: ARMS[arm] for arm in FINAL_ORDER}
    assert frozen.keys() == {
        "model", "effort", "tool_version", "harness_version", "index_version", "index_contents",
        "chunk_version", "prompt_version", "code_version", "git_sha7", "dependencies",
        "saved_queries", "agreement_texts", "arms",
    }  # fmt: skip


@pytest.mark.parametrize(
    "name",
    [
        "code_version", "prompt_version", "dependencies", "saved_queries", "effort",
        "tool_version", "model", "index_version", "index_contents", "agreement_texts", "arms",
    ],
)  # fmt: skip
def test_the_test_refuses_after_any_frozen_item_changes(ready, capsys, name):
    frozen = json.loads(sweep.FINAL_FREEZE_PATH.read_text())
    sweep.FINAL_FREEZE_PATH.write_text(json.dumps({**frozen, name: "another"}))
    assert sweep.main(["test"]) == 1
    assert f"changed since the freeze: {name}\n" in capsys.readouterr().err
    assert ready.started == []


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("effort", lambda m, _: m.setattr("dealpoint.llm.claude_cli.CLAUDE_EFFORT", "high")),
        (
            "tool_version",
            lambda m, _: m.setattr("dealpoint.llm.claude_cli.tool_version", lambda _: "10"),
        ),
        ("saved_queries", lambda _, path: path.write_text(path.read_text() + "\n")),
        ("code_version", lambda m, _: m.setattr(results_file, "digest", lambda _: "edited")),
    ],
)
def test_a_real_change_is_noticed(ready, monkeypatch, saved_queries, capsys, name, change):
    change(monkeypatch, saved_queries)
    assert sweep.main(["test"]) == 1
    assert name in capsys.readouterr().err
    assert ready.started == []


def test_a_change_during_the_test_stops_the_next_version(ready, monkeypatch):
    real = sweep.run_eval_set

    def run(**options):
        monkeypatch.setattr(sweep, "index_contents", lambda: "rebuilt")
        return real(**options)

    monkeypatch.setattr(sweep, "run_eval_set", run)
    assert sweep.main(["test"]) == 1
    assert {arm for arm, _ in rows_of_the_test(ready)} == {"A1"}


def test_there_is_one_freeze_and_it_is_of_committed_code(ready, monkeypatch, capsys):
    assert sweep.main(["freeze"]) == 1
    sweep.FINAL_FREEZE_PATH.unlink()
    monkeypatch.setattr(sweep, "uncommitted", lambda: " M dealpoint/agent/prompts.py")
    assert sweep.main(["freeze"]) == 1
    assert "prompts.py" in capsys.readouterr().err
    assert not sweep.FINAL_FREEZE_PATH.exists()


@pytest.mark.parametrize("option", [["--start-over"], ["--arms", "E"], ["--cases", "c10"]])
def test_the_test_runs_once_and_whole(ready, option):
    assert sweep.main(["test", *option]) == 1
    assert ready.started == []


def test_queries_of_another_model_are_refused(final, saved_queries, capsys):
    queries = json.loads(saved_queries.read_text())
    saved_queries.write_text(json.dumps({**queries, "model": "fake"}))
    assert sweep.main(["dev"]) == 1
    assert "written by fake" in capsys.readouterr().err
    assert final.started == []


# --- the lead on the development cases -------------------------------------


@pytest.mark.parametrize(("a1_wrong", "e_wrong"), [(0, 0), (2, 2), (1, 2)])
def test_without_a_lead_the_test_needs_the_owners_decision(final, capsys, a1_wrong, e_wrong):
    develop(final, a1_wrong, e_wrong)
    assert sweep.main(["freeze"]) == 0
    final.started.clear()
    capsys.readouterr()
    assert sweep.main(["test"]) == 1
    message = capsys.readouterr().err
    assert f"E has {4 - e_wrong} and A1 has {4 - a1_wrong} of 4" in message
    assert sweep.FINAL_GO_AHEAD_PATH.name in message
    assert final.started == []

    example = json.loads(message[message.index("{") :])
    path = sweep.FINAL_GO_AHEAD_PATH
    path.write_text(json.dumps(example))  # nobody's name on it
    assert sweep.main(["test"]) == 1
    signed = {**example, "decided_by": "The owner", "reason": "A tie is a result too."}
    other_result = {**signed["development"], "correct": {"A1": 4, "E": 0}}
    path.write_text(json.dumps({**signed, "development": other_result}))
    assert sweep.main(["test"]) == 1
    assert final.started == []
    path.write_text(json.dumps(signed))
    assert sweep.main(["test"]) == 0


def test_a_right_answer_with_a_bad_quote_gives_no_lead(final):
    misquote = finding(quote="Each share shall be converted into shares of Parent.")
    final.answers = {"c0": [misquote]}
    assert sweep.main(["dev", "--arms", "A1"]) == 0
    final.answers = {"c0": [misquote] * 4}  # never repaired
    assert sweep.main(["dev", "--arms", "E"]) == 0
    with pytest.raises(sweep.StageRefusedError, match="E has 3 and A1 has 3"):
        sweep.require_lead()


def test_only_the_latest_finished_development_run_counts(final, monkeypatch):
    with pytest.raises(sweep.StageRefusedError, match="no development run"):
        sweep.require_lead()
    develop(final, a1_wrong=1)
    assert "E has 4 and A1 has 3" in sweep.require_lead()

    real = results_file.current_settings
    monkeypatch.setattr(
        runner, "current_settings", lambda *args: {**real(*args), "code_version": "tuned"}
    )
    assert sweep.main(["dev", "--arms", "E"]) == 0  # A1 has not run on this code yet
    assert "E has 4 and A1 has 3" in sweep.require_lead()
    assert sweep.main(["dev", "--arms", "A1"]) == 0
    with pytest.raises(sweep.StageRefusedError, match="E has 4 and A1 has 4 .*tuned"):
        sweep.require_lead()


def test_a_case_left_to_try_again_leaves_the_run_unfinished(final):
    outage = {"is_error": True, "result": "API Error: 529", "api_error_status": 529}
    final.answers = {"c0": [outage] * 4}
    assert sweep.main(["dev", "--arms", "A1,E"]) == 0
    with pytest.raises(sweep.StageRefusedError, match="no development run"):
        sweep.require_lead()
    assert sweep.main(["dev", "--arms", "A1,E"]) == 0
    with pytest.raises(sweep.StageRefusedError, match="E has 4 and A1 has 4"):
        sweep.require_lead()


# --- expected usage --------------------------------------------------------


def _table(text: str) -> dict[str, list[str]]:
    lines = text.split("\n\n")[0].splitlines()[1:]
    return {line.split()[0]: line.split()[1:] for line in lines}


def test_the_expected_usage_follows_the_development_rows(final, monkeypatch, capsys):
    assert sweep.main(["test", "--usage"]) == 1  # nothing to go by yet
    assert sweep.main(["dev"]) == 0
    monkeypatch.setattr(sweep, "load_document", lambda _: type("D", (), {"text": "x" * 100}))
    monkeypatch.setattr(sweep, "load_case_set", {**SETS, "test": TEST * 2}.get)
    capsys.readouterr()
    final.started.clear()
    assert sweep.main(["test", "--usage"]) == 0
    text = capsys.readouterr().out
    table = _table(text)
    assert list(table) == [*FINAL_ORDER, "all"]
    # Seven cases: A1 makes one call for each, and E four, at a cent and 100,000 tokens a call.
    assert table["A1"][:3] == ["7", "7", "700,000"] and table["A1"][4] == "$0.07"
    assert table["E"][:3] == ["7", "28", "2,800,000"] and table["E"][4] == "$0.28"
    assert "MAX_CLAUDE_USAGE_USD must be above" in text
    assert final.started == []


def _w_rows(tokens: int, cached: list[int], usd: list[float]) -> list[dict]:
    return [
        {
            "case_id": f"c{n}",
            "usd": usd[n],
            "record": {
                "calls": [{"input_tokens": tokens, "cached_tokens": cached[n]}],
                "usage": {"input_tokens": tokens, "output_tokens": 10, "wall_ms": 1000},
            },
        }
        for n in range(len(usd))
    ]


def test_the_usage_of_w_depends_on_length_and_on_reused_text(monkeypatch):
    lengths = {**{f"d{n}": 400_000 for n in range(4)}, "d10": 400_000, "d11": 200_000}
    monkeypatch.setattr(
        sweep, "load_document", lambda name: type("D", (), {"text": "x" * lengths[name]})
    )
    monkeypatch.setattr(sweep, "load_case_set", SETS.get)
    long, short = case(10), case(11)

    def expected(rows, cases):
        return sweep._expected_whole(rows, cases)["usd"]

    # 200,000 tokens for 0.20 dollars. Half the text is under the line, so a tenth of that.
    whole_price = _w_rows(200_000, [0, 0], [0.2, 0.2])
    assert expected(whole_price, [long]) == pytest.approx(0.2)
    assert expected(whole_price, [short]) == pytest.approx(0.02)
    assert expected(whole_price, [long, long]) == pytest.approx(0.4)
    reused = _w_rows(200_000, [0, 199_000], [0.2, 0.01])
    assert expected(reused, [long, long, short]) == pytest.approx(0.2 + 0.01 + 0.02)
