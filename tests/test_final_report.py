"""The report of the final comparison, from made-up rows."""

from __future__ import annotations

import json
import socket

import pytest

from dealpoint.eval import final_report as fr
from dealpoint.eval.cases import load_case_set
from dealpoint.eval.paired_comparison import compare
from dealpoint.eval.results_file import append_row
from dealpoint.eval.subset import load_subset_case_ids

SETTINGS = {
    "harness_version": 2,
    "model": "claude-haiku-5-5",
    "effort": "medium",
    "tool_version": "9.9.9",
    "index_version": "index",
    "chunk_version": "chunks",
    "prompt_version": "prompt",
    "git_sha7": "bbbbbbb",
    "code_version": "code",
}
FREEZE = {**SETTINGS, "git_sha7": "aaaaaaa", "dependencies": "lock"}
CALL = {
    "model": "claude-haiku-5-5",
    "attempts": 1,
    "failed_before": 0,
    "input_tokens": 1000,
    "cached_tokens": 0,
    "cache_write_tokens": 0,
    "output_tokens": 100,
    "usd": 0.0001,
}
ROUND_0 = {"round": 0, "changed": "", "why": "", "correct": dict.fromkeys(fr.VERSIONS, 30)}
TUNING = {"rounds": [ROUND_0]}

PAUSE = {
    "time": "2027-01-02T03:04:05+00:00",
    "reason": "You hit your limit.",
    "n_finished": 7,
    "n_cases": 20,
    "cases_to_run_again": [{"case_id": "c1", "calls": 2, "usd": 0.0123}],
    "usd_lost": 0.0123,
}

RIGHT = {"answer_correct": True, "citation_verbatim": True, "citation_gold_overlap": True}
MISQUOTED = {**RIGHT, "citation_verbatim": False}
WRONG = {**RIGHT, "answer_correct": False}


@pytest.fixture(autouse=True)
def _fewer_resamples(monkeypatch):
    """Every report compares 28 pairs of versions. Fewer draws keep these tests fast."""
    monkeypatch.setattr("dealpoint.eval.paired_comparison.RESAMPLES", 400)


def make_case(n: int, agreement: str | None = None, redacted: bool = False) -> dict:
    case = {
        "case_id": f"{'r' if redacted else 'c'}{n}",
        "case_set": "counterfactual" if redacted else "test",
        "agreement_id": agreement or f"a{n}",
        "question_id": f"q{n % 12 + 1:02d}",
        "gold_answer": "ABSTAIN" if redacted else "Yes",
        "majority_answer": "Yes" if n % 2 else "No",
    }
    return case | ({"kind": "redacted"} if redacted else {})


def make_row(case: dict, arm: str, scores: dict = RIGHT, status: str = "ANSWERED", **more) -> dict:
    record = {"status": status, "calls": [CALL], "harness_steps": {}, **more.pop("record", {})}
    row = {
        **SETTINGS,
        "arm": arm,
        "case_id": case["case_id"],
        "question_id": case["question_id"],
        "record": record,
        "scores": {"gold_seen": True, **scores},
        "usd": 0.0001,
    }
    if arm == "E":
        row["weighing_scores"] = {"draft": scores, "first": scores}
    return row | more


def make_runs(cases: list[dict], **correct: list[bool]) -> dict[str, list[dict]]:
    """Every version answers every case. `correct` says which cases a version gets right."""
    return {
        arm: [
            make_row(case, arm, RIGHT if right else WRONG)
            for case, right in zip(cases, correct.get(arm, [True] * len(cases)), strict=True)
        ]
        for arm in fr.VERSIONS
    }


def report_on(cases: list[dict], runs: dict, **options) -> dict:
    given = {
        "stage": "test",
        "used_earlier": set(),
        "freeze": FREEZE,
        "pauses": [],
        "tuning": TUNING,
    }
    return fr.build_report(cases=cases, runs=runs, **(given | options))


CASES = [make_case(n) for n in range(20)]
ALL, NONE = [True] * 20, [False] * 20
# Right on 11 cases against 10, with 2 and 1 decided differently.
LEVEL_1, LEVEL_2 = [True] * 11 + [False] * 9, [False] * 1 + [True] * 9 + [False] * 10


# --- the prepared sentences ---------------------------------------------------


@pytest.mark.parametrize(
    ("agent", "other", "result", "words"),
    [
        (ALL, NONE, "better", "did better than"),
        (LEVEL_1, LEVEL_2, "not distinguishable", "not distinguishable from chance"),
        (NONE, ALL, "worse", "did worse than"),
    ],
)
@pytest.mark.parametrize(("kind", "rival"), [("deciding", "A1"), ("whole_agreement", "W")])
def test_each_result_has_its_sentence(kind, rival, agent, other, result, words):
    report = report_on(CASES, make_runs(CASES, E=agent, **{rival: other}))
    fixed = report["comparisons"]["fixed"][kind]
    said = fixed["statement"]
    assert fixed["result"] == result
    assert [w for w in ("did better", "did worse", "could not be told apart") if w in said] == [
        {"better": "did better", "worse": "did worse"}.get(result, "could not be told apart")
    ]
    assert words in said
    assert f"It gave {sum(agent)} correct" in said and f"gave {sum(other)}." in said
    assert f"95% interval from {fr.interval_points(fixed['interval'])}" in said
    # Nobody may read a missing difference as a proof that there is none.
    assert ("does not show that the two are equally good" in said) == (words.startswith("not"))
    not_needed = "found no evidence that the agent is needed to be accurate on documents of this size"
    assert (not_needed in said) == (kind == "whole_agreement" and result != "better")
    assert said in fr.render(report)


@pytest.mark.parametrize("agent_better", [True, False])
def test_a_low_p_with_an_interval_across_zero_is_not_a_difference(agent_better):
    """Nine cases of one agreement: a low p, but it all hangs on that agreement."""
    cases = [make_case(n, "same") for n in range(9)] + [make_case(n) for n in range(9, 20)]
    ahead = [True] * 9 + [False] * 11
    behind = [False] * 20
    right = {"E": ahead, "A1": behind} if agent_better else {"E": behind, "A1": ahead}
    fixed = report_on(cases, make_runs(cases, **right))["comparisons"]["fixed"]["deciding"]
    assert fixed["p_value"] < 0.05
    assert fixed["interval"][0] <= 0 <= fixed["interval"][1]
    assert "not distinguishable from chance" in fixed["statement"]
    assert "One of the two checks alone" in fixed["statement"]


def test_weighing_is_credited_only_by_the_comparison_with_the_agent_without_it():
    helped = report_on(CASES, make_runs(CASES, E=ALL, E1=NONE))
    assert "did better with the weighing step" in fr.render(helped)
    level = report_on(CASES, make_runs(CASES, E=ALL, A1=NONE))
    assert level["comparisons"]["fixed"]["deciding"]["result"] == "better"
    assert "found no evidence that weighing helps" in fr.render(level)


def test_other_pairs_are_only_described():
    others = report_on(CASES, make_runs(CASES, C=NONE))["comparisons"]["description_only"]
    assert len(others) == 28 - 3
    fixed = [set(pair) for pair in fr.FIXED.values()]
    for pair in others:
        assert {pair["a"], pair["b"]} not in fixed
        assert not {"result", "statement", "distinguishable", "verdict"} & pair.keys()


def test_development_cases_never_read_as_the_result():
    report = report_on(CASES, make_runs(CASES, A1=NONE), stage="dev", freeze=None)
    said = report["comparisons"]["fixed"]["deciding"]["statement"]
    assert said.startswith("On the 20 development cases")
    assert said.endswith("this is not the result of the test.")
    assert "They do not decide anything" in fr.render(report)
    # Rounding must not turn an interval that leaves out zero into one that starts at it.
    assert [fr.points(share) for share in (1 / 180, 0, -0.05)] == ["+0.6", "0.0", "\u22125.0"]


# --- the sets of cases --------------------------------------------------------


def test_the_committed_cases_split_into_the_published_sets():
    cases = load_case_set("test")
    cases += [c for c in load_case_set("counterfactual") if c["kind"] == "redacted"]
    runs = {arm: [make_row(case, arm) for case in cases] for arm in fr.VERSIONS}
    report = report_on(cases, runs, used_earlier=set(load_subset_case_ids()))
    sets, deleted = report["sets"], report["clause_deleted"]
    assert {name: each["n"] for name, each in sets.items()} == {
        "new": 143, "all": 167, "used_earlier": 24,
    }  # fmt: skip
    assert {name: each["most_common_answer"] for name, each in sets.items()} == {
        "new": 77, "all": 77, "used_earlier": 0,
    }  # fmt: skip
    assert {name: each["n"] for name, each in deleted.items()} == {
        "new": 24, "all": 30, "used_earlier": 6,
    }  # fmt: skip
    assert "The cases are new, but 12 of the 15 agreements were used earlier" in fr.render(report)
    assert report["comparisons"]["fixed"]["deciding"]["n_shared"] == 143
    assert sum(each["n"] for each in report["per_question"].values()) == 143


def test_the_deciding_comparison_leaves_out_the_cases_used_earlier():
    used = {case["case_id"] for case in CASES[:8]}
    right = [True] * 8 + [False] * 12  # ahead only on the cases used earlier
    report = report_on(CASES, make_runs(CASES, E=right, A1=NONE), used_earlier=used)
    fixed = report["comparisons"]["fixed"]["deciding"]
    assert (fixed["n_shared"], fixed["correct_b"], fixed["result"]) == (
        12, 0, "not distinguishable",
    )  # fmt: skip
    counted = {name: each["versions"]["E"]["correct"] for name, each in report["sets"].items()}
    assert counted == {"new": 0, "all": 8, "used_earlier": 8}


def test_only_a_chosen_abstention_counts_when_the_clause_was_deleted():
    cases = [*CASES, *(make_case(n, redacted=True) for n in range(3))]
    runs = make_runs(cases)
    none = dict.fromkeys(RIGHT)
    runs["E"][20] = make_row(cases[20], "E", none, "ABSTAINED")
    forced = {"forced_abstention": "unrepaired_quote"}
    runs["E"][21] = make_row(cases[21], "E", none, "ABSTAINED", record=forced)
    report = report_on(cases, runs)
    assert report["clause_deleted"]["all"]["versions"]["E"] == {
        "correct": 1, "forced_to_abstain": 1, "answered": 1, "finished": 3,
    }  # fmt: skip
    assert report["sets"]["all"]["n"] == 20


def test_every_ending_has_its_own_count():
    runs = make_runs(CASES)
    none = dict.fromkeys(RIGHT)
    endings = [
        (MISQUOTED, "ANSWERED", {}),
        (WRONG, "ANSWERED", {}),
        (none, "ABSTAINED", {}),
        (none, "ABSTAINED", {"forced_abstention": "invalid_answer"}),
        ({**none, "gold_seen": False}, "EXECUTION_FAILED", {}),
        (none, "CAP_HIT", {}),
    ]
    for n, (scores, status, record) in enumerate(endings):
        runs["B"][n] = make_row(CASES[n], "B", scores, status, record=record)
    assert report_on(CASES, runs)["sets"]["new"]["versions"]["B"] == {
        "correct": 14,
        "right_answer_any_citation": 15,
        "wrong_answer": 1,
        "chose_to_abstain": 1,
        "forced_to_abstain": 1,
        "finished": 18,
        "passage_shown": 19,
    }


# --- what is refused ----------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value", "named"),
    [
        ("model", "claude-haiku-4-5", "model"),
        ("harness_version", 1, "harness"),
        ("effort", "high", "effort"),
        ("tool_version", "9.9.10", "version of the claude tool"),
    ],
)
@pytest.mark.parametrize("everywhere", [True, False])
@pytest.mark.parametrize("stage", ["test", "dev"])
def test_rows_made_with_other_settings_are_refused(field, value, named, everywhere, stage):
    runs = make_runs(CASES)
    for arm, rows in runs.items():
        for row in rows if everywhere else rows[:1] if arm == "C" else []:
            row[field] = value
    options = {"stage": stage, "freeze": FREEZE if stage == "test" else None}
    if everywhere and stage == "dev" and field in ("effort", "tool_version"):
        report_on(CASES, runs, **options)  # tuning may settle on another one, for all versions
        return
    with pytest.raises(fr.ReportError, match=f"another {named}"):
        report_on(CASES, runs, **options, preview=True)


def test_test_rows_must_come_from_the_frozen_code():
    runs = make_runs(CASES)
    with pytest.raises(fr.ReportError, match="code or case files"):
        report_on(CASES, runs, freeze={**FREEZE, "code_version": "other"})
    with pytest.raises(fr.ReportError, match="need the freeze"):
        report_on(CASES, runs, freeze=None)


def test_an_unfinished_version_is_refused_and_a_preview_says_so_first():
    runs = make_runs(CASES)
    del runs["E"][:2]
    with pytest.raises(fr.ReportError, match="E: 2"):
        report_on(CASES, runs)
    report = report_on(CASES, runs, preview=True)
    first_line = fr.render(report).splitlines()[0]
    assert "Preview, not a result" in first_line
    assert "Agent that weighs every answer: 2" in first_line
    # The missing rows are misses, and nothing is concluded from them.
    counted = report["sets"]["new"]["versions"]["E"]
    assert (counted["correct"], counted["finished"]) == (18, 18)
    assert report["comparisons"]["fixed"]["deciding"]["correct_b"] == 18
    assert "statement" not in report["comparisons"]["fixed"]["deciding"]


def test_a_case_that_may_still_run_again_is_unfinished():
    runs = make_runs(CASES)
    failed = make_row(CASES[0], "A1", {}, "EXECUTION_FAILED", record={"provider_failure": True})
    failed["scores"] = {**dict.fromkeys(RIGHT), "gold_seen": False}
    runs["A1"][0] = failed
    with pytest.raises(fr.ReportError, match="A1: 1"):
        report_on(CASES, runs)
    failed["earlier_attempts"] = [{"failure_detail": "timeout", "usd": 0.002}] * 2
    report = report_on(CASES, runs)
    cost = report["effort_and_cost"]["A1"]
    assert (cost["cases_run_again"], cost["earlier_attempts"]) == (1, 2)
    assert cost["usd_of_earlier_attempts"] == pytest.approx(0.004)
    assert "model service failed them: One search, 1." in fr.render(report)


# --- the steps of the agent that weighs ---------------------------------------


def test_each_gain_and_loss_goes_to_the_step_that_made_it():
    paths = [  # draft, after weighing, final, and whether one search is right
        (RIGHT, RIGHT, RIGHT, False),
        (WRONG, RIGHT, RIGHT, False),
        (RIGHT, WRONG, WRONG, True),
        (MISQUOTED, MISQUOTED, RIGHT, False),  # the right answer all along, but misquoted
        (RIGHT, MISQUOTED, WRONG, True),
        (WRONG, WRONG, WRONG, True),
        (RIGHT, None, None, True),  # the service failed during the weighing
        (RIGHT, MISQUOTED, RIGHT, False),  # lost by weighing, and won back by repair
    ]
    cases = CASES[: len(paths)]
    runs = make_runs(cases, A1=[one for *_, one in paths])
    for n, (draft, first, final, _) in enumerate(paths):
        status = "ANSWERED" if final else "EXECUTION_FAILED"
        row = make_row(cases[n], "E", final or dict.fromkeys(RIGHT), status)
        row["weighing_scores"] = {"draft": draft, "first": first}
        if first and draft["answer_correct"] != first["answer_correct"]:
            row["record"]["weighing"] = {"changed": True}
        runs["E"][n] = row
    report = report_on(cases, runs)
    steps = report["steps_of_the_weighing_agent"]["new"]
    assert steps["correct_after"] == {"draft": 5, "weighing": 2, "repair": 4}
    assert steps["gained"] == {"weighing": ["c1"], "repair": ["c3", "c7"]}
    assert steps["lost"] == {"weighing": ["c2", "c4", "c6", "c7"], "repair": []}
    assert steps["ahead_of_one_search"] == {
        "draft": ["c0"], "weighing": ["c1"], "repair": ["c3", "c7"],
    }  # fmt: skip
    assert steps["behind_one_search"] == {
        "draft": ["c5"], "weighing": ["c2", "c4", "c6"], "repair": [],
    }  # fmt: skip
    assert steps["stopped_before_an_answer_after_weighing"] == 1
    assert steps["different_answer_after_weighing"] == {
        "became_right": 1, "became_wrong": 1, "still_wrong": 0,
    }  # fmt: skip
    # The table adds up: gains and losses lead from one line to the next.
    after = steps["correct_after"]
    for before, step in (("draft", "weighing"), ("weighing", "repair")):
        change = len(steps["gained"][step]) - len(steps["lost"][step])
        assert after[step] == after[before] + change
    assert "| Changed after weighing | 2 | 1 | 4 |" in fr.render(report)


def test_answers_that_broke_the_format_are_counted_apart():
    none = dict.fromkeys(RIGHT)
    paths = [  # whether the draft and the next answer could be used, and the three scores
        (True, False, RIGHT, none, RIGHT),  # lost by its format, and won back
        (True, False, RIGHT, none, WRONG),  # the same, but not won back
        (False, False, none, none, RIGHT),
        (True, True, RIGHT, MISQUOTED, RIGHT),  # a quote was not in the agreement
        (True, True, RIGHT, WRONG, WRONG),  # the model changed its mind
        (False, True, none, RIGHT, RIGHT),
        (True, True, WRONG, RIGHT, RIGHT),
    ]
    cases = CASES[: len(paths)]
    runs = make_runs(cases)
    for n, (draft_usable, first_usable, draft, first, final) in enumerate(paths):
        usable = {"finding": {"answer": "Yes"}}
        weighing = {
            "draft": usable if draft_usable else {"finding": None},
            "first": usable if first_usable else {"finding": None},
            "changed": False,
        }
        row = make_row(cases[n], "E", final, record={"weighing": weighing})
        runs["E"][n] = row | {"weighing_scores": {"draft": draft, "first": first}}
    report = report_on(cases, runs)
    assert report["steps_of_the_weighing_agent"]["new"]["of_these_by_an_unusable_answer"] == {
        "gained_by_weighing": ["c5"],
        "lost_by_weighing": ["c0", "c1"],
        "gained_by_repair": ["c0", "c2"],
    }
    page = fr.render(report)
    assert "| Changed by sending an answer back | 5 | 3 | 0 |" in page
    assert "3 cases gained by sending an answer back, 2 had an answer that could not be used" in page
    assert "and 1 a quote that is not in the agreement." in page
    assert "4 cases lost after weighing, 2 had an answer that could not be used, and 1 of" in page
    assert "Of the 2 cases gained after weighing, 1 had a draft that could not be used." in page
    assert "by sending an answer back, " not in fr.render(report_on(CASES, make_runs(CASES)))


def test_a_row_of_the_weighing_agent_without_its_step_scores_is_refused():
    runs = make_runs(CASES)
    del runs["E"][3]["weighing_scores"]
    with pytest.raises(fr.ReportError, match="c3 has no weighing_scores"):
        report_on(CASES, runs)


# --- cost and process ---------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "attempts", "usd"),
    [
        (100_000, 1, 0.0105),  # 0.1 million x $0.10 + 0.001 million x $0.50
        (100_001, 1, 0.0525),  # five times as much, a token later
        (200_000, 2, 0.0205),  # two prompts of 100,000 tokens, not one long one
    ],
)
def test_the_price_with_nothing_cached_follows_the_length_of_the_prompt(prompt, attempts, usd):
    call = {**CALL, "input_tokens": prompt, "output_tokens": 1000, "attempts": attempts}
    call |= {"cached_tokens": prompt - 10, "usd": 0.001}
    assert fr.uncached_price(call, "claude-haiku-5-5") == pytest.approx(usd, abs=1e-6)


def test_cost_is_shown_twice_and_named_as_list_price():
    runs = make_runs(CASES)
    for row in runs["W"]:
        cached = {**CALL, "input_tokens": 100_000, "cached_tokens": 99_000, "usd": 0.002}
        row["record"]["calls"] = [cached, cached]
    report = report_on(CASES, runs)
    cost = report["effort_and_cost"]["W"]
    assert cost["calls_per_case"] == 2
    assert cost["usd_per_case_nothing_cached"] == pytest.approx(2 * 0.01005)
    assert cost["usd_per_case_as_run"] == pytest.approx(0.004)
    page = fr.render(report)
    assert "| Whole agreement, no search | 2.0 | 20 of 20 | $0.0201 | $0.0040 |" in page
    assert "Nobody was billed these prices" in page


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({arm: 0.0002 for arm in fr.VERSIONS}, 'and "as run" is higher for every version.'),
        ({arm: 0.0001 for arm in fr.VERSIONS}, 'and "as run" is lower for every version.'),
        (
            {arm: 0.0002 for arm in fr.VERSIONS} | {"W": 0.0001, "A": 0.0001},
            "is lower for One search, prepared text; Whole agreement, no search.",
        ),
    ],
)
def test_the_page_says_in_which_direction_the_cache_changed_the_price(changes, words):
    runs = make_runs(CASES)
    for arm, usd in changes.items():
        call = {**CALL, "cache_write_tokens": 600, "cached_tokens": 250, "usd": usd}
        for row in runs[arm]:  # $0.00015 with nothing cached
            row["record"]["calls"] = [call]
    page = fr.render(report_on(CASES, runs))
    assert words in page
    assert "60% of all tokens read were stored and 25% were reused" in page


def test_the_page_tells_how_the_run_went():
    runs = make_runs(CASES)
    runs["E1"][0]["record"]["harness_steps"] = {"quotes_returned": 2}
    round_1 = {**ROUND_0, "round": 1, "changed": "Shorter wording.", "why": "It rambled."}
    report = report_on(
        CASES,
        runs,
        pauses=[{"arm": "E", **PAUSE}],
        tuning={"rounds": [ROUND_0, round_1]},
    )
    page = fr.render(report)
    assert "not in the agreement: Agent that always finishes, 1" in page  # cases, not times
    assert (
        'Pause of "Agent that weighs every answer" at 2027-01-02T03:04:05+00:00: You hit your limit. '
        "7 of 20 cases were finished. 1 case had begun and started again, and $0.0123 of usage"
    ) in page
    assert "1 round of changes" in page
    assert "Round 1: Shorter wording. Reason: It rambled." in page
    assert "effort medium, claude command line tool 9.9.9, version 2 of" in page
    assert "frozen at commit aaaaaaa" in page


def test_a_tuning_round_needs_the_score_of_every_version():
    partial = {**ROUND_0, "correct": {"E": 40}}
    with pytest.raises(fr.ReportError, match="tuning round 0"):
        report_on(CASES, make_runs(CASES), tuning={"rounds": [partial]})
    with pytest.raises(fr.ReportError, match="no development run"):
        report_on(CASES, make_runs(CASES), tuning={"rounds": []})


def test_the_committed_tuning_file_can_be_read():
    fr._check_tuning(json.loads(fr.TUNING_PATH.read_text(encoding="utf-8"))["rounds"])


# --- from files ---------------------------------------------------------------


@pytest.fixture
def saved(tmp_path):
    """A finished development run on disk, as the runner leaves it."""
    manifest = []
    for arm in fr.VERSIONS:
        path = tmp_path / f"{arm}.jsonl"
        for case in load_case_set("dev"):
            append_row(path, make_row(case, arm))
        manifest.append({"stage": "dev", "arm": arm, "results_path": str(path)})
    paths = {"manifest_path": tmp_path / "manifest.json", "tuning_path": tmp_path / "tuning.json"}
    paths["manifest_path"].write_text(json.dumps(manifest))
    paths["tuning_path"].write_text(json.dumps(TUNING))
    return {**paths, "out_dir": tmp_path}


def test_the_report_rebuilds_byte_for_byte_without_network_key_or_dataset(saved, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the report must not need this")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr("subprocess.run", refuse)  # neither git nor the claude tool
    monkeypatch.setattr("dealpoint.corpus.document.load_document", refuse)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    written = fr.generate("dev", **saved)
    assert [path.name for path in written] == ["final_dev.json", "final_dev.md"]
    before = [path.read_bytes() for path in written]
    assert [path.read_bytes() for path in fr.generate("dev", **saved)] == before


def test_a_preview_does_not_replace_the_report(saved):
    names = [path.name for path in fr.generate("dev", preview=True, **saved)]
    assert names == ["final_dev_preview.json", "final_dev_preview.md"]


def test_the_latest_development_run_counts_and_the_test_runs_once(saved, tmp_path):
    manifest = json.loads(saved["manifest_path"].read_text())
    path = tmp_path / "later.jsonl"
    for case in load_case_set("dev"):
        append_row(path, make_row(case, "E", WRONG))
    manifest.append({"stage": "dev", "arm": "E", "results_path": str(path)})
    saved["manifest_path"].write_text(json.dumps(manifest))
    (tmp_path / "later_pauses.json").write_text(json.dumps([PAUSE]))
    runs, pauses = fr.load_runs("dev", saved["manifest_path"])
    assert pauses == [{"arm": "E", **PAUSE}]
    assert runs["E"][0]["scores"]["answer_correct"] is False
    as_test = [{**entry, "stage": "test"} for entry in manifest]
    saved["manifest_path"].write_text(json.dumps(as_test))
    with pytest.raises(fr.ReportError, match="runs once"):
        fr.load_runs("test", saved["manifest_path"])


def test_the_comparison_measures_the_agent_against_the_other_version():
    """The sign of the difference: above zero means that the agent is ahead."""
    runs = make_runs(CASES, E=ALL, A1=NONE)
    direct = compare(*({"name": arm, "cases": CASES, "rows": runs[arm]} for arm in ("A1", "E")))
    fixed = report_on(CASES, runs)["comparisons"]["fixed"]["deciding"]
    assert fixed["difference"] == direct["difference"] == 1.0


def test_a_test_run_against_the_development_result_says_so() -> None:
    runs = make_runs(CASES)
    decision = {"development": {"correct": {"A1": 31, "E": 30}}, "reason": "To publish it."}
    page = fr.render(report_on(CASES, runs, go_ahead=decision))
    assert "not ahead on the development cases (30 correct against 31)" in page
    assert "To publish it." in page
    assert "not ahead" not in fr.render(report_on(CASES, runs))


@pytest.mark.parametrize(
    ("low", "words"),
    [(-0.0999, "the agent is close"), (-0.10, "not shown to be close"), (-0.2, "not shown")],
)
def test_close_means_that_ten_points_behind_is_ruled_out(low, words) -> None:
    comparison = {"distinguishable": False, "difference": -0.01, "interval": [low, 0.05]}
    assert words in fr.closeness(comparison)


def test_an_agent_that_is_clearly_worse_can_still_be_close() -> None:
    comparison = {"distinguishable": True, "difference": -0.05, "interval": [-0.09, -0.01]}
    assert fr.result(comparison) == "worse"
    assert "the agent is close" in fr.closeness(comparison)


def test_nothing_is_said_about_closeness_if_the_agent_is_better() -> None:
    comparison = {"distinguishable": True, "difference": 0.1, "interval": [0.02, 0.2]}
    assert fr.closeness(comparison) is None


def test_the_main_table_gives_tokens_and_price_for_every_version() -> None:
    report = report_on(CASES, make_runs(CASES))
    page = fr.render(report)
    assert "Tokens in per case | Tokens out per case | List price per case" in page
    for cost in report["effort_and_cost"].values():
        assert f"{cost['tokens_in_per_case']:,.0f}" in page
