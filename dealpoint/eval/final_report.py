"""Turns the saved rows of the final comparison into its report. Needs no key and no dataset.

`python -m dealpoint.eval.final_report test|dev [--preview] [--readme]`

- `test` writes `data/reports/final.json` and `final.md`. With `--readme` it also writes the
  README's table and chart, see `final_readme.py`.
- `dev` writes `final_dev.json` and `final_dev.md`, from the development cases.
- `--preview` accepts an unfinished run and writes `final_preview.*` or `final_dev_preview.*`.

Every sentence that states a result is written here in advance, for each way it can turn
out. The rule behind them is docs/scoring.md, and the plan of the test is docs/next-run.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

from dealpoint.agent.harness import CURRENT, harness_version
from dealpoint.agent.session import HARNESS_STEPS
from dealpoint.config import (
    CLAUDE_MODEL,
    EVAL_DIR,
    FINAL_FREEZE_PATH,
    FINAL_GO_AHEAD_PATH,
    FINAL_MANIFEST_PATH,
    MAX_PROVIDER_RETRIES,
    REPORTS_DIR,
    from_repo_path,
)
from dealpoint.data.questions import QUESTION_BY_ID
from dealpoint.eval import final_readme
from dealpoint.eval.cases import load_case_set
from dealpoint.eval.paired_comparison import (
    SIGNIFICANCE,
    bootstrap_interval,
    compare,
    correct_by_case,
    result,
)
from dealpoint.eval.results_file import SETTINGS, ResultsFileError, read_rows
from dealpoint.eval.scoreboard import percent, table
from dealpoint.eval.scoring_rule import (
    ANSWERABLE,
    REDACTED,
    UNFINISHED,
    case_group,
    fully_correct,
    outcomes,
    tally,
)
from dealpoint.eval.subset import load_subset_case_ids

TUNING_PATH = EVAL_DIR / "tuning_rounds.json"
REPORT_NAMES = {"test": "final", "dev": "final_dev"}

VERSIONS = {
    "A1": (
        "One search",
        "Gets short notes on the question. One search with text that a model wrote, then one answer",
    ),
    "A": (
        "One search, prepared text",
        "One search by meaning, with text prepared from the allowed answers, then one answer",
    ),
    "B": ("Agent", "Writes its own searches by meaning, up to eight steps, then one answer"),
    "C": ("Agent, better search", "The same, with keyword search added"),
    "D": (
        "Agent, better search and a written procedure",
        "The same, with a review procedure to follow",
    ),
    "E1": (
        "Agent that always finishes",
        "Agent, better search, with short notes, an answer at its step limit and corrected quotes",
    ),
    "E": (
        "Agent that weighs every answer",
        "The same, and it lists the wording for and against every allowed answer before it decides",
    ),
    "W": (
        "Whole agreement, no search",
        "Reads the full text, the question and the short notes in one request, then one answer",
    ),
}
# The comparisons that may lead to a statement: first version, second version. The first one
# decides. The second was fixed with it. The third is the only basis for "weighing helps".
FIXED = {"deciding": ("A1", "E"), "whole_agreement": ("W", "E"), "weighing": ("E1", "E")}

# Anthropic's list price for (input, output) in dollars per million tokens: for prompts up to
# LONG_PROMPT_TOKENS, and for longer ones. https://platform.claude.com/docs/en/about-claude/pricing
LIST_PRICES = {"claude-haiku-5-5": ((0.10, 0.50), (0.50, 2.50))}
LONG_PROMPT_TOKENS = 100_000
# What a cached token costs, as a multiple of the price of a token read. The tool asks for
# text to be kept for an hour, which costs more to write than the default five minutes.
CACHE_WRITE, CACHE_READ = 2, 0.1

# The agent is close to the whole agreement if the interval leaves out a deficit this large.
CLOSE_MARGIN = 0.10

E_STEPS = {
    "draft": "Draft",
    "weighing": "Changed after weighing",
    # An answer goes back if a quote is not in the agreement, or if it cannot be used at all.
    "repair": "Changed by sending an answer back",
}


class ReportError(RuntimeError):
    """The saved files cannot give a report that may be published."""


# --- reading and checking ----------------------------------------------------


def _read_json(path: Path, default=None):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if default is None:
        raise ReportError(f"{path} is missing")
    return default


def load_runs(stage: str, manifest_path: Path) -> tuple[dict[str, list[dict]], list[dict]]:
    """Version -> its rows, with no rows for a version that has no finished run, and the pauses.

    The runner writes the pauses of a run into a file beside its rows, if there were any.
    """
    listed: dict[str, list[str]] = {arm: [] for arm in VERSIONS}
    for entry in _read_json(manifest_path):
        if entry["stage"] == stage:
            listed[entry["arm"]].append(entry["results_path"])
    if stage == "test" and (repeated := [arm for arm, paths in listed.items() if len(paths) > 1]):
        raise ReportError(f"the test runs once, but more than one run is listed for {repeated}")
    # Development runs are repeated while tuning. The last one listed counts.
    runs: dict[str, list[dict]] = {arm: [] for arm in VERSIONS}
    pauses = []
    for arm, paths in listed.items():
        if paths:
            path = from_repo_path(paths[-1])
            runs[arm] = read_rows(path)
            saved = _read_json(path.with_name(f"{path.stem}_pauses.json"), default=[])
            pauses += [{"arm": arm, **pause} for pause in saved]
    if not any(runs.values()):
        raise ReportError(f"no finished {stage} run is listed in {manifest_path}")
    return runs, pauses


def check_settings(runs: dict[str, list[dict]], freeze: dict | None) -> dict:
    """The settings that all rows share. Refuses rows from any others.

    Test rows must match the freeze. Development rows have none yet, so they must match
    each other, and today's model and harness.
    """
    if freeze:
        required = {f: freeze.get(f) for f in SETTINGS if f not in ("arm", "git_sha7")}
    else:
        required = {"model": CLAUDE_MODEL, "harness_version": CURRENT.version}
        required |= dict.fromkeys(("effort", "tool_version"))
    shared = {}
    for field, wanted in required.items():
        found: dict = {}
        for arm, rows in runs.items():
            for row in rows:
                if row["arm"] != arm:
                    raise ReportError(f"a row of version {row['arm']} is listed under {arm}")
                value = harness_version(row) if field == "harness_version" else row.get(field)
                found.setdefault(value, set()).add(arm)
        shared[field] = next(iter(found))
        unexpected = (freeze or wanted) and wanted not in found
        if len(found) > 1 or None in found or unexpected:
            seen = "; ".join(f"{value} in {sorted(arms)}" for value, arms in found.items())
            expected = f", expected {wanted}" if wanted else ""
            raise ReportError(f"rows with another {SETTINGS[field]}: {seen}{expected}")
    return shared


def unfinished_cases(cases: list[dict], rows: list[dict]) -> int:
    """Cases without a row, and cases that the runner may still run again."""
    outcomes(cases, rows)  # refuses rows that were not assigned, or that appear twice
    waiting = sum(
        row["record"].get("provider_failure", False)
        and len(row.get("earlier_attempts", [])) < MAX_PROVIDER_RETRIES
        for row in rows
    )
    return len(cases) - len(rows) + waiting


# --- counting ------------------------------------------------------------------


def _rows_for(cases: list[dict], rows: list[dict]) -> list[dict]:
    wanted = {case["case_id"] for case in cases}
    return [row for row in rows if row["case_id"] in wanted]


def count_answers(cases: list[dict], rows: list[dict]) -> dict:
    """How one version did on a set of cases that have an answer."""
    rows = _rows_for(cases, rows)
    score = tally(cases, rows)
    ended = score["outcomes"]
    return {
        "correct": score["correct"],
        "right_answer_any_citation": score["right_answers"],
        "wrong_answer": ended["wrong_answer"],
        "chose_to_abstain": ended["chosen_abstention"],
        "forced_to_abstain": ended["forced_abstention"],
        "finished": len(cases) - sum(ended[name] for name in UNFINISHED),
        "passage_shown": sum(row["scores"]["gold_seen"] is True for row in rows),
    }


def count_abstentions(cases: list[dict], rows: list[dict]) -> dict:
    """How one version did on cases whose clause was deleted. Only a chosen abstention is right."""
    ended = Counter(outcomes(cases, _rows_for(cases, rows)).values())
    return {
        "correct": ended["chosen_abstention"],
        "forced_to_abstain": ended["forced_abstention"],
        "answered": ended["answered"],
        "finished": len(cases) - sum(ended[name] for name in UNFINISHED),
    }


def describe_set(cases: list[dict], runs: dict, count) -> dict:
    return {
        "n": len(cases),
        "n_agreements": len({case["agreement_id"] for case in cases}),
        "n_questions": len({case["question_id"] for case in cases}),
        "most_common_answer": sum(c["majority_answer"] == c["gold_answer"] for c in cases),
        "versions": {arm: count(cases, rows) for arm, rows in runs.items()},
    }


def uncached_price(call: dict, model: str) -> float:
    """What one call would cost at list price if nothing came from the cache."""
    prompt_tokens = call["input_tokens"] / call["attempts"]
    price_in, price_out = LIST_PRICES[model][prompt_tokens > LONG_PROMPT_TOKENS]
    return (call["input_tokens"] * price_in + call["output_tokens"] * price_out) / 1e6


def price_by_length(runs: dict[str, list[dict]], model: str) -> dict:
    """List price per case, apart for agreements that take W over the limit for long prompts."""
    is_long = {
        row["case_id"]: any(
            call["input_tokens"] / call["attempts"] > LONG_PROMPT_TOKENS
            for call in row["record"].get("calls", [])
        )
        for row in runs["W"]
    }
    split = {}
    for name, wanted in (("up_to_limit", False), ("over_limit", True)):
        cases = {case for case, long in is_long.items() if long == wanted}
        usd = {}
        for arm in ("E", "W"):
            rows = [row for row in runs[arm] if row["case_id"] in cases]
            calls = [call for row in rows for call in row["record"].get("calls", [])]
            usd[arm] = sum(uncached_price(c, model) for c in calls) / len(rows) if rows else None
        split[name] = {"n_cases": len(cases), "usd_per_case_nothing_cached": usd}
    return split


def effort_and_cost(rows: list[dict], model: str) -> dict:
    """Calls and list price per case, over every case that was run."""
    calls = [call for row in rows for call in row["record"].get("calls", [])]
    earlier = [attempt for row in rows for attempt in row.get("earlier_attempts", [])]

    def per_case(total: float) -> float | None:
        return total / len(rows) if rows else None

    return {
        "n_cases_run": len(rows),
        "calls_per_case": per_case(len(calls)),
        "tokens_in_per_case": per_case(sum(call["input_tokens"] for call in calls)),
        "tokens_out_per_case": per_case(sum(call["output_tokens"] for call in calls)),
        "tokens_cached_per_case": per_case(sum(call["cache_write_tokens"] for call in calls)),
        "tokens_reused_per_case": per_case(sum(call["cached_tokens"] for call in calls)),
        "usd_per_case_nothing_cached": per_case(sum(uncached_price(c, model) for c in calls)),
        "usd_per_case_as_run": per_case(sum(call["usd"] for call in calls)),
        "extra_attempts_inside_the_tool": sum(call["attempts"] - 1 for call in calls),
        "failed_calls_repeated": sum(call.get("failed_before", 0) for call in calls),
        "cases_run_again": sum(bool(row.get("earlier_attempts")) for row in rows),
        "earlier_attempts": len(earlier),
        "usd_of_earlier_attempts": sum(attempt["usd"] for attempt in earlier),
        "steps_fired": dict(
            sorted(Counter(s for r in rows for s in r["record"].get("harness_steps", {})).items())
        ),
    }


def _unusable(row: dict, answer: str) -> bool:
    """Whether version E's "draft" or "first" answer after weighing broke the required format."""
    saved = (row["record"].get("weighing") or {}).get(answer)
    return saved is not None and saved["finding"] is None


def steps_of_e(cases: list[dict], rows: list[dict], rival_rows: list[dict]) -> dict:
    """What each step of version E gained and lost, case by case.

    A state that a case did not reach is not correct. The step that last changed whether
    the case is correct gets the credit or the blame for it.
    """
    by_id = {row["case_id"]: row for row in rows}
    final = outcomes(cases, _rows_for(cases, rows))
    rival = outcomes(cases, _rows_for(cases, rival_rows))
    gained, lost = {s: [] for s in ("weighing", "repair")}, {s: [] for s in ("weighing", "repair")}
    ahead, behind = {s: [] for s in E_STEPS}, {s: [] for s in E_STEPS}
    answers: Counter[str] = Counter()
    n_draft = n_weighed = n_stopped = 0
    paths = {}
    for case_id in final:
        row = by_id.get(case_id)
        if row is not None and "weighing_scores" not in row:
            raise ReportError(f"the row of version E for {case_id} has no weighing_scores")
        states = (row or {}).get("weighing_scores") or {}
        draft, first = states.get("draft"), states.get("first")
        drafted = draft is not None and fully_correct(draft)
        weighed = first is not None and fully_correct(first)
        ended = final[case_id] == "correct"
        n_draft, n_weighed = n_draft + drafted, n_weighed + weighed
        n_stopped += draft is not None and first is None

        step = "repair" if ended != weighed else "weighing" if weighed != drafted else "draft"
        if weighed != drafted:
            (gained if weighed else lost)["weighing"].append(case_id)
        if ended != weighed:
            (gained if ended else lost)["repair"].append(case_id)
        if ended != (rival[case_id] == "correct"):
            (ahead if ended else behind)[step].append(case_id)
        if row and (row["record"].get("weighing") or {}).get("changed"):
            assert draft is not None and first is not None
            before, after = bool(draft["answer_correct"]), bool(first["answer_correct"])
            became = {1: "became_right", -1: "became_wrong", 0: "still_wrong"}
            answers[became[after - before]] += 1
        paths[case_id] = {
            "draft_correct": drafted,
            "correct_after_weighing": weighed,
            "final_outcome": final[case_id],
            "decided_by": step,
        }
    return {
        "n": len(cases),
        "correct_after": {
            "draft": n_draft,
            "weighing": n_weighed,
            "repair": sum(value == "correct" for value in final.values()),
        },
        "gained": gained,
        "lost": lost,
        # In these the model did not think again: an answer that broke the format was replaced
        # by one that did not, or the other way round.
        "of_these_by_an_unusable_answer": {
            "gained_by_weighing": [c for c in gained["weighing"] if _unusable(by_id[c], "draft")],
            "lost_by_weighing": [c for c in lost["weighing"] if _unusable(by_id[c], "first")],
            "gained_by_repair": [c for c in gained["repair"] if _unusable(by_id[c], "first")],
        },
        "stopped_before_an_answer_after_weighing": n_stopped,
        "different_answer_after_weighing": {
            name: answers[name] for name in ("became_right", "became_wrong", "still_wrong")
        },
        "ahead_of_one_search": ahead,
        "behind_one_search": behind,
        "cases": paths,
    }


# --- statements ------------------------------------------------------------------

# What each fixed comparison says, for each way it can turn out. {where} and {numbers} are
# filled in below, and {test} is "This test" or, on the development cases, "This run".
_CHANCE = "By the rule fixed before the test, this is more than chance would explain."
_NO_DIFFERENCE = (
    "By the rule fixed before the test, that is not distinguishable from chance. It does not "
    "show that the two are equally good, because a test of this size can miss a real difference."
)
_NOT_NEEDED = (
    "{test} found no evidence that the agent is needed to be accurate on documents of this size."
)
STATEMENTS = {
    "deciding": {
        "better": (
            "{where}, the agent that weighs every answer did better than one search followed by "
            f"one answer. {{numbers}} {_CHANCE} This is a result for the whole design, not for "
            "any single step of it."
        ),
        "not distinguishable": (
            "{where}, the agent that weighs every answer could not be told apart from one search "
            f"followed by one answer. {{numbers}} {_NO_DIFFERENCE}"
        ),
        "worse": (
            "{where}, the agent that weighs every answer did worse than one search followed by "
            f"one answer. {{numbers}} {_CHANCE}"
        ),
    },
    "whole_agreement": {
        "better": (
            "{where}, the agent that weighs every answer did better than the same model given "
            f"the whole agreement and no search. {{numbers}} {_CHANCE}"
        ),
        "not distinguishable": (
            "{where}, the agent that weighs every answer could not be told apart from the same "
            f"model given the whole agreement and no search. {{numbers}} {_NO_DIFFERENCE} "
            f"{_NOT_NEEDED}"
        ),
        "worse": (
            "{where}, the agent that weighs every answer did worse than the same model given the "
            f"whole agreement and no search. {{numbers}} {_CHANCE} {_NOT_NEEDED}"
        ),
    },
    "weighing": {
        "better": (
            "{where}, the agent did better with the weighing step than without it. "
            f"{{numbers}} {_CHANCE}"
        ),
        "not distinguishable": (
            "{where}, the agent with the weighing step could not be told apart from the agent "
            f"without it. {{numbers}} {_NO_DIFFERENCE} {{test}} found no evidence that weighing "
            "helps."
        ),
        "worse": (
            "{where}, the agent did worse with the weighing step than without it. "
            f"{{numbers}} {_CHANCE}"
        ),
    },
}
SUBJECTS = {
    "A1": "one search gave {}",
    "W": "the model with the whole agreement gave {}",
    "E1": "the agent without the weighing step gave {}",
}


def p_text(p: float) -> str:
    if p < 0.0001:
        return "p < 0.0001"
    return f"p = {p:.4f}" if p < 0.1 else f"p = {p:.2f}"


def points(share: float) -> str:
    return f"{share * 100:+.1f}".replace("-", "\N{MINUS SIGN}") if share else "0.0"


def interval_points(interval) -> str:
    return f"{points(interval[0])} to {points(interval[1])}"


def statement(kind: str, comparison: dict, stage: str) -> str:
    c = comparison
    where, test, caveat = {
        "test": (
            f"On the {c['n_shared']} test cases that had never been run before",
            "This test",
            "",
        ),
        "dev": (
            f"On the {c['n_shared']} development cases",
            "This run",
            " These cases were also used for tuning, so this is not the result of the test.",
        ),
    }[stage]
    numbers = (
        f"It gave {c['correct_b']} correct and fully cited answers, and "
        f"{SUBJECTS[c['a']].format(c['correct_a'])}. The difference is {points(c['difference'])} "
        f"percentage points, with a 95% interval from {interval_points(c['interval'])} "
        f"({p_text(c['p_value'])})."
    )
    if c["distinguishable"] != (c["p_value"] < SIGNIFICANCE or c["interval_excludes_zero"]):
        numbers += (
            " One of the two checks alone would call this a difference, but the rule needs both."
        )
    text = STATEMENTS[kind][result(c)]
    return text.format(where=where, numbers=numbers, test=test) + caveat


def is_close(comparison: dict) -> bool:
    """Whether the interval leaves out that `b` is behind by `CLOSE_MARGIN` or more."""
    return comparison["interval"][0] > -CLOSE_MARGIN


def closeness(comparison: dict) -> str | None:
    """What is said beside a result that is not better. None if the agent is better."""
    if result(comparison) == "better":
        return None
    margin = f"{CLOSE_MARGIN * 100:.0f} points"
    if is_close(comparison):
        return (
            "By the rule for closeness, also fixed before the test, the agent is close: the "
            f"interval leaves out that it is behind by {margin} or more."
        )
    return (
        "By the rule for closeness, also fixed before the test, the agent is not shown to be "
        f"close: the interval does not leave out that it is behind by {margin} or more."
    )


def compare_versions(cases: list[dict], runs: dict, stage: str, preview: bool) -> dict:
    """The fixed comparisons with their statements, and all other pairs as plain figures."""
    legs = {
        arm: {"name": arm, "cases": cases, "rows": _rows_for(cases, rows)}
        for arm, rows in runs.items()
    }
    fixed = {}
    for kind, (a, b) in FIXED.items():
        c = compare(legs[a], legs[b])
        # An unfinished run has no result, only figures.
        said = {} if preview else {"result": result(c), "statement": statement(kind, c, stage)}
        if kind == "whole_agreement" and not preview:
            said["closeness"] = closeness(c)
        fixed[kind] = {**c, **said}
    described = ("a", "b", "correct_a", "correct_b", "difference", "interval", "p_value")
    others = [
        {name: c[name] for name in described}
        for a, b in itertools.combinations(VERSIONS, 2)
        if (a, b) not in FIXED.values() and (b, a) not in FIXED.values()
        for c in [compare(legs[a], legs[b])]
    ]
    return {"fixed": fixed, "description_only": others}


# --- the report ------------------------------------------------------------------


def _check_tuning(rounds: list[dict]) -> None:
    """Round 0 is the first run, before any change."""
    for number, entry in enumerate(rounds):
        missing = {"round", "changed", "why", "correct"} - entry.keys()
        if missing or entry["round"] != number or entry["correct"].keys() != VERSIONS.keys():
            raise ReportError(f"tuning round {number} is incomplete or out of order")


def build_report(
    *,
    stage: str,
    cases: list[dict],
    used_earlier: set[str],
    runs: dict[str, list[dict]],
    freeze: dict | None,
    pauses: list[dict],
    tuning: dict,
    go_ahead: dict | None = None,
    preview: bool = False,
) -> dict:
    """Every published figure. `cases` are all cases that each version was assigned."""
    if stage == "test" and not freeze:
        raise ReportError("test rows need the freeze that they were made under")
    settings = check_settings(runs, freeze)
    unfinished = {arm: unfinished_cases(cases, rows) for arm, rows in runs.items()}
    unfinished = {arm: n for arm, n in unfinished.items() if n}
    if unfinished and not preview:
        listed = ", ".join(f"{arm}: {n}" for arm, n in unfinished.items())
        raise ReportError(f"cases still to run ({listed}). --preview shows what there is.")
    _check_tuning(tuning["rounds"])
    if stage == "test" and not preview and not tuning["rounds"]:
        raise ReportError(f"{TUNING_PATH} lists no development run")

    answerable = [case for case in cases if case_group(case) == ANSWERABLE]
    redacted = [case for case in cases if case_group(case) == REDACTED]
    if stage == "dev":
        sets = {"development": answerable}
    else:
        sets = {
            "new": [c for c in answerable if c["case_id"] not in used_earlier],
            "all": answerable,
            "used_earlier": [c for c in answerable if c["case_id"] in used_earlier],
        }
    redacted_sets = {
        "new": [c for c in redacted if c["case_id"] not in used_earlier],
        "all": redacted,
        "used_earlier": [c for c in redacted if c["case_id"] in used_earlier],
    }
    main_set = next(iter(sets))
    main_cases = sets[main_set]
    questions = sorted({case["question_id"] for case in main_cases})
    agreements = {case["agreement_id"] for case in main_cases}
    seen = {case["agreement_id"] for case in cases if case["case_id"] in used_earlier}
    rows = [row for each in runs.values() for row in each]
    return {
        "stage": stage,
        "preview": preview,
        "unfinished_cases": unfinished,
        "versions": {arm: name for arm, (name, _) in VERSIONS.items()},
        "main_set": main_set,
        "agreements_used_earlier": len(agreements & seen),
        "comparisons": compare_versions(main_cases, runs, stage, preview),
        "correct_interval": {
            arm: bootstrap_interval(
                main_cases, correct_by_case(main_cases, _rows_for(main_cases, each))
            )
            for arm, each in runs.items()
        },
        "sets": {name: describe_set(each, runs, count_answers) for name, each in sets.items()},
        "clause_deleted": {
            name: describe_set(each, runs, count_abstentions)
            for name, each in redacted_sets.items()
            if each
        },
        "effort_and_cost": {
            arm: effort_and_cost(each, settings["model"]) for arm, each in runs.items()
        },
        "price_by_length": price_by_length(runs, settings["model"]),
        "steps_of_the_weighing_agent": {
            name: steps_of_e(each, runs["E"], runs["A1"]) for name, each in sets.items()
        },
        "per_question": {
            question: describe_set(
                [c for c in main_cases if c["question_id"] == question], runs, count_answers
            )
            for question in questions
        },
        "made_with": {
            **settings,
            "frozen_at_commit": freeze["git_sha7"] if freeze else None,
            "run_at_commits": sorted({row["git_sha7"] for row in rows}),
            "code_versions": sorted({row["code_version"] for row in rows}),
        },
        "pauses": pauses,
        "tuning": tuning["rounds"],
        "go_ahead": go_ahead or None,
    }


# --- as a page ---------------------------------------------------------------------

SET_TITLES = {
    "development": "{} development cases",
    "new": "{} new",
    "all": "all {}",
    "used_earlier": "{} used earlier",
}


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _count(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _name(report: dict, arm: str) -> str:
    return report["versions"][arm] + (" (unfinished)" if arm in report["unfinished_cases"] else "")


def _set_heading(name: str, each: dict) -> str:
    return SET_TITLES[name].format(each["n"])


def _tokens(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


def _price_beside(report: dict) -> str:
    agent, whole = (report["effort_and_cost"][arm] for arm in ("E", "W"))
    return (
        f"Per case the agent read {_tokens(agent['tokens_in_per_case'])} tokens and the model "
        f"with the whole agreement {_tokens(whole['tokens_in_per_case'])}. At list price with "
        f"nothing cached, that is {_usd(agent['usd_per_case_nothing_cached'])} against "
        f"{_usd(whole['usd_per_case_nothing_cached'])}, output included."
    )


def _opening(report: dict) -> list[str]:
    title = "# Does an agent answer merger-agreement questions better than one search?"
    main = report["sets"][report["main_set"]]
    fixed = report["comparisons"]["fixed"]
    lines = []
    if report["preview"]:
        missing = ", ".join(
            f"{report['versions'][arm]}: {n}" for arm, n in report["unfinished_cases"].items()
        )
        lines.append(
            "**Preview, not a result.** Every case still to run counts as a miss below. "
            f"Cases still to run: {missing or 'none'}."
        )
    lines.append(title)
    if report["stage"] == "dev":
        lines.append(
            f"These are the {main['n']} development cases, which were used to tune the versions. "
            "They do not decide anything. The test uses other agreements."
        )
    if not report["preview"]:
        against_whole = fixed["whole_agreement"]
        said = [against_whole["statement"], against_whole["closeness"], _price_beside(report)]
        lines += [f"**{fixed['deciding']['statement']}**", " ".join(filter(None, said))]
    seen = report["agreements_used_earlier"]
    source = (
        f"The cases are new, but {seen} of the {main['n_agreements']} agreements were used "
        "earlier, with other questions. "
        if seen
        else ""
    )
    lines.append(
        f"A case is one question about one merger agreement. The {main['n']} cases cover "
        f"{main['n_questions']} questions and {main['n_agreements']} agreements. {source}An "
        "answer is correct and fully cited if it matches the lawyers' answer, every quote is in "
        "the agreement word for word, and at least one quote is from the passage that the "
        "lawyers marked. An unfinished case counts as a miss. "
        "[The full rule](../../docs/scoring.md) was fixed before the test."
    )
    return lines


def _versions(report: dict) -> list[str]:
    rows = [[name, what] for name, what in VERSIONS.values()]
    return [
        "## What was compared",
        table(["Version", "What it does"], rows),
        (
            f"All of them use the same model, {report['made_with']['model']}, with the same "
            "settings. The short notes say where the answer usually stands and what it is easily "
            "confused with. They do not name the allowed answers, and the four versions that get "
            "them get the same ones."
        ),
    ]


def _main_table(report: dict) -> list[str]:
    main = report["sets"][report["main_set"]]
    rows = [
        [
            _name(report, arm),
            v["correct"],
            v["right_answer_any_citation"],
            v["wrong_answer"],
            v["chose_to_abstain"],
            v["forced_to_abstain"],
            v["finished"],
            _tokens(report["effort_and_cost"][arm]["tokens_in_per_case"]),
            _tokens(report["effort_and_cost"][arm]["tokens_out_per_case"]),
            _usd(report["effort_and_cost"][arm]["usd_per_case_nothing_cached"]),
        ]
        for arm, v in main["versions"].items()
    ]
    rows.append(["Always the most common answer", "", main["most_common_answer"]] + [""] * 7)
    header = ["Version", "Correct and fully cited", "Right answer, citation ignored"]
    header += ["Wrong answer", "Chose to abstain", "Forced to abstain", "Finished"]
    header += ["Tokens in per case", "Tokens out per case", "List price per case"]
    return [
        f"## Results on the {_set_heading(report['main_set'], main)}"
        + ("" if report["stage"] == "dev" else " test cases"),
        table(header, rows),
        (
            "Finished cases are the right answers, the wrong answers and both kinds of abstention. "
            "A forced abstention is not the model's choice: its answer could not be used. "
            '"Always the most common answer" gives every question the answer that is most common '
            "in the dataset. It reads and quotes nothing, so compare it only with the second column. "
            "Tokens and list price are averages over every case that was run, with nothing cached."
        ),
    ]


def _fixed_table(report: dict) -> list[str]:
    fixed, others = (report["comparisons"][key] for key in ("fixed", "description_only"))
    names = report["versions"]
    rows = [
        [
            names[c["a"]],
            len(c["only_b_correct"]),
            len(c["only_a_correct"]),
            points(c["difference"]),
            interval_points(c["interval"]),
            p_text(c["p_value"]).removeprefix("p ").removeprefix("= "),
        ]
        for c in fixed.values()
    ]
    described = [
        [
            names[c["a"]],
            points(c["difference"]),
            interval_points(c["interval"]),
        ]
        for c in others
        if c["b"] == "E"
    ]
    return [
        "## The comparisons",
        table(
            [
                f"{names['E']}, against",
                "Only the agent correct",
                "Only the other correct",
                "Difference in points",
                "95% interval",
                "p",
            ],
            rows,
        ),
        (
            f"The first row decides the result, and the second was fixed together with it. A "
            f"difference counts only if p is below {SIGNIFICANCE} and the interval leaves out zero. "
            "p says how often chance alone would split the cases in the two middle columns at least "
            "this unevenly. A difference above zero means that the agent is ahead. The interval "
            "comes from drawing the agreements again at random, "
            "10,000 times. p is not adjusted for there being three rows."
        ),
        (
            "The other pairs are only described. No conclusion is drawn from them, and "
            "the JSON file beside this page has all of them."
        ),
        table([f"{names['E']}, against", "Difference in points", "95% interval"], described),
    ]


def _sets(report: dict) -> list[str]:
    if report["stage"] == "dev":
        return []
    sets, deleted = report["sets"], report["clause_deleted"]
    arms = list(report["versions"])

    def cells(arm: str) -> list[str]:
        found = [each["versions"][arm] for each in sets.values()]
        return [f"{v['correct']} ({v['right_answer_any_citation']})" for v in found]

    baseline = [f"({each['most_common_answer']})" for each in sets.values()]
    lines = [
        "## Each set of cases by itself",
        "Correct and fully cited, and in brackets the right answers with the citation ignored:",
        table(
            ["Version", *(_set_heading(name, each) for name, each in sets.items())],
            [[_name(report, arm), *cells(arm)] for arm in arms]
            + [["Always the most common answer", *baseline]],
        ),
        (
            f"The {sets['used_earlier']['n']} cases used earlier were picked because the most common "
            "answer to them is wrong, and their mistakes informed the design of the agent. The first "
            "and the last column add up to the middle one."
        ),
    ]
    if deleted:
        lines += [
            (
                f"In {deleted['all']['n']} more cases, the clause with the answer was deleted from the "
                "agreement. Only saying that there is no answer is right:"
            ),
            table(
                [
                    "Version",
                    *(_set_heading(name, each) for name, each in deleted.items()),
                    f"Forced to abstain, of all {deleted['all']['n']}",
                    f"Answered anyway, of all {deleted['all']['n']}",
                ],
                [
                    [
                        _name(report, arm),
                        *(each["versions"][arm]["correct"] for each in deleted.values()),
                        deleted["all"]["versions"][arm]["forced_to_abstain"],
                        deleted["all"]["versions"][arm]["answered"],
                    ]
                    for arm in arms
                ]
                + [
                    [
                        "Always the most common answer",
                        *(each["most_common_answer"] for each in deleted.values()),
                        0,
                        deleted["all"]["n"],
                    ]
                ],
            ),
        ]
    return lines


def _as_run(report: dict) -> str:
    """Why the two prices differ, and in which direction they did."""
    costs = report["effort_and_cost"]
    ways: dict[str, list[str]] = {"higher": [], "lower": [], "the same": []}
    read = written = reused = 0.0
    for arm, cost in costs.items():
        if not (n := cost["n_cases_run"]):
            continue
        change = cost["usd_per_case_as_run"] - cost["usd_per_case_nothing_cached"]
        # Prices are sums of fractions, so two equal ones can differ in the last digit.
        way = "the same" if abs(change) < 1e-9 else "higher" if change > 0 else "lower"
        ways[way].append(report["versions"][arm])
        read += n * cost["tokens_in_per_case"]
        written += n * cost["tokens_cached_per_case"]
        reused += n * cost["tokens_reused_per_case"]
    found = {way: names for way, names in ways.items() if names}
    if len(found) == 1:
        result = f"is {next(iter(found))} for every version"
    else:
        result = ", and ".join(f"is {way} for {'; '.join(names)}" for way, names in found.items())
    return (
        '"As run" counts the cache of the command line tool. A token that is stored there costs '
        f"{CACHE_WRITE} times the normal price, and one that is reused from there {CACHE_READ} "
        'times. So "as run" is higher where more was stored than reused, and lower where more was '
        f"reused. Here {percent(written / read)} of all tokens read were stored and "
        f'{percent(reused / read)} were reused, and "as run" {result}. How much is reused depends '
        "on the order of the cases."
    )


def _cost(report: dict) -> list[str]:
    main = report["sets"][report["main_set"]]
    rows = []
    for arm, cost in report["effort_and_cost"].items():
        calls = cost["calls_per_case"]
        rows.append(
            [
                _name(report, arm),
                "n/a" if calls is None else f"{calls:.1f}",
                f"{main['versions'][arm]['passage_shown']} of {main['n']}",
                _usd(cost["usd_per_case_nothing_cached"]),
                _usd(cost["usd_per_case_as_run"]),
            ]
        )
    return [
        "## Calls and cost",
        table(
            [
                "Version",
                "Calls per case",
                "Lawyers' passage shown to the model",
                "List price per case, nothing cached",
                "List price per case, as run",
            ],
            rows,
        ),
        (
            "Nobody was billed these prices. The runs used a Claude subscription, and both columns "
            'say what the same tokens cost at Anthropic\'s list prices. "Nothing cached" is the '
            f"fair comparison. {_as_run(report)} Both leave out calls that failed, and the failed "
            "attempts of cases that were run again."
        ),
        *_long_prompts(report),
    ]


def _long_prompts(report: dict) -> list[str]:
    """How much of the price of W comes from the higher price of long prompts."""
    short, long = (report["price_by_length"][name] for name in ("up_to_limit", "over_limit"))
    if not (short["n_cases"] and long["n_cases"]):
        return []
    prices = [
        _usd(group["usd_per_case_nothing_cached"][arm])
        for group in (short, long)
        for arm in ("W", "E")
    ]
    whole, agent = report["versions"]["W"], report["versions"]["E"]
    return [
        (
            f"The model costs five times as much per token when a prompt is longer than "
            f'{LONG_PROMPT_TOKENS:,} tokens. "{whole}" goes over that in {long["n_cases"]} cases '
            f"and costs {prices[2]} there, against {prices[3]} for \"{agent}\". In the other "
            f"{short['n_cases']} it costs {prices[0]} against {prices[1]}, so there the agent "
            "saves little. Many questions about one agreement, asked in a row, could also reuse "
            f'the stored agreement and make "{whole}" much cheaper. That was not measured.'
        )
    ]


def _sent_back(steps: dict) -> str:
    """How much of the table is about the form of an answer and not about its content."""
    gained, lost = steps["gained"], steps["lost"]
    unusable = steps["of_these_by_an_unusable_answer"]
    said = [
        (
            "An answer is sent back if a quote in it is not in the agreement, or if it cannot be used "
            "at all, because it breaks the required format."
        )
    ]
    if n := len(gained["repair"]):
        n_unusable = len(unusable["gained_by_repair"])
        said.append(
            f"Of the {_count(n, 'case')} gained by sending an answer back, {n_unusable} had an "
            f"answer that could not be used and {n - n_unusable} a quote that is not in the "
            "agreement."
        )
    if by_format := unusable["lost_by_weighing"]:
        won_back = len(set(by_format) & set(gained["repair"]))
        said.append(
            f"Of the {_count(len(lost['weighing']), 'case')} lost after weighing, {len(by_format)} "
            f"had an answer that could not be used, and {won_back} of these were won back when it "
            "was sent back."
        )
    if by_format := unusable["gained_by_weighing"]:
        said.append(
            f"Of the {_count(len(gained['weighing']), 'case')} gained after weighing, "
            f"{len(by_format)} had a draft that could not be used."
        )
    return " ".join(said)


def _steps(report: dict) -> list[str]:
    steps = report["steps_of_the_weighing_agent"][report["main_set"]]
    fixed = report["comparisons"]["fixed"]["weighing"]
    changed = steps["different_answer_after_weighing"]
    rows = [
        [label, steps["correct_after"][step]]
        + (["", ""] if step == "draft" else [len(steps[way][step]) for way in ("gained", "lost")])
        for step, label in E_STEPS.items()
    ]
    lines = [
        "## What each step of the agent that weighs did",
        table(["Step", "Correct after it", "Gained", "Lost"], rows),
        (
            f"After weighing, the agent chose a different answer in {_count(sum(changed.values()), 'case')}: "
            f"{changed['became_right']} became right, {changed['became_wrong']} became wrong and "
            f"{changed['still_wrong']} stayed wrong. A case can also be gained or lost with the same "
            "answer, because its quotes changed. A second look alone can change an answer, so this "
            "table does not show that weighing helps. Only the comparison with the agent without "
            "that step can."
        ),
        _sent_back(steps),
    ]
    if n := steps["stopped_before_an_answer_after_weighing"]:
        lines.append(f"{_count(n, 'case')} stopped between the draft and the next answer.")
    if "statement" in fixed:
        lines.append(fixed["statement"])
    listed = [
        f"- {E_STEPS[step]}, {what}: {', '.join(found[step])}"
        for step in ("weighing", "repair")
        for what, found in (("gained", steps["gained"]), ("lost", steps["lost"]))
        if found[step]
    ]
    if listed:
        lines += ["The cases:", "\n".join(listed)]
    ahead, behind = steps["ahead_of_one_search"], steps["behind_one_search"]
    lines += [
        (
            "Where the agent and one search differ, this is the step that last decided the agent's "
            "result:"
        ),
        table(
            ["", *E_STEPS.values()],
            [
                ["Only the agent is correct", *(len(ahead[step]) for step in E_STEPS)],
                ["Only one search is correct", *(len(behind[step]) for step in E_STEPS)],
            ],
        ),
    ]
    return lines


def _questions(report: dict) -> list[str]:
    arms = ("A1", "E", "W")
    rows = [
        [QUESTION_BY_ID[question].gloss, each["n"]]
        + [each["versions"][arm]["correct"] for arm in arms]
        for question, each in report["per_question"].items()
    ]
    return [
        "## Question by question",
        (
            "One search uses one search text per question, so a poor text costs it every case of that "
            "question."
        ),
        table(["Question", "Cases", *(_name(report, arm) for arm in arms)], rows),
    ]


def _process(report: dict) -> list[str]:
    costs, names, made = report["effort_and_cost"], report["versions"], report["made_with"]

    def per_version(value) -> str:
        found = {arm: value(cost) for arm, cost in costs.items()}
        return "; ".join(f"{names[arm]}, {n}" for arm, n in found.items() if n)

    fired = [
        f"- {what}: {found}"
        for step, what in HARNESS_STEPS.items()
        if (found := per_version(lambda cost, step=step: cost["steps_fired"].get(step)))
    ]
    lines = ["## How the run went"]
    if fired:
        lines += ["In how many cases the program around the model stepped in:", "\n".join(fired)]
    else:
        lines.append("The program around the model never had to step in.")

    again = per_version(lambda cost: cost["cases_run_again"])
    lost = sum(cost["usd_of_earlier_attempts"] for cost in costs.values())
    facts = [
        f"- Cases run again after the model service failed them: {again or 'none'}."
        + (f" The failed attempts used {_usd(lost)} at list price." if again else ""),
        (
            "- Failed calls repeated within a case: "
            f"{per_version(lambda cost: cost['failed_calls_repeated']) or 'none'}."
        ),
    ]
    if extra := per_version(lambda cost: cost["extra_attempts_inside_the_tool"]):
        facts.append(f"- Extra attempts made inside the command line tool: {extra}.")
    if not report["pauses"]:
        facts.append("- Pauses: none recorded.")
    for pause in report["pauses"]:
        reason = " ".join(pause["reason"].split()).rstrip(".")
        facts.append(
            f'- Pause of "{names[pause["arm"]]}" at {pause["time"]}: {reason}. '
            f"{pause['n_finished']} of {pause['n_cases']} cases were finished. "
            f"{_count(len(pause['cases_to_run_again']), 'case')} had begun and started again, "
            f"and {_usd(pause['usd_lost'])} of usage at list price was lost."
        )
    frozen = made["frozen_at_commit"]
    facts.append(
        f"- Settings: {made['model']}, effort {made['effort']}, claude command line tool "
        f"{made['tool_version']}, version {made['harness_version']} of the program around the model."
        + (f" Everything was frozen at commit {frozen} before the test." if frozen else "")
    )
    if not frozen and len(made["code_versions"]) > 1:
        facts.append("- The versions did not all run on the same state of the code.")
    if given := report["go_ahead"]:
        correct = given["development"]["correct"]
        facts.append(
            f"- The agent was not ahead on the development cases ({correct['E']} correct against "
            f"{correct['A1']}). The owner decided to run the test anyway: {given['reason']}"
        )
    return [*lines, "Repeats, pauses and settings:", "\n".join(facts), *_tuning(report)]


def _tuning(report: dict) -> list[str]:
    rounds = report["tuning"]
    lines = ["### Tuning"]
    if not rounds:
        return [*lines, "No development run has been written down yet."]
    lines += [
        f"{_count(len(rounds) - 1, 'round')} of changes, on development cases only:",
        "\n".join(f"- Round {r['round']}: {r['changed']} Reason: {r['why']}" for r in rounds[1:]),
        "Correct and fully cited answers on the development cases:",
        table(
            ["Version", "Before tuning", *(f"After round {r['round']}" for r in rounds[1:])],
            [
                [name, *(r["correct"][arm] for r in rounds)]
                for arm, name in report["versions"].items()
            ],
        ),
    ]
    return [line for line in lines if line]


def _limits(report: dict) -> list[str]:
    main = report["sets"][report["main_set"]]
    limits = [
        (
            f"**Few questions and agreements.** {main['n_questions']} questions and "
            f"{main['n_agreements']} agreements. The result says little about others."
        ),
        (
            "**One run per case.** The same model can answer differently the next time, so part of "
            "every difference is noise."
        ),
        f"**One model.** Only {report['made_with']['model']} was tested.",
        (
            "**The model may know the answers.** The dataset has been public since January 2023, so "
            "it may have been in the training data. All versions share this, but it can raise every "
            "score."
        ),
        (
            "**The written procedure gives a hint.** For five of the questions (form of payment, "
            "no-shop liability, ordinary course, Material Adverse Effect wording, fiduciary duties), "
            f'the notes that "{report["versions"]["D"]}" reads list the most common answer first. '
            "The short notes that other versions get were made from these, without the lines that "
            "name the answers."
        ),
        (
            "**Where the notes come from.** They were committed together with the first results on "
            "24 of the test cases, so nothing proves that they were written without knowing those. "
            "The 143 other cases had not been run."
        ),
        (
            "**Extra text in every prompt.** The command line tool adds a few lines of its own, such "
            "as the date, the operating system and the email address of the account. They do not "
            "depend on the version."
        ),
        (
            "**Wording of the questions.** Their plain wording is not the lawyers'. It was written for this "
            "project."
        ),
    ]
    return ["## Limits", "\n".join(f"- {limit}" for limit in limits)]


def render(report: dict) -> str:
    parts = [_opening, _versions, _main_table, _fixed_table, _sets, _cost, _steps, _questions]
    parts += [_process, _limits]
    return "\n\n".join(block for part in parts for block in part(report)) + "\n"


def generate(
    stage: str,
    preview: bool = False,
    *,
    manifest_path: Path = FINAL_MANIFEST_PATH,
    freeze_path: Path = FINAL_FREEZE_PATH,
    tuning_path: Path = TUNING_PATH,
    go_ahead_path: Path = FINAL_GO_AHEAD_PATH,
    out_dir: Path = REPORTS_DIR,
) -> list[Path]:
    """Write the report from committed files alone: no clock, commit or machine paths."""
    cases = load_case_set(stage)
    if stage == "test":
        cases += [c for c in load_case_set("counterfactual") if c["kind"] == "redacted"]
    runs, pauses = load_runs(stage, manifest_path)
    report = build_report(
        stage=stage,
        cases=cases,
        used_earlier=set(load_subset_case_ids()),
        runs=runs,
        freeze=_read_json(freeze_path) if stage == "test" else None,
        pauses=pauses,
        tuning=_read_json(tuning_path),
        go_ahead=_read_json(go_ahead_path, default={}) if stage == "test" else {},
        preview=preview,
    )
    name = REPORT_NAMES[stage] + ("_preview" if preview else "")
    written = [out_dir / f"{name}.json", out_dir / f"{name}.md"]
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    written[0].write_text(text, encoding="utf-8")
    written[1].write_text(render(report), encoding="utf-8")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dealpoint.eval.final_report")
    parser.add_argument("stage", choices=sorted(REPORT_NAMES))
    parser.add_argument("--preview", action="store_true", help="accept an unfinished run")
    parser.add_argument("--readme", action="store_true", help="also write the README's table")
    args = parser.parse_args(argv)
    if args.readme and (args.stage != "test" or args.preview):
        parser.error("the README shows only the finished test")
    try:
        written = generate(args.stage, args.preview)
        if args.readme:
            written += final_readme.write(_read_json(written[0]))
    except (ReportError, ResultsFileError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print("\n".join(str(path) for path in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
