"""The scoring rule of docs/scoring.md: how each case ended, and what counts as correct.

Works from saved result rows, so a finished run can be scored again at no cost.
Every assigned case is counted. A case with no row is a miss, not a gap.
"""

from __future__ import annotations

from collections import Counter

ANSWERABLE = "answerable"
REDACTED = "redacted"
OUT_OF_SCOPE = "out_of_scope"

# How a case ended, for every kind of case.
ENDINGS = (
    "answered",
    "chosen_abstention",
    "forced_abstention",
    "tool_limit",
    "failed",
    "missing",
)
UNFINISHED = ("tool_limit", "failed", "missing")
# On an answerable case, "answered" splits into these three.
ANSWERS = ("correct", "right_answer_bad_citation", "wrong_answer")


def has_no_answer(case: dict) -> bool:
    return case["case_set"] == "counterfactual"


def case_group(case: dict) -> str:
    group = case["kind"] if has_no_answer(case) else ANSWERABLE
    if group not in (ANSWERABLE, REDACTED, OUT_OF_SCOPE):
        raise ValueError(f"case {case['case_id']} has an unknown kind: {group!r}")
    return group


def abstention_correct(case: dict, status: str, forced: object) -> bool:
    """Whether the model itself rightly chose to answer, or rightly chose not to.

    A run stopped by the tool limit or by a failure chose neither. `forced` is the
    reason the harness replaced the answer with an abstention, if it did.
    """
    if has_no_answer(case):
        return status == "ABSTAINED" and not forced
    return status == "ANSWERED"


def ending(row: dict | None) -> str:
    """How a case ended. Runs saved before `forced_abstention` existed had none."""
    if row is None:
        return "missing"
    record = row["record"]
    if record["status"] == "ABSTAINED":
        return "forced_abstention" if record.get("forced_abstention") else "chosen_abstention"
    endings = {"ANSWERED": "answered", "CAP_HIT": "tool_limit", "EXECUTION_FAILED": "failed"}
    return endings[record["status"]]


def fully_correct(scores: dict) -> bool:
    """The headline rule for one answer: right, every quote real, one on the lawyers' passage."""
    needed = ("answer_correct", "citation_verbatim", "citation_gold_overlap")
    return all(scores[name] for name in needed)


def outcome(case: dict, row: dict | None) -> str:
    """The case's ending, with an answer to an answerable case judged as one of `ANSWERS`."""
    end = ending(row)
    if row is None or end != "answered" or has_no_answer(case):
        return end
    scores = row["scores"]
    if fully_correct(scores):
        return "correct"
    return "right_answer_bad_citation" if scores["answer_correct"] else "wrong_answer"


def outcomes(cases: list[dict], rows: list[dict]) -> dict[str, str]:
    """case_id -> outcome for every assigned case, in the order assigned."""
    by_id = {row["case_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("a case appears twice in the same results")
    unassigned = by_id.keys() - {case["case_id"] for case in cases}
    if unassigned:
        raise ValueError(f"results for cases that were not assigned: {sorted(unassigned)}")
    return {case["case_id"]: outcome(case, by_id.get(case["case_id"])) for case in cases}


def _share(count: int, total: int) -> float | None:
    return count / total if total else None


def tally(cases: list[dict], rows: list[dict]) -> dict:
    """Counts and rates for one version over its assigned cases.

    The headline and the rates beside it are over the answerable cases. The two
    kinds of no-answer case are counted apart.
    """
    result = outcomes(cases, rows)
    counts = {group: Counter() for group in (ANSWERABLE, REDACTED, OUT_OF_SCOPE)}
    for case in cases:
        counts[case_group(case)][result[case["case_id"]]] += 1

    answerable = counts[ANSWERABLE]
    n = answerable.total()
    usd = sum(row["usd"] for row in rows)
    return {
        "n_answerable": n,
        "correct": answerable["correct"],
        "correct_rate": _share(answerable["correct"], n),
        "right_answers": answerable["correct"] + answerable["right_answer_bad_citation"],
        "completion_rate": _share(n - sum(answerable[end] for end in UNFINISHED), n),
        "wrong_answer_rate": _share(answerable["wrong_answer"], n),
        "chosen_abstention_rate": _share(answerable["chosen_abstention"], n),
        "forced_abstention_rate": _share(answerable["forced_abstention"], n),
        "outcomes": {name: answerable[name] for name in (*ANSWERS, *ENDINGS[1:])},
        "no_answer_cases": {
            group: {
                "n": counts[group].total(),
                "correct": counts[group]["chosen_abstention"],
                "outcomes": {name: counts[group][name] for name in ENDINGS},
            }
            for group in (REDACTED, OUT_OF_SCOPE)
        },
        "n_cases_run": len(rows),
        "total_usd": round(usd, 6),
        "usd_per_case": _share(usd, len(rows)),
    }
