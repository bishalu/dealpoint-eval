"""The paired test and the interval that resamples agreements."""

from __future__ import annotations

import pytest

from dealpoint.eval.paired_comparison import bootstrap_interval, compare, mcnemar_exact, verdict


def _leg(name: str, correct: list[bool | None], per_agreement: int = 1) -> dict:
    """One case per entry. None means the run has no row for it."""
    cases = [
        {"case_id": f"c{i}", "case_set": "test", "agreement_id": f"a{i // per_agreement}"}
        for i in range(len(correct))
    ]
    rows = [
        {
            "case_id": f"c{i}",
            "record": {"status": "ANSWERED"},
            "scores": {
                "answer_correct": value,
                "citation_verbatim": True,
                "citation_gold_overlap": True,
            },
        }
        for i, value in enumerate(correct)
        if value is not None
    ]
    return {"name": name, "cases": cases, "rows": rows}


@pytest.mark.parametrize(
    ("only_a", "only_b", "p"),
    [(0, 0, 1.0), (1, 0, 1.0), (3, 3, 1.0), (6, 2, 74 / 256), (0, 5, 2 / 32), (0, 6, 2 / 64)],
)
def test_mcnemar_exact_matches_the_binomial_by_hand(only_a, only_b, p):
    assert mcnemar_exact(only_a, only_b) == pytest.approx(p)
    assert mcnemar_exact(only_b, only_a) == pytest.approx(p)


def test_five_shared_cases_never_prove_an_improvement():
    comparison = compare(_leg("C", [False] * 5), _leg("D", [True] * 5))
    assert comparison["difference"] == 1.0
    assert not comparison["distinguishable"]
    assert verdict(comparison).startswith("not distinguishable from chance")


def test_a_large_consistent_difference_is_called_more_than_chance():
    comparison = compare(_leg("C", [False] * 12), _leg("D", [True] * 12))
    assert comparison["distinguishable"]
    assert verdict(comparison).startswith("D is correct on more")


def test_a_case_one_version_never_finished_counts_against_it():
    comparison = compare(_leg("A", [True, True]), _leg("B", [True, None]))
    assert (comparison["n_shared"], comparison["correct_b"]) == (2, 1)
    assert comparison["only_a_correct"] == ["c1"]


def test_only_cases_assigned_to_both_are_compared():
    comparison = compare(_leg("A", [True] * 4), _leg("B", [True, False]))
    assert (comparison["n_shared"], comparison["correct_a"], comparison["correct_b"]) == (2, 2, 1)


def test_interval_resamples_agreements_not_cases():
    """Ten identical cases per agreement carry no more information than one."""
    pattern = [True, False, True, False]
    alone = _leg("A", pattern)
    repeated = _leg("A", [value for value in pattern for _ in range(10)], per_agreement=10)
    intervals = [
        bootstrap_interval(
            leg["cases"], {r["case_id"]: int(r["scores"]["answer_correct"]) for r in leg["rows"]}
        )
        for leg in (alone, repeated)
    ]
    assert intervals[0] == intervals[1]
    assert intervals[0] == (0.0, 1.0)
