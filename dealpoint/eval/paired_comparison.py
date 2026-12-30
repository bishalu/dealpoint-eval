"""Is the difference between two versions more than chance? See docs/scoring.md.

Two views of the same cases: an exact McNemar test on the cases where only one
version is correct, and a bootstrap interval that resamples whole agreements,
because questions about one agreement are not independent.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

from dealpoint.agent.harness import harness_version
from dealpoint.config import SEED
from dealpoint.eval.scoring_rule import ANSWERABLE, case_group, outcomes

RESAMPLES = 10_000
SIGNIFICANCE = 0.05


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided p-value: a fair coin splitting the disagreements at least this unevenly."""
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)


def bootstrap_interval(cases: list[dict], value: dict[str, int]) -> tuple[float, float] | None:
    """95% interval for the mean of `value` (by case id), resampling agreements."""
    by_agreement: dict[str, list[int]] = defaultdict(list)
    for case in cases:
        by_agreement[case["agreement_id"]].append(value[case["case_id"]])
    if not by_agreement:
        return None
    groups = [(sum(values), len(values)) for _, values in sorted(by_agreement.items())]
    rng = random.Random(SEED)
    means = []
    for _ in range(RESAMPLES):
        sample = rng.choices(groups, k=len(groups))
        means.append(sum(total for total, _ in sample) / sum(n for _, n in sample))
    means.sort()
    cut = round(RESAMPLES * 0.025)
    return means[cut], means[-cut - 1]


def correct_by_case(cases: list[dict], rows: list[dict]) -> dict[str, int]:
    """case_id -> 1 or 0 for the headline, over the answerable cases."""
    answerable = {c["case_id"] for c in cases if case_group(c) == ANSWERABLE}
    return {
        case_id: int(result == "correct")
        for case_id, result in outcomes(cases, rows).items()
        if case_id in answerable
    }


def require_one_harness(legs: list[dict]) -> None:
    """Runs made with different settings around the model are not comparable."""
    versions = {leg["name"]: {harness_version(row) for row in leg["rows"]} for leg in legs}
    if len(set().union(*versions.values())) > 1:
        listed = ", ".join(f"{name}: {sorted(found)}" for name, found in versions.items())
        raise ValueError(f"these runs were made with different harness versions ({listed})")


def compare(a: dict, b: dict) -> dict:
    """Compare two versions on the answerable cases that both were assigned.

    `a` and `b` are `{"name", "cases", "rows"}`, and both ran on the same harness.
    """
    require_one_harness([a, b])
    correct_a = correct_by_case(a["cases"], a["rows"])
    correct_b = correct_by_case(b["cases"], b["rows"])
    shared = [c for c in a["cases"] if c["case_id"] in correct_a and c["case_id"] in correct_b]
    ids = [c["case_id"] for c in shared]
    change = {case_id: correct_b[case_id] - correct_a[case_id] for case_id in ids}
    only_a = sorted(case_id for case_id in ids if change[case_id] < 0)
    only_b = sorted(case_id for case_id in ids if change[case_id] > 0)

    p_value = mcnemar_exact(len(only_a), len(only_b))
    interval = bootstrap_interval(shared, change)
    excludes_zero = interval is not None and (interval[0] > 0 or interval[1] < 0)
    return {
        "a": a["name"],
        "b": b["name"],
        "n_shared": len(ids),
        "n_agreements": len({c["agreement_id"] for c in shared}),
        "correct_a": sum(correct_a[case_id] for case_id in ids),
        "correct_b": sum(correct_b[case_id] for case_id in ids),
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "difference": sum(change.values()) / len(ids) if ids else None,
        "interval": interval,
        "p_value": p_value,
        "interval_excludes_zero": excludes_zero,
        "distinguishable": p_value < SIGNIFICANCE and excludes_zero,
    }


def result(comparison: dict) -> str:
    """How `b` did against `a`: "better", "worse" or "not distinguishable"."""
    if not comparison["distinguishable"]:
        return "not distinguishable"
    return "better" if comparison["difference"] > 0 else "worse"


def verdict(comparison: dict) -> str:
    """In words. Both views must agree before a difference is called real."""
    c = comparison
    if not c["n_shared"]:
        return "no cases in common"
    if not c["distinguishable"]:
        only_one = c["interval_excludes_zero"] or c["p_value"] < SIGNIFICANCE
        return "not distinguishable from chance" + (" (the two methods disagree)" * only_one)
    better = c["b"] if c["difference"] > 0 else c["a"]
    return f"{better} is correct on more of these cases than chance would explain"
