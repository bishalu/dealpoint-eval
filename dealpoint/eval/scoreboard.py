"""Tables under the rule of docs/scoring.md, for the reports and docs/results-earlier.md.

A leg is one version of the system run on one model:
`{"name", "version", "model", "cases", "rows"}`, where `cases` are the cases it was
assigned, whether or not a row exists for each.
"""

from __future__ import annotations

import itertools
from pathlib import Path

from dealpoint.eval.paired_comparison import (
    bootstrap_interval,
    compare,
    correct_by_case,
    verdict,
)
from dealpoint.eval.scoring_rule import ANSWERABLE, case_group, tally
from dealpoint.eval.subset import load_subset_cases

RULE_PATH = "docs/scoring.md"
_TRANCHES = {"full": None, "tranche_1": 1, "tranche_2": 2}


def assigned_cases(entry: dict) -> list[dict]:
    """The cases that a manifest entry's run was given, whatever its results file holds."""
    cases = load_subset_cases("test_subset_v1", _TRANCHES[entry.get("tranche", "full")])
    if len(cases) != entry["n_cases"]:
        raise ValueError(
            f"{entry['results_path']}: the manifest says {entry['n_cases']} cases, "
            f"but its case list has {len(cases)}"
        )
    return cases


def score_leg(leg: dict) -> dict:
    cases = [c for c in leg["cases"] if case_group(c) == ANSWERABLE]
    old_rule = [row["scores"]["grounded_accuracy"] for row in leg["rows"]]
    return {
        "name": leg["name"],
        "version": leg["version"],
        "model": leg["model"],
        **tally(leg["cases"], leg["rows"]),
        "correct_interval": bootstrap_interval(cases, correct_by_case(cases, _rows(leg, cases))),
        "n_agreements": len({c["agreement_id"] for c in cases}),
        "grounded_accuracy_scored_only": {
            "correct": sum(value is True for value in old_rule),
            "scored": sum(value is not None for value in old_rule),
        },
        "majority_answer_correct": sum(c["majority_answer"] == c["gold_answer"] for c in cases),
    }


def _rows(leg: dict, cases: list[dict]) -> list[dict]:
    ids = {c["case_id"] for c in cases}
    return [row for row in leg["rows"] if row["case_id"] in ids]


def on_shared_cases(legs: list[dict]) -> list[dict]:
    """The same legs, cut down to the cases that all of them were assigned."""
    shared = set.intersection(*({c["case_id"] for c in leg["cases"]} for leg in legs))
    cut = []
    for leg in legs:
        cases = [c for c in leg["cases"] if c["case_id"] in shared]
        cut.append({**leg, "cases": cases, "rows": _rows(leg, cases)})
    return cut


def compare_all(legs: list[dict]) -> list[dict]:
    pairs = [compare(a, b) for a, b in itertools.combinations(legs, 2)]
    return [{**pair, "verdict": verdict(pair)} for pair in pairs]


# --- rendering ---------------------------------------------------------------


def percent(share: float | None) -> str:
    return "n/a" if share is None else f"{share * 100:.0f}%"


def interval_text(interval) -> str:
    return "n/a" if interval is None else f"{percent(interval[0])} to {percent(interval[1])}"


def points_text(interval) -> str:
    """An interval for a difference between two shares, in percentage points."""
    if interval is None:
        return "n/a"
    return f"{interval[0] * 100:+.0f} to {interval[1] * 100:+.0f} points"


def cost_text(usd: float | None) -> str:
    return "n/a" if usd is None else f"${usd:.4f}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _headline_table(scores: list[dict]) -> str:
    rows = []
    for s in scores:
        o = s["outcomes"]
        rows.append(
            [
                s["name"],
                f"{s['correct']} of {s['n_answerable']}",
                interval_text(s["correct_interval"]),
                o["right_answer_bad_citation"],
                o["wrong_answer"],
                o["chosen_abstention"],
                o["forced_abstention"],
                o["tool_limit"],
                o["failed"],
                o["missing"],
                percent(s["completion_rate"]),
                cost_text(s["usd_per_case"]),
            ]
        )
    return table(
        [
            "run",
            "correct and fully cited",
            "95% interval",
            "right answer, citation failed",
            "wrong answer",
            "chose to abstain",
            "forced to abstain",
            "tool limit",
            "failed",
            "missing",
            "finished",
            "cost per case",
        ],
        rows,
    )


def _no_answer_table(scores: list[dict]) -> str:
    rows = []
    for s in scores:
        redacted = s["no_answer_cases"]["redacted"]
        o = redacted["outcomes"]
        rows.append(
            [
                s["name"],
                f"{redacted['correct']} of {redacted['n']}",
                o["forced_abstention"],
                o["answered"],
                o["tool_limit"],
                o["failed"],
                o["missing"],
            ]
        )
    return table(
        [
            "run",
            "chose to abstain (correct)",
            "forced to abstain",
            "answered anyway",
            "tool limit",
            "failed",
            "missing",
        ],
        rows,
    )


def _answer_table(scores: list[dict]) -> str:
    rows = []
    for s in scores:
        old = s["grounded_accuracy_scored_only"]
        rows.append(
            [
                s["name"],
                f"{s['right_answers']} of {s['n_answerable']}",
                f"{s['majority_answer_correct']} of {s['n_answerable']}",
                f"{old['correct']} of {old['scored']}",
            ]
        )
    return table(
        [
            "run",
            "right answer, citation ignored",
            "always giving the most common answer",
            "old `grounded_accuracy`, scored cases only",
        ],
        rows,
    )


def _comparison_table(comparisons: list[dict]) -> str:
    rows = [
        [
            f"{c['a']} and {c['b']}",
            f"{c['n_shared']} ({c['n_agreements']} agreements)",
            f"{c['correct_a']} and {c['correct_b']}",
            f"{len(c['only_a_correct'])} and {len(c['only_b_correct'])}",
            points_text(c["interval"]),
            f"{c['p_value']:.2f}" if c["p_value"] >= 0.01 else f"{c['p_value']:.1e}",
            c["verdict"],
        ]
        for c in comparisons
    ]
    return table(
        [
            "pair",
            "shared cases",
            "correct",
            "only one correct",
            "95% interval, second minus first",
            "p",
            "verdict",
        ],
        rows,
    )


def render(scores: list[dict], comparisons: list[dict]) -> list[str]:
    """The report section, as markdown lines."""
    return f"""\
The rule, and why it replaced the old one, is in [{RULE_PATH}](../../{RULE_PATH}).

### Answerable cases

Every assigned case counts. An unfinished case is a miss.

{_headline_table(scores)}

### Cases whose clause was deleted

Only an abstention that the model chose is correct. The out-of-scope cases are left out,
because ABSTAIN was the only answer that they allowed.

{_no_answer_table(scores)}

### Pairs, case by case

p is an exact McNemar test, not adjusted for the number of pairs. The interval resamples
agreements. A difference counts as more than chance only if p is below 0.05 and the interval
leaves out zero.

{_comparison_table(comparisons)}

### Secondary: the answer alone

The most common answer needs no reading and has no citation, so compare it with the first
column and not with the headline.

{_answer_table(scores)}
""".split("\n")


def write_block(path: Path, name: str, text: str) -> None:
    """Replace what stands between the page's BEGIN and END markers of this name."""
    begin, end = f"<!-- BEGIN {name} -->\n", f"\n<!-- END {name} -->"
    page = path.read_text(encoding="utf-8")
    if page.count(begin) != 1 or page.count(end) != 1:
        raise ValueError(f"{path} must have one {name} block")
    before, rest = page.split(begin)
    path.write_text(before + begin + text + end + rest.split(end)[1], encoding="utf-8")


def earlier_versions(scores: list[dict], comparisons: list[dict]) -> str:
    """The table of versions in docs/results-earlier.md, with links from that folder."""
    rows = [
        [
            s["name"],
            f"{s['correct']} of {s['n_answerable']}",
            interval_text(s["correct_interval"]),
            percent(s["wrong_answer_rate"]),
            percent(s["completion_rate"]),
            "{correct} of {n}".format(**s["no_answer_cases"]["redacted"]),
            cost_text(s["usd_per_case"]),
        ]
        for s in scores
    ]
    header = [
        "version",
        "correct",
        "95% interval",
        "wrong answer",
        "finished",
        "abstained when the clause was deleted",
        "cost per case",
    ]
    return f"""\
Correct means the right answer, with every quote found word for word in the agreement and at \
least one quote from the lawyers' passage. A case that a version did not finish is a miss \
([the full rule](scoring.md)).

{table(header, rows)}

Comparing versions on the same model: {closest_call(comparisons)} The 24 cases come from 11 agreements, were picked because the most \
common answer to them is wrong, and were also used to find faults in the runner, so they are \
neither typical nor an untouched test. The rows with 12 cases cover half of them, so compare \
those only with each other. All outcomes and tests are in \
[data/reports/four_arm.md](../data/reports/four_arm.md)."""


def earlier_models(scores: list[dict], shared: list[dict], comparisons: list[dict]) -> str:
    """The table of models in docs/results-earlier.md. `shared` scores the cases that all ran."""
    n_shared = shared[0]["n_answerable"]
    rows = [
        [
            s["name"],
            f"{s['correct']} of {s['n_answerable']}",
            interval_text(s["correct_interval"]),
            f"{same['correct']} of {same['n_answerable']}",
            percent(s["completion_rate"]),
            cost_text(s["usd_per_case"]),
        ]
        for s, same in zip(scores, shared, strict=True)
    ]
    header = [
        "model",
        "correct",
        "95% interval",
        f"on the {n_shared} cases all ran",
        "finished",
        "cost per case",
    ]
    return f"""\
Version D with only the model changed, scored by [the same rule](scoring.md). \
Comparing every pair: {closest_call(comparisons)} Details are in [data/reports/pareto.md](../data/reports/pareto.md).

{table(header, rows)}"""


def closest_call(comparisons: list[dict]) -> str:
    """In words, whether any compared pair can be told apart."""
    found = [c for c in comparisons if c["distinguishable"]]
    if found:
        listed = "; ".join(
            f"{c['a']} and {c['b']} ({c['correct_a']} and {c['correct_b']} of "
            f"{c['n_shared']}, p = {c['p_value']:.3f})"
            for c in found
        )
        return f"these pairs differ by more than chance would explain: {listed}."
    smallest = min(c["p_value"] for c in comparisons)
    interval_only = sum(c["interval_excludes_zero"] for c in comparisons)
    also = (
        f" For {interval_only} of the {len(comparisons)} pairs, the bootstrap interval alone "
        "leaves out zero."
        if interval_only
        else ""
    )
    return (
        "no difference is distinguishable from chance "
        f"(smallest p = {smallest:.2f}, exact McNemar test).{also}"
    )
