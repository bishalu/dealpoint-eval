"""The README's two generated blocks say what the reports say."""

from __future__ import annotations

import json
import re

import pytest

from dealpoint.config import FOUR_ARM_JSON_PATH, PARETO_JSON_PATH, README_PATH, REPO_ROOT
from dealpoint.eval.scoreboard import cost_text, interval_text, percent

pytestmark = [pytest.mark.gate_m4, pytest.mark.gate_m6, pytest.mark.gate_m7]


def _block(name: str) -> str:
    readme = README_PATH.read_text(encoding="utf-8")
    match = re.search(f"<!-- BEGIN {name} -->(.*?)<!-- END {name} -->", readme, re.DOTALL)
    assert match, f"README.md has no {name} block"
    return match.group(1)


@pytest.mark.parametrize(
    ("name", "report_path"), [("RESULTS", FOUR_ARM_JSON_PATH), ("PARETO", PARETO_JSON_PATH)]
)
def test_block_is_one_table_of_the_reports_scores(name, report_path):
    block = _block(name)
    scoreboard = json.loads(report_path.read_text(encoding="utf-8"))["scoreboard"]
    rows = {
        cells[0]: cells[1:]
        for line in block.splitlines()
        if line.startswith("| ")
        for cells in [[cell.strip() for cell in line.strip("|").split("|")]]
    }
    assert block.count("|---|") > 0
    assert len(rows) == len(scoreboard["scores"]) + 1  # and the header
    for score in scoreboard["scores"]:
        cells = rows[score["name"]]
        assert f"{score['correct']} of {score['n_answerable']}" in cells
        assert interval_text(score["correct_interval"]) in cells
        assert percent(score["completion_rate"]) in cells
        assert cost_text(score["usd_per_case"]) in cells


@pytest.mark.parametrize("name", ["RESULTS", "PARETO"])
def test_block_claims_no_winner_and_links_the_rule_and_the_details(name):
    block = _block(name)
    assert "not distinguishable" in block or "no difference is distinguishable" in block
    assert "improve" not in block
    links = re.findall(r"\]\(([^)]+)\)", block)
    assert "docs/scoring.md" in links
    for link in links:
        assert (REPO_ROOT / link).is_file(), link
