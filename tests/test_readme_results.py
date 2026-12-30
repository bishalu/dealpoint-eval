"""The generated blocks of the README and of docs/results-earlier.md say what the reports say."""

from __future__ import annotations

import json
import re
import runpy
import shutil
from xml.etree import ElementTree

import pytest

from dealpoint.config import (
    EARLIER_RESULTS_PATH,
    EVALUATION_PATH,
    FINAL_CHART_PATHS,
    FOUR_ARM_JSON_PATH,
    PARETO_JSON_PATH,
    README_PATH,
    REPORTS_DIR,
)
from dealpoint.eval import final_readme, final_report
from dealpoint.eval.scoreboard import cost_text, interval_text, percent, write_block

pytestmark = [pytest.mark.gate_m4, pytest.mark.gate_m6, pytest.mark.gate_m7]


def _block(name: str) -> str:
    page = EARLIER_RESULTS_PATH.read_text(encoding="utf-8")
    match = re.search(f"<!-- BEGIN {name} -->(.*?)<!-- END {name} -->", page, re.DOTALL)
    assert match, f"the page has no {name} block"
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
    assert "scoring.md" in links
    for link in links:
        assert (EARLIER_RESULTS_PATH.parent / link).is_file(), link


def test_the_earlier_results_say_first_that_they_do_not_compare():
    opening = EARLIER_RESULTS_PATH.read_text(encoding="utf-8").split("\n## ")[0]
    assert "Do not compare them with the final test" in opening
    assert "listed first" in opening and "1,500 characters" in opening
    readme = README_PATH.read_text(encoding="utf-8")
    assert "docs/results-earlier.md" in readme
    assert "BEGIN RESULTS" not in readme and "BEGIN PARETO" not in readme


@pytest.mark.parametrize("page", ["", "<!-- BEGIN X -->\na\n<!-- END X -->\n" * 2])
def test_a_page_without_one_clear_place_for_the_block_is_left_alone(page, tmp_path):
    path = tmp_path / "page.md"
    path.write_text(page)
    with pytest.raises(ValueError, match="one X block"):
        write_block(path, "X", "new")
    assert path.read_text() == page


# --- the final test -------------------------------------------------------------


@pytest.fixture(scope="module")
def final() -> dict:
    return json.loads((REPORTS_DIR / "final.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("stage", ["test", "dev"])
def test_the_final_reports_are_up_to_date(stage, tmp_path):
    for made in final_report.generate(stage, out_dir=tmp_path):
        assert made.read_bytes() == (REPORTS_DIR / made.name).read_bytes(), made.name


def test_the_tables_and_the_charts_are_up_to_date(final, tmp_path):
    """If this fails, run `just final-report test --readme`."""
    readme = shutil.copy(README_PATH, tmp_path / "README.md")
    page = shutil.copy(EVALUATION_PATH, tmp_path / "evaluation.md")
    charts = {theme: tmp_path / path.name for theme, path in FINAL_CHART_PATHS.items()}
    made = final_readme.write(final, readme, page, charts)
    originals = [README_PATH, EVALUATION_PATH, *FINAL_CHART_PATHS.values()]
    for path, committed in zip(made, originals, strict=True):
        assert path.read_bytes() == committed.read_bytes(), committed.name


def test_the_full_table_has_the_versions_best_first(final):
    rows = [line.strip("| ").split(" | ") for line in final_readme.results_table(final).split("\n")]
    rows = [row for row in rows if len(row) == 7][1:]
    counts = [int(row[1].removesuffix(" of 143")) for row in rows]
    assert len(rows) == 8 and counts == sorted(counts, reverse=True)
    marked = {row[0].removesuffix(" \u2020") for row in rows if row[0].endswith("\u2020")}
    assert marked == {final["versions"][arm] for arm in ("A1", "E1", "E", "W")}
    assert rows[0][1:4] == ["123 of 143", "86%", interval_text(final["correct_interval"]["E"])]


@pytest.mark.parametrize("theme", sorted(FINAL_CHART_PATHS))
def test_no_name_in_the_chart_covers_another_or_a_point(final, theme):
    root = ElementTree.fromstring(final_readme.chart(final, theme))
    boxes = []
    for text in root.iterfind("{*}text"):
        words = text.text or ""
        x, y, wide = float(text.attrib["x"]), float(text.attrib["y"]), 6.7 * len(words)
        left = x - {"start": 0, "middle": wide / 2, "end": wide}[text.attrib["text-anchor"]]
        boxes.append((words, left, y - 11, left + wide, y + 3))
        assert left >= 0 and left + wide <= final_readme.WIDTH, words
    points = []
    for circle in root.iterfind("{*}circle"):
        x, y, r = (float(circle.attrib[name]) for name in ("cx", "cy", "r"))
        points.append(("a point", x - r, y - r, x + r, y + r))
    assert {name for name, *_ in boxes} >= set(final["versions"].values())
    assert len(points) == 8 + 2  # and the two in the legend
    for n, (a, left, top, right, bottom) in enumerate(boxes):
        for b, left_b, top_b, right_b, bottom_b in boxes[n + 1 :] + points:
            apart = right <= left_b or right_b <= left or bottom <= top_b or bottom_b <= top
            assert apart, f"{a} covers {b}"


@pytest.mark.parametrize("options", [["dev", "--readme"], ["test", "--readme", "--preview"]])
def test_only_the_finished_test_can_go_into_the_readme(options):
    with pytest.raises(SystemExit):
        final_report.main(options)


def test_the_cache_explains_every_price_as_run():
    """What the report says about the cache, checked against each call of the test."""
    runs, _ = final_report.load_runs("test", final_report.FINAL_MANIFEST_PATH)
    calls = [call for rows in runs.values() for row in rows for call in row["record"]["calls"]]
    for call in calls:
        price_in, _ = final_report.LIST_PRICES[call["model"]][
            call["input_tokens"] > final_report.LONG_PROMPT_TOKENS
        ]
        stored = (final_report.CACHE_WRITE - 1) * call["cache_write_tokens"]
        reused = (1 - final_report.CACHE_READ) * call["cached_tokens"]
        expected = final_report.uncached_price(call, call["model"])
        expected += (stored - reused) * price_in / 1e6
        assert call["usd"] == pytest.approx(expected, abs=1e-8)


# --- the animations ---------------------------------------------------------------


def test_the_animations_are_up_to_date_and_show_the_saved_case():
    """If this fails, run `uv run python docs/images/draw.py`."""
    folder = README_PATH.parent / "docs" / "images"
    drawn = runpy.run_path(str(folder / "draw.py"))["draw"]()
    for name, svg in drawn.items():
        assert (folder / name).read_text(encoding="utf-8") == svg, name
        ElementTree.fromstring(svg)

    runs, _ = final_report.load_runs("test", final_report.FINAL_MANIFEST_PATH)
    row = next(row for row in runs["E"] if row["case_id"] == "contract_8__q05")
    draft = row["record"]["weighing"]["draft"]["finding"]["answer"]
    assert (draft, row["finding"]["answer"]) == ("Actual knowledge", "Constructive knowledge")
    assert row["scores"]["answer_correct"]
    quote = row["finding"]["evidence"][0]["quote"]
    shown = "means the actual knowledge, after reasonable investigation, of, (a) in the case of the Company,"
    assert shown in quote
    for part in ("means the actual knowledge,", "after reasonable investigation", ", of, (a) in the case"):
        assert part in drawn["example-light.svg"]
