"""The tables and chart of the final test in the README and docs/evaluation.md, made from `data/reports/final.json`.

`python -m dealpoint.eval.final_report test --readme` writes them.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

from dealpoint.config import ARMS, EVALUATION_PATH, FINAL_CHART_PATHS, README_PATH
from dealpoint.eval.scoreboard import cost_text, interval_text, percent, table, write_block

BLOCK = "FINAL"
NOTES_MARK = "\N{DAGGER}"
IN_SHORT = ("E", "W", "A1")  # the versions in the README's table


def _gets_notes(arm: str) -> bool:
    return ARMS[arm]["skill"] == "notes"


def results_table(report: dict) -> str:
    """The versions, best first. Of two with the same score, the cheaper one comes first."""
    main = report["sets"][report["main_set"]]
    costs = report["effort_and_cost"]
    correct = {arm: version["correct"] for arm, version in main["versions"].items()}
    price = {arm: cost["usd_per_case_nothing_cached"] for arm, cost in costs.items()}
    rows = [
        [
            report["versions"][arm] + (f" {NOTES_MARK}" if _gets_notes(arm) else ""),
            f"{correct[arm]} of {main['n']}",
            percent(correct[arm] / main["n"]),
            interval_text(report["correct_interval"][arm]),
            f"{costs[arm]['tokens_in_per_case']:,.0f}",
            f"{costs[arm]['tokens_out_per_case']:,.0f}",
            cost_text(price[arm]),
        ]
        for arm in sorted(correct, key=lambda arm: (-correct[arm], price[arm]))
    ]
    header = ["Version", "Correct and fully cited", "Share", "95% interval"]
    header += ["Tokens in", "Tokens out", "List price per question"]
    n_run = {cost["n_cases_run"] for cost in costs.values()}
    assert len(n_run) == 1  # a finished test has a row for every case
    return f"""\
{table(header, rows)}

{NOTES_MARK} Gets short notes on the question: where the answer usually stands, and what it is easily \
confused with. The interval comes from drawing the {main["n_agreements"]} agreements again at random. \
Tokens and price are averages per question over all {n_run.pop()} cases that were run, with nothing \
cached. Nobody was billed these prices."""


def short_table(report: dict) -> str:
    """The README's table: the agent and the two ways of doing without one."""
    main = report["sets"][report["main_set"]]
    rows = []
    for arm in IN_SHORT:
        cost, correct = report["effort_and_cost"][arm], main["versions"][arm]["correct"]
        rows.append(
            [
                "**The agent**" if arm == "E" else report["versions"][arm],
                f"{correct} of {main['n']} ({percent(correct / main['n'])})",
                f"{cost['tokens_in_per_case']:,.0f}",
                f"{cost['tokens_out_per_case']:,.0f}",
                cost_text(cost["usd_per_case_nothing_cached"]),
            ]
        )
    header = ["", "Correct", "Tokens in", "Tokens out", "List price per question"]
    return table(header, rows)


# --- the chart -----------------------------------------------------------------

WIDTH, HEIGHT = 800, 460
LEFT, RIGHT, TOP, BOTTOM = 50, 770, 50, 400
PRICES = (0.0007, 0.07)  # the ends of the price axis
PRICE_TICKS = (0.001, 0.003, 0.01, 0.03)
# GitHub's own colours for text, quieter text, lines, accent and page.
COLOURS = {
    "light": ("#1f2328", "#59636e", "#d1d9e0", "#0969da", "#ffffff"),
    "dark": ("#f0f6fc", "#9198a1", "#3d444d", "#4493f8", "#0d1117"),
}
# Where each name stands beside its point. Set by hand, because some points nearly touch.
NAME_SIDES = {
    "A1": "right", "A": "right", "B": "right", "C": "left",
    "D": "right", "E1": "left", "E": "above", "W": "above",
}  # fmt: skip
OFFSETS = {"right": (10, 4, "start"), "left": (-10, 4, "end"), "above": (0, -12, "middle")}


def chart(report: dict, theme: str) -> str:
    """Correct answers against list price, as an SVG file for one of GitHub's themes."""
    main = report["sets"][report["main_set"]]
    correct = {arm: version["correct"] for arm, version in main["versions"].items()}
    lowest = min(correct.values()) // 10 * 10
    highest = (max(correct.values()) // 10 + 1) * 10
    ink, quiet, line, accent, page = COLOURS[theme]

    def x(price: float) -> float:
        share = math.log(price / PRICES[0]) / math.log(PRICES[1] / PRICES[0])
        return round(LEFT + share * (RIGHT - LEFT), 1)

    def y(count: int) -> float:
        return round(BOTTOM - (count - lowest) / (highest - lowest) * (BOTTOM - TOP), 1)

    def text(at_x, at_y, words: str, anchor="start", colour=quiet) -> str:
        place = f'x="{at_x:g}" y="{at_y:g}" text-anchor="{anchor}"'
        # An edge in the colour of the page keeps the lines of the grid out of the letters.
        place += f' stroke="{page}" stroke-width="4" paint-order="stroke"'
        return f'<text {place} fill="{colour}">{escape(words)}</text>'

    def point(at_x, at_y, arm: str) -> str:
        fill = accent if _gets_notes(arm) else page
        place = f'cx="{at_x:g}" cy="{at_y:g}" r="5"'
        return f'<circle {place} fill="{fill}" stroke="{accent}" stroke-width="2"/>'

    title = f"Correct and fully cited answers, of {main['n']}, against list price per question"
    drawn = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
            'font-family="-apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="13">'
        ),
        f"<title>{title}</title>",
        text(LEFT, 20, f"Correct and fully cited, of {main['n']} (the axis starts at {lowest})"),
    ]
    for count in range(lowest, highest + 1, 10):
        drawn.append(
            f'<line x1="{LEFT}" y1="{y(count):g}" x2="{RIGHT}" y2="{y(count):g}" stroke="{line}"/>'
        )
        drawn.append(text(LEFT - 8, y(count) + 4, str(count), "end"))
    drawn += [text(x(price), BOTTOM + 20, f"${price:g}", "middle") for price in PRICE_TICKS]
    drawn.append(
        text(RIGHT, BOTTOM + 45, "List price per question, nothing cached (log scale)", "end")
    )
    drawn += [
        point(LEFT + 5, BOTTOM + 41, "E"),
        text(LEFT + 16, BOTTOM + 45, "gets short notes"),
        point(LEFT + 135, BOTTOM + 41, "D"),
        text(LEFT + 146, BOTTOM + 45, "does not"),
    ]
    for arm, count in correct.items():
        at_x, at_y = x(report["effort_and_cost"][arm]["usd_per_case_nothing_cached"]), y(count)
        right, down, anchor = OFFSETS[NAME_SIDES[arm]]
        drawn.append(point(at_x, at_y, arm))
        name = report["versions"][arm]
        drawn.append(text(at_x + right, at_y + down, name, anchor, ink))
    return "\n".join([*drawn, "</svg>"]) + "\n"


def write(
    report: dict,
    readme: Path = README_PATH,
    page: Path = EVALUATION_PATH,
    charts: dict[str, Path] = FINAL_CHART_PATHS,
) -> list[Path]:
    write_block(readme, BLOCK, short_table(report))
    write_block(page, BLOCK, results_table(report))
    for theme, path in charts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(chart(report, theme), encoding="utf-8")
    return [readme, page, *charts.values()]
