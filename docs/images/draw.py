"""Draws the two animations in the README: `uv run python docs/images/draw.py`.

They are SVG files that move with CSS. Each is drawn once for each of GitHub's themes. A
reader who has turned motion off sees the last picture, standing still.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

HERE = Path(__file__).parent
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
# GitHub's own colours, so that the pictures sit on the page.
THEMES = {
    "light": {
        "ink": "#1f2328", "quiet": "#59636e", "line": "#d1d9e0", "card": "#f6f8fa",
        "accent": "#0969da", "mark": "#fff1b8", "good": "#1a7f37", "page": "#ffffff",
    },
    "dark": {
        "ink": "#f0f6fc", "quiet": "#9198a1", "line": "#3d444d", "card": "#151b23",
        "accent": "#4493f8", "mark": "#5c4813", "good": "#3fb950", "page": "#0d1117",
    },
}  # fmt: skip


class Drawing:
    """Shapes on one timeline that repeats. Without motion, everything is in its last state."""

    def __init__(self, width: int, height: int, seconds: float, title: str, theme: str) -> None:
        self.size, self.seconds, self.title = (width, height), seconds, title
        self.colour = THEMES[theme]
        self.shapes: list[str] = []
        self.styles: list[str] = []

    def moves(self, frames: list[tuple[float, str]], extra: str = "") -> str:
        """A class that goes through these (second, CSS) frames."""
        name = f"m{len(self.styles)}"
        steps = "".join(f"{100 * at / self.seconds:.2f}%{{{css}}}" for at, css in frames)
        self.styles.append(
            f"@keyframes {name}{{{steps}}}"
            f".{name}{{animation:{name} {self.seconds}s cubic-bezier(.22,1,.36,1) infinite;{extra}}}"
        )
        return name

    def arrives(self, at: float) -> str:
        """Fades in while it rises a little, and leaves at the end of the round."""
        hidden, shown = "opacity:0;transform:translateY(8px)", "opacity:1;transform:none"
        end = self.seconds
        return self.moves(
            [(0, hidden), (at, hidden), (at + 0.6, shown), (end - 0.5, shown), (end, "opacity:0")]
        )

    def group(self, css_class: str, *shapes: str) -> None:
        self.shapes.append(f'<g class="{css_class}">{"".join(shapes)}</g>')

    def text(self, x, y, words, size=15, colour="ink", weight=400, anchor="start", more="") -> str:
        return (
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{self.colour[colour]}"{more}>{escape(words)}</text>'
        )

    def box(self, x, y, w, h, fill="card", stroke="line", r=8, more="") -> str:
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
            f'fill="{self.colour.get(fill, fill)}" stroke="{self.colour.get(stroke, stroke)}"{more}/>'
        )

    def svg(self) -> str:
        w, h = self.size
        still = "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" '
            f'font-family="{FONT}"><title>{escape(self.title)}</title>'
            f"<style>{''.join(self.styles)}{still}</style>\n" + "\n".join(self.shapes) + "\n</svg>\n"
        )


def example(theme: str) -> str:
    """Test case contract_8__q05, as it was saved: search, first draft, weighing, answer."""
    d = Drawing(840, 430, 17, "The agent answers a question about a merger agreement", theme)
    d.shapes += [
        d.text(30, 34, "QUESTION", 12, "quiet", 600),
        d.text(30, 60, "Does \u201cKnowledge\u201d include what people should have known?", 20, weight=600),
    ]

    # The agreement, with a reading mark that goes down the page and stops at the clause.
    d.shapes.append(d.box(30, 88, 170, 290))
    for n in range(17):
        wide = (138, 126, 134, 98, 138, 130, 72)[n % 7]
        d.shapes.append(d.box(46, 106 + 15.5 * n, wide, 5, "line", "none", 2.5))
    stops = [(0, 0), (0.5, 0), (0.9, 46.5), (1.2, 46.5), (1.6, 124), (1.9, 124), (2.4, 186)]
    reading = d.moves([(at, f"transform:translateY({y}px)") for at, y in [*stops, (17, 186)]])
    band = d.box(38, 100, 154, 33, "accent", "none", 5, ' fill-opacity=".22"')
    d.shapes.append(f'<g transform="translate(0 0)"><g class="{reading}" style="transform:translateY(186px)">{band}</g></g>')
    d.shapes.append(d.text(115, 402, "The agreement, 78,000 words", 12, "quiet", anchor="middle"))

    x = 236
    marked = d.moves([(0, "transform:scaleX(0)"), (7.8, "transform:scaleX(0)"), (8.5, "transform:none"), (17, "transform:none")],
                     f"transform-origin:{x + 14}px 0")  # fmt: skip
    d.group(
        d.arrives(2.4),
        d.text(x, 100, "FOUND IN SECTION 9.13", 12, "quiet", 600),
        d.box(x, 110, 574, 72),
        f'<g class="{marked}">{d.box(x + 14, 148, 212, 24, "mark", "none", 4)}</g>',
        d.text(x + 18, 138, "\u201cknowledge\u201d means the actual knowledge,"),
        d.text(x + 18, 165, "after reasonable investigation", more=' textLength="204"'),
        d.text(x + 223, 165, ", of, (a) in the case of the Company, \u2026"),
    )

    struck = d.moves([(0, "transform:scaleX(0)"), (9.8, "transform:scaleX(0)"), (10.3, "transform:none"), (17, "transform:none")],
                     f"transform-origin:{x + 16}px 0")  # fmt: skip
    d.group(
        d.arrives(4.4),
        d.text(x, 214, "FIRST DRAFT", 12, "quiet", 600),
        d.box(x, 224, 574, 36, "page"),
        d.text(x + 18, 247, "No, only what they actually knew", colour="quiet", more=' textLength="222"'),
        f'<g class="{struck}">{d.box(x + 16, 241, 226, 2, "quiet", "none", 1)}</g>',
    )

    d.group(
        d.arrives(6.6),
        d.text(x, 292, "THEN IT WEIGHS THE WORDING", 12, "quiet", 600),
        d.text(x + 18, 316, "For no: \u201cthe actual knowledge\u201d", 14),
    )
    d.group(d.arrives(7.6), d.text(x + 290, 316, "For yes: \u201cafter reasonable investigation\u201d", 14))

    d.group(
        d.arrives(10.5),
        d.text(x, 348, "ANSWER", 12, "quiet", 600),
        d.box(x, 358, 330, 40, "accent", "none"),
        d.text(x + 18, 383, "Yes, also what they should have known", 15, "page", 600),
    )
    d.group(d.arrives(11.4), d.text(x + 348, 374, "\u2713 The quote is in the agreement", 14, "good"))
    d.group(d.arrives(12.1), d.text(x + 348, 396, "\u2713 The lawyers\u2019 answer too", 14, "good"))
    return d.svg()


STEPS = [
    ("Question", ["from a lawyer"]),
    ("Search", ["clauses, sections,", "definitions"]),
    ("Draft", ["a first answer"]),
    ("Weigh", ["for and against", "every option"]),
    ("Answer", ["with exact quotes"]),
    ("Check", ["is every quote in", "the agreement?"]),
]


def steps(theme: str) -> str:
    """The way through the graph, with one quote that has to be corrected."""
    d = Drawing(840, 200, 13, "Question, search, draft, weigh, answer, check the quotes", theme)
    wide, gap, left, top = 120, 20, 10, 40
    middle = [left + n * (wide + gap) + wide / 2 for n in range(len(STEPS))]
    arrive = [0.4, 1.4, 3.8, 5.2, 6.8, 8.2]  # when the dot reaches each step
    back, again = 9.8, 11.0  # it returns to the answer, then to the check

    for n in range(len(STEPS) - 1):
        x = left + n * (wide + gap) + wide
        d.shapes.append(f'<path d="M{x} {top + 24}h{gap}" stroke="{d.colour["line"]}" stroke-width="2"/>')
    # The way back from the check to the answer.
    start, end = middle[5], middle[4]
    d.shapes.append(
        f'<path d="M{start} 134v20q0 8 -8 8H{end + 8}q-8 0 -8 -8v-20" fill="none" '
        f'stroke="{d.colour["line"]}" stroke-width="2" stroke-dasharray="4 4"/>'
    )
    going_back = d.moves(
        [(0, "opacity:0"), (back, "opacity:0"), (back + 0.3, "opacity:1"), (again, "opacity:1"), (again + 0.4, "opacity:0"), (13, "opacity:0")]
    )
    d.shapes.append(
        f'<path class="{going_back}" opacity="0" d="M{start} 134v20q0 8 -8 8H{end + 8}q-8 0 -8 -8v-20" '
        f'fill="none" stroke="{d.colour["accent"]}" stroke-width="2"/>'
    )
    d.shapes.append(d.text((start + end) / 2, 184, "no: correct it", 12, "quiet", anchor="middle"))
    d.shapes.append(
        f'<path d="M{middle[1] - 26} {top}v-10q0 -8 8 -8h36q8 0 8 8v10" fill="none" '
        f'stroke="{d.colour["line"]}" stroke-width="2" stroke-dasharray="4 4"/>'
    )
    d.shapes.append(d.text(middle[1], 14, "up to 8 times", 12, "quiet", anchor="middle"))

    for n, (name, about) in enumerate(STEPS):
        x = left + n * (wide + gap)
        d.shapes.append(d.box(x, top, wide, 48))
        lit = [(0, "opacity:0"), (arrive[n], "opacity:0"), (arrive[n] + 0.3, "opacity:1")]
        until = arrive[n + 1] if n + 1 < len(STEPS) else back
        lit += [(until, "opacity:1"), (until + 0.5, "opacity:0")]
        if n == 4:
            lit += [(back + 0.6, "opacity:0"), (back + 0.8, "opacity:1"), (again, "opacity:1"), (again + 0.4, "opacity:0")]
        if n == 5:
            lit += [(again + 0.2, "opacity:0"), (again + 0.5, "opacity:1"), (12.7, "opacity:1")]
        lit.append((13, "opacity:0"))
        ring = d.box(x, top, wide, 48, "accent", "accent", 8, ' fill-opacity=".14" stroke-width="2"')
        # Standing still, no step is lit.
        d.shapes.append(f'<g class="{d.moves(lit)}" opacity="0">{ring}</g>')
        d.shapes.append(d.text(x + wide / 2, top + 29, name, 16, weight=600, anchor="middle"))
        for row, words in enumerate(about):
            d.shapes.append(d.text(x + wide / 2, top + 70 + 17 * row, words, 12.5, "quiet", anchor="middle"))
    return d.svg()


def draw() -> dict[str, str]:
    return {
        f"{name}-{theme}.svg": picture(theme)
        for name, picture in (("example", example), ("steps", steps))
        for theme in THEMES
    }


if __name__ == "__main__":
    for file_name, svg in draw().items():
        (HERE / file_name).write_text(svg, encoding="utf-8")
