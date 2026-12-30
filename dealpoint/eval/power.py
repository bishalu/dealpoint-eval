"""How likely a run is to show an improvement, if there is one. See docs/next-run.md.

`python -m dealpoint.eval.power`

The paired test looks only at the cases where exactly one of two versions is correct. How
many of those there are depends on how often the versions disagree, so both that rate and
the size of the improvement have to be assumed.
"""

from __future__ import annotations

from math import comb

from dealpoint.eval.paired_comparison import SIGNIFICANCE, mcnemar_exact

GAINS = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20)
# In the saved runs the four versions disagreed on 25% to 33% of the 24 cases.
DISAGREEMENT = (0.20, 0.25, 0.33)


def _binomial(k: int, n: int, p: float) -> float:
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def power(n: int, gain: float, disagreement: float) -> float:
    """Chance of p < 0.05 in favour of the better version, over `n` independent cases.

    `gain` is the true difference in the share correct, and `disagreement` the share of
    cases where exactly one version is correct.
    """
    if not 0 <= gain <= disagreement <= 1:
        raise ValueError("the gain cannot be larger than the share of cases that differ")
    better_wins = (disagreement + gain) / (2 * disagreement) if disagreement else 0.5
    total = 0.0
    for differing in range(n + 1):
        significant = sum(
            _binomial(wins, differing, better_wins)
            for wins in range(differing // 2 + 1, differing + 1)
            if mcnemar_exact(differing - wins, wins) < SIGNIFICANCE
        )
        total += _binomial(differing, n, disagreement) * significant
    return total


def table(n: int) -> list[str]:
    head = "| True gain | " + " | ".join(f"versions differ on {d:.0%}" for d in DISAGREEMENT) + " |"
    lines = [head, "|---" * (len(DISAGREEMENT) + 1) + "|"]
    for gain in GAINS:
        cells = " | ".join(f"{power(n, gain, d):.0%}" for d in DISAGREEMENT)
        lines.append(f"| {gain * 100:.0f} points | {cells} |")
    return lines


def main() -> int:
    # 95 is what 143 cases are worth if questions about one agreement are related.
    for n in (143, 95, 58):
        print(f"{n} cases\n")
        print("\n".join(table(n)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
