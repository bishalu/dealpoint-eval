"""The power calculation in docs/next-run.md."""

from __future__ import annotations

import random

import pytest

from dealpoint.config import REPO_ROOT
from dealpoint.eval.paired_comparison import mcnemar_exact
from dealpoint.eval.power import power, table


def test_power_agrees_with_simulated_runs():
    rng, n, gain, differ = random.Random(1), 167, 0.12, 0.25
    shown = 0
    for _ in range(4000):
        draws = [rng.random() for _ in range(n)]
        better = sum(d < (differ + gain) / 2 for d in draws)
        worse = sum((differ + gain) / 2 <= d < differ for d in draws)
        shown += better > worse and mcnemar_exact(worse, better) < 0.05
    assert power(n, gain, differ) == pytest.approx(shown / 4000, abs=0.03)


def test_no_gain_is_rarely_mistaken_for_one():
    assert power(167, 0, 0.25) < 0.025


def test_an_impossible_gain_is_refused():
    with pytest.raises(ValueError, match="cannot be larger"):
        power(10, 0.3, 0.2)


def test_the_plan_shows_the_tables_that_the_code_computes():
    plan = (REPO_ROOT / "docs" / "next-run.md").read_text(encoding="utf-8")
    for n in (143, 95):
        assert "\n".join(table(n)) in plan
