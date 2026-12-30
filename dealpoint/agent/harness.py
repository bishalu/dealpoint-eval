"""The settings around the model that every version of the agent shares.

Changing one of them changes results, so each set has a version number. The runner
writes the number into every saved row, and rows with different numbers are never
compared. Rows saved before the number existed belong to harness 1.

What depends on the model or its provider, such as token limits and hidden reasoning,
belongs to the client: see `limits` in `dealpoint/llm/client.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

from dealpoint.config import MAX_TOOL_RESULT_CHARS


@dataclass(frozen=True)
class Harness:
    version: int
    # How often a step that the token limit cut off is asked for again, each time with
    # twice the limit. With 0, a cut-off step passes for "finished searching".
    cut_off_retries: int
    # The most text of one passage that is shown at once.
    max_shown_chars: int
    # Whether long sections and definitions continue on further pages, and whether the
    # record holds the part that was shown instead of the whole passage.
    pages: bool
    # Whether the allowed answers are shown in an order drawn for each case. Without it
    # the dataset's most common answer always comes first.
    shuffles_options: bool
    # Whether the output contract asks for the whole deciding clause as a quote.
    asks_for_whole_clause: bool
    # Whether a case that the model service failed is run again on resume.
    retries_provider_failures: bool


# Every run saved up to September 2026. Kept so that those runs can be repeated.
HARNESS_1 = Harness(
    version=1,
    cut_off_retries=0,
    max_shown_chars=MAX_TOOL_RESULT_CHARS,
    pages=False,
    shuffles_options=False,
    asks_for_whole_clause=False,
    retries_provider_failures=False,
)

# Search passages are at most 1,900 characters, so harness 2 shows them whole. A page of
# 6,000 is less than one search returns, and holds four in five sections.
HARNESS_2 = Harness(
    version=2,
    cut_off_retries=2,
    max_shown_chars=6000,
    pages=True,
    shuffles_options=True,
    asks_for_whole_clause=True,
    retries_provider_failures=True,
)

HARNESSES = {harness.version: harness for harness in (HARNESS_1, HARNESS_2)}
CURRENT = HARNESS_2


def harness_version(row: dict) -> int:
    """The harness that a saved row was made with."""
    return row.get("harness_version", 1)
