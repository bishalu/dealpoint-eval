"""Searching from the plain question: what is searched with, and how it is labelled."""

from __future__ import annotations

import json

from dealpoint.config import PLAIN_SEARCH_JSON_PATH, PLAIN_SEARCH_MD_PATH, TOURNAMENT_JSON_PATH
from dealpoint.corpus.chunks import Chunk
from dealpoint.data.questions import QUESTION_BY_ID
from dealpoint.eval.plain_search import PREPARED, measure, render

QUESTION = QUESTION_BY_ID["q01"]
GOLD = Chunk("d", "d:0", "1", 0, 100, "gold passage")
OTHER = Chunk("d", "d:1", "2", 500, 600, "other passage")
CASES = [
    {
        "case_id": "d__q01",
        "case_set": "dev",
        "agreement_id": "d",
        "question_id": "q01",
        "gold_spans": [{"start": 0, "end": 100}],
    }
]


class Search:
    """Finds the gold passage for one query only, and keeps every query."""

    def __init__(self, finds_with: str = "") -> None:
        self.finds_with = finds_with
        self.queries: list[str] = []

    def search(self, agreement_id: str, query: str, k: int = 5) -> list[Chunk]:
        self.queries.append(query)
        return [GOLD if query == self.finds_with else OTHER]


def _measure(model_written=None, finds_with=""):
    dense, sparse = Search(finds_with), Search(finds_with)
    results = measure(
        CASES,
        dense=dense,
        sparse=sparse,
        scorer=lambda query, texts: [float(len(text)) for text in texts],
        prepared={QUESTION.gloss: ["prepared text"]},
        model_written=model_written,
    )
    return results, {*dense.queries, *sparse.queries}


def test_only_the_plain_question_and_labelled_additions_are_searched_with():
    results, queries = _measure()
    assert queries == {QUESTION.gloss, "prepared text"}
    assert QUESTION.canonical_query not in queries
    assisted = {name for name, r in results.items() if r["extra_queries"] == PREPARED}
    assert assisted == {"multi_query_fusion", "multi_query_fusion_rerank"}


def test_model_queries_are_fused_without_the_prepared_ones():
    results, _ = _measure({QUESTION.gloss: ["model text"]}, finds_with="model text")
    assert results["model_queries"]["found_in_5"] == 1
    assert results["multi_query_fusion"]["found_in_5"] == 0

    results, _ = _measure({QUESTION.gloss: ["model text"]}, finds_with="prepared text")
    assert results["model_queries"]["found_in_5"] == 0
    assert results["multi_query_fusion"]["found_in_5"] == 1


def test_the_report_keeps_prepared_text_apart():
    results, _ = _measure()
    report = {"n_cases": 1, "n_agreements": 1, "model_queries": None, "results": results}
    text = render(report, {})
    clean, assisted = text.split("## With prepared search text added")
    assert "three prepared queries" not in clean
    assert "three prepared queries" in assisted
    assert "not measured yet" in clean


def test_the_committed_report_matches_its_numbers_and_the_committed_index():
    report = json.loads(PLAIN_SEARCH_JSON_PATH.read_text(encoding="utf-8"))
    tournament = json.loads(TOURNAMENT_JSON_PATH.read_text(encoding="utf-8"))
    text = PLAIN_SEARCH_MD_PATH.read_text(encoding="utf-8")
    assert render(report, tournament["results"]) == text
    for result in report["results"].values():
        ranks = result["first_hit_rank"].values()
        assert result["found_in_5"] == sum(rank is not None and rank <= 5 for rank in ranks)
        assert len(ranks) == report["n_cases"] == 58
