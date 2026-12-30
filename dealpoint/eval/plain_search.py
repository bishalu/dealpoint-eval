"""How well search works from the plain question, on the development cases.

`python -m dealpoint.eval.plain_search`

The tournament (`tournament.py`) searches with text prepared for each question, and with
the dataset's own label. Neither is what a user types. This searches with the question
as a user would ask it, and, once `just write-queries` has been run, adds the query that a
model wrote from the question and its allowed answers. It calls no paid model and reads only the development cases.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from dealpoint.config import (
    MODEL_QUERIES_PATH,
    PLAIN_SEARCH_JSON_PATH,
    PLAIN_SEARCH_MD_PATH,
    REPORTS_DIR,
    RERANK_MODEL,
    TOURNAMENT_JSON_PATH,
)
from dealpoint.corpus.retrievers import Retriever, RetrieverConfig, Scorer, build_retriever
from dealpoint.data.questions import QUESTION_BY_ID, QUESTION_SPEC
from dealpoint.eval.query_writer import load_queries
from dealpoint.eval.tournament import DEFAULT_CONFIGS, evaluate_config

PREPARED = "prepared"
MODEL_WRITTEN = "model-written"

MODEL_QUERY_CONFIGS = (
    RetrieverConfig(name="model_queries", kind="hybrid_rrf", multi_query=True),
    RetrieverConfig(
        name="model_queries_rerank",
        kind="hybrid_rrf",
        multi_query=True,
        rerank_model=RERANK_MODEL,
    ),
)
DESCRIPTIONS = {
    "dense": "By meaning",
    "bm25": "By keyword",
    "hybrid_rrf": "Both combined",
    "hybrid_rrf_rerank": "Both combined, then reranked",
    "multi_query_fusion": "Combined, with three prepared queries added",
    "multi_query_fusion_rerank": "The same, then reranked",
    "model_queries": "Combined, with a query a model wrote from the question and its allowed answers",
    "model_queries_rerank": "The same, then reranked",
}


INTRO = (
    "How often one of the first five results overlaps the lawyers' passage by 50 characters "
    "or more, on {n_cases} development cases from {n_agreements} agreements. The query is the "
    "question as a user would ask it. The last two columns repeat "
    "[tournament.md](tournament.md) for comparison."
)
PREPARED_NOTE = (
    "These add three queries that were prepared for each question in advance, so they do not "
    "show how well search works on a new question."
)


def measure(
    cases: list[dict],
    *,
    dense: Retriever,
    sparse: Retriever,
    scorer: Scorer | None,
    prepared: dict[str, list[str]],
    model_written: dict[str, list[str]] | None,
    progress: Callable[[str], None] = lambda _: None,
) -> dict:
    """Score every search method with the plain question as the query.

    Both query tables map a plain question to the extra queries fused with it.
    """
    runs = [(config, prepared, PREPARED) for config in DEFAULT_CONFIGS]
    if model_written is not None:
        runs += [(config, model_written, MODEL_WRITTEN) for config in MODEL_QUERY_CONFIGS]
    results = {}
    for config, extra, source in runs:
        ranks: dict[str, int | None] = {}
        retriever = build_retriever(
            config, dense=dense, sparse=sparse, variants_by_query=extra, scorer=scorer
        )
        metrics = evaluate_config(
            cases,
            retriever,
            lambda case: QUESTION_BY_ID[case["question_id"]].gloss,
            _on_case=lambda case, _, rank, ranks=ranks: ranks.update({case["case_id"]: rank}),
        )
        del metrics["wall_seconds"]  # differs on every run
        results[config.name] = {
            **metrics,
            "found_in_5": sum(rank is not None and rank <= 5 for rank in ranks.values()),
            "extra_queries": source if config.multi_query else None,
            "first_hit_rank": ranks,
        }
        progress(f"{config.name}: {results[config.name]['found_in_5']} of {len(ranks)}")
    return results


def _table(results: dict, tournament: dict, names: list[str]) -> list[str]:
    lines = [
        "| Search method | plain question | same, first 10 | prepared search text | dataset label |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        r, earlier = results[name], tournament.get(name)
        others = (
            [f"{earlier[kind]['hit_at_5']:.0%}" for kind in ("canonical", "maud")]
            if earlier
            else ["", ""]
        )
        cells = [
            DESCRIPTIONS[name],
            f"{r['found_in_5']} of {r['n_cases']} ({r['hit_at_5']:.0%})",
            f"{r['hit_at_10']:.0%}",
            *others,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(report: dict, tournament: dict) -> str:
    results = report["results"]
    names = [name for name in DESCRIPTIONS if name in results]
    without = [n for n in names if results[n]["extra_queries"] != PREPARED]
    with_help = [n for n in names if results[n]["extra_queries"] == PREPARED]
    lines = [
        "# Search from the plain question",
        "",
        INTRO.format(**report),
        "",
        "## No prepared search text",
        "",
        *_table(results, tournament, without),
        "",
    ]
    if report["model_queries"] is None:
        lines += [
            "Queries written by a model are not measured yet: `just write-queries` costs money.",
            "",
        ]
    else:
        saved = report["model_queries"]
        lines += [
            "The model was {model}, at {generated_at}, with prompt `{prompt_hash}`.".format(**saved),
            "",
        ]
    lines += [
        "## With prepared search text added",
        "",
        PREPARED_NOTE,
        "",
        *_table(results, tournament, with_help),
        "",
        "## By question",
        "",
        "Cases found in the first five results, combined search and combined then reranked.",
        "",
        "| Question | combined | reranked |",
        "|---|---|---|",
    ]
    ranks = [results[name]["first_hit_rank"] for name in ("hybrid_rrf", "hybrid_rrf_rerank")]
    for question in QUESTION_SPEC:
        ids = [case_id for case_id in ranks[0] if case_id.endswith(f"__{question.id}")]
        if ids:
            found = [sum((each[i] or 99) <= 5 for i in ids) for each in ranks]
            cells = [question.gloss, *(f"{n} of {len(ids)}" for n in found)]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dealpoint.eval.plain_search")
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    from dealpoint.corpus.chunks import chunk_version
    from dealpoint.corpus.retrievers import BM25Retriever, DenseRetriever, index_version
    from dealpoint.eval.cases import load_case_set
    from dealpoint.eval.tournament import load_variants_by_query, make_lazy_scorer

    by_canonical = load_variants_by_query()
    prepared = {q.gloss: by_canonical[q.canonical_query] for q in QUESTION_BY_ID.values()}
    saved = MODEL_QUERIES_PATH.exists()
    written = (
        {QUESTION_BY_ID[q].gloss: [text] for q, text in load_queries().items()} if saved else None
    )
    cases = sorted(load_case_set("dev"), key=lambda case: case["case_id"])
    results = measure(
        cases,
        dense=DenseRetriever(),
        sparse=BM25Retriever(),
        scorer=make_lazy_scorer(RERANK_MODEL),
        prepared=prepared,
        model_written=written,
        progress=lambda line: print(line, flush=True),
    )
    provenance = None
    if saved:
        payload = json.loads(MODEL_QUERIES_PATH.read_text(encoding="utf-8"))
        provenance = {key: payload[key] for key in ("model", "prompt_hash", "generated_at")}
    report = {
        "n_cases": len(cases),
        "n_agreements": len({case["agreement_id"] for case in cases}),
        "chunk_version": chunk_version(),
        "index_version": index_version(),
        "model_queries": provenance,
        "results": results,
    }
    tournament = json.loads(TOURNAMENT_JSON_PATH.read_text(encoding="utf-8"))["results"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / PLAIN_SEARCH_JSON_PATH.name).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out_dir / PLAIN_SEARCH_MD_PATH.name).write_text(
        render(report, tournament), encoding="utf-8"
    )
    print(f"Wrote {args.out_dir / PLAIN_SEARCH_MD_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
