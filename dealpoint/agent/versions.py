"""Runs any version of the agent from its entry in `dealpoint.config.ARMS`."""

from __future__ import annotations

from dealpoint.agent.harness import CURRENT, Harness
from dealpoint.agent.schema import ExecutionRecord, Finding
from dealpoint.config import ARMS
from dealpoint.corpus.document import Document
from dealpoint.corpus.retrievers import Retriever


def run_version(
    arm: str,
    case: dict,
    doc: Document,
    retriever: Retriever | None,
    client,
    question,
    model: str,
    index_version: str | None = None,
    harness: Harness = CURRENT,
) -> tuple[Finding | None, ExecutionRecord]:
    settings = ARMS[arm]
    options: dict = {"arm": arm, "harness": harness}
    if settings["skill"] == "notes":
        from dealpoint.agent.skill import notes_block

        options["skill_block"] = notes_block(question.id)
    elif settings["skill"]:
        from dealpoint.agent.skill import skill_block

        options["skill_block"] = skill_block(question.id)
    if settings["loop"] == "whole_agreement":
        from dealpoint.agent.whole import run_whole

        return run_whole(case, doc, client, question, model, index_version, **options)
    assert retriever is not None, f"version {arm} searches"
    if settings["loop"] in ("pipeline", "written_query"):
        from dealpoint.agent.pipeline import run_pipeline as run

        if settings["loop"] == "written_query":
            options["query"] = _written_query(question.id)
    elif settings["loop"] == "agent":
        from dealpoint.agent.loop import run_agent as run
    elif settings["loop"] in ("graph", "weighing_graph"):
        from dealpoint.agent.graph import run_graph as run

        options["weighs"] = settings["loop"] == "weighing_graph"
    else:
        raise ValueError(f"version {arm} has an unknown loop: {settings['loop']!r}")
    return run(case, doc, retriever, client, question, model, index_version, **options)


def _written_query(question_id: str) -> str:
    from dealpoint.eval.query_writer import QueryError, load_queries

    queries = load_queries()
    if question_id not in queries:
        raise QueryError(f"no search query was written for question {question_id}")
    return queries[question_id]


def require_inputs(arm: str) -> None:
    """Stop a run whose version lacks a saved input, before every case fails for it."""
    if ARMS[arm]["loop"] == "written_query":
        from dealpoint.eval.query_writer import load_queries

        load_queries()


def build_version_retriever(arm: str, *, dense: Retriever) -> Retriever | None:
    """The search that a version uses, over the one open index `dense`. None if it has none."""
    if ARMS[arm]["retriever"] is None:
        return None
    from dealpoint.corpus.retrievers import BM25Retriever, RetrieverConfig, build_retriever

    config = RetrieverConfig(**ARMS[arm]["retriever"])
    return build_retriever(config, dense=dense, sparse=BM25Retriever())
