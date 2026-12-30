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
    retriever: Retriever,
    client,
    question,
    model: str,
    index_version: str | None = None,
    harness: Harness = CURRENT,
) -> tuple[Finding | None, ExecutionRecord]:
    settings = ARMS[arm]
    options: dict = {"arm": arm, "harness": harness}
    if settings["skill"]:
        from dealpoint.agent.skill import skill_block

        options["skill_block"] = skill_block(question.id)
    if settings["loop"] == "pipeline":
        from dealpoint.agent.pipeline import run_pipeline as run
    elif settings["loop"] == "agent":
        from dealpoint.agent.loop import run_agent as run
    elif settings["loop"] == "graph":
        from dealpoint.agent.graph import run_graph as run
    else:
        raise ValueError(f"version {arm} has an unknown loop: {settings['loop']!r}")
    return run(case, doc, retriever, client, question, model, index_version, **options)


def build_version_retriever(arm: str, *, dense: Retriever) -> Retriever:
    """The search that a version uses, over the one open index `dense`."""
    from dealpoint.corpus.retrievers import BM25Retriever, RetrieverConfig, build_retriever

    config = RetrieverConfig(**ARMS[arm]["retriever"])
    return build_retriever(config, dense=dense, sparse=BM25Retriever())
