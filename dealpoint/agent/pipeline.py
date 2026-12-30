"""Versions A and A1: one search, then one answer.

A searches with text that was prepared for the question in advance, and A1 with text that a model
wrote from the question and its allowed answers (`dealpoint/eval/query_writer.py`).

They have no tools. Everything else (question, answer format, checks, record) is the same as
in the other versions.
"""

from __future__ import annotations

from dealpoint.agent.harness import CURRENT, Harness
from dealpoint.agent.prompts import question_spec_block, system_prompt
from dealpoint.agent.schema import ExecutionRecord, Finding, TrajectoryStep
from dealpoint.agent.session import CallFailed, Session
from dealpoint.agent.tools import show_chunks
from dealpoint.config import RETRIEVER_DEFAULT_K
from dealpoint.corpus.document import Document
from dealpoint.corpus.retrievers import Retriever
from dealpoint.llm.client import build_system_message


def run_pipeline(
    case: dict,
    doc: Document,
    retriever: Retriever,
    client,
    question,
    model: str,
    index_version: str | None = None,
    *,
    arm: str = "A",
    query: str | None = None,
    skill_block: str | None = None,
    harness: Harness = CURRENT,
) -> tuple[Finding | None, ExecutionRecord]:
    """One search, one answer. Without a `query` it uses the prepared one."""
    query = question.canonical_query if query is None else query
    chunks = retriever.search(doc.document_id, query, k=RETRIEVER_DEFAULT_K)
    found = show_chunks(chunks, harness)
    session = Session(
        case=case,
        doc=doc,
        client=client,
        question=question,
        model=model,
        arm=arm,
        index_version=index_version,
        harness=harness,
        trajectory=[
            TrajectoryStep(
                tool="search_agreement",
                args={"query": query, "k": RETRIEVER_DEFAULT_K},
                chunk_ids=found.chunk_ids,
                char_ranges=found.char_ranges,
            )
        ],
    )
    static_prefix = (
        system_prompt()
        + "\n\n"
        + question_spec_block(session.question, harness.asks_for_whole_clause)
        + (f"\n\n{skill_block}" if skill_block else "")
        + "\n\nRetrieved passages from this agreement:\n"
        + (found.text or "(no chunks retrieved)")
    )
    session.messages = [
        build_system_message(static_prefix),
        {"role": "user", "content": "Give your final answer based only on the passages above."},
    ]
    try:
        return session.answer_or_fail()
    except CallFailed as failure:
        return session.call_failed(failure)
