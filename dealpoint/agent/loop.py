"""Versions B, C and D: the model picks tools until it stops, then answers.

At most `MAX_TOOL_CALLS` tool calls. Asking for one more ends the case as CAP_HIT, with
no answer. An answer that is invalid twice, or a model call that fails for good, ends it
as EXECUTION_FAILED. Version E (`graph.py`) differs from version C in these endings.
"""

from __future__ import annotations

from dealpoint.agent.harness import CURRENT, Harness
from dealpoint.agent.schema import ExecutionRecord, Finding
from dealpoint.agent.session import CallFailed, Session, opening_messages
from dealpoint.corpus.document import Document
from dealpoint.corpus.retrievers import Retriever


def run_agent(
    case: dict,
    doc: Document,
    retriever: Retriever,
    client,
    question,
    model: str,
    index_version: str | None = None,
    *,
    arm: str = "B",
    skill_block: str | None = None,
    harness: Harness = CURRENT,
) -> tuple[Finding | None, ExecutionRecord]:
    """Answer one question about one agreement.

    `question` is a `dealpoint.data.questions.QuestionSpec`. `skill_block` (version D) is
    added to the system prompt; the caller builds it, so that `prompts.py` stays free of it.
    """
    session = Session(
        case=case,
        doc=doc,
        retriever=retriever,
        client=client,
        question=question,
        model=model,
        arm=arm,
        index_version=index_version,
        harness=harness,
    )
    session.messages = opening_messages(session.question, harness, skill_block)
    try:
        while (step := session.next_step()).tool_calls:
            if not session.run_tools(step):
                return None, session.record("CAP_HIT", failure_reason="cap_hit")
        return session.answer_or_fail()
    except CallFailed as failure:
        return session.call_failed(failure)
