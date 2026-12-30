"""Version W: the whole agreement and the question in one request. No search and no tools."""

from __future__ import annotations

from dealpoint.agent.harness import CURRENT, Harness
from dealpoint.agent.prompts import question_spec_block, system_prompt
from dealpoint.agent.schema import ExecutionRecord, Finding, TrajectoryStep
from dealpoint.agent.session import CallFailed, Session
from dealpoint.corpus.document import Document
from dealpoint.llm.client import build_system_message


def run_whole(
    case: dict,
    doc: Document,
    client,
    question,
    model: str,
    index_version: str | None = None,
    *,
    arm: str = "W",
    skill_block: str | None = None,
    harness: Harness = CURRENT,
) -> tuple[Finding | None, ExecutionRecord]:
    """One answer from the full text of `doc`, which for a redacted case lacks the clause."""
    session = Session(
        case=case,
        doc=doc,
        client=client,
        question=question,
        model=model,
        arm=arm,
        index_version=index_version,
        harness=harness,
        # Not a search. It records that the model was shown every character.
        trajectory=[
            TrajectoryStep(tool="whole_agreement", args={}, char_ranges=[(0, len(doc.text))])
        ],
    )
    # The agreement comes first and alone in the part marked for the cache, so that the next
    # question about the same agreement can reuse it.
    session.messages = [
        build_system_message(f"{system_prompt()}\n\nThe whole agreement:\n{doc.text}"),
        {
            "role": "user",
            "content": question_spec_block(session.question, harness.asks_for_whole_clause)
            + (f"\n\n{skill_block}" if skill_block else "")
            + "\n\nGive your final answer based only on the agreement above.",
        },
    ]
    try:
        return session.answer_or_fail()
    except CallFailed as failure:
        return session.call_failed(failure)
