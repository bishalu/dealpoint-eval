"""Versions E1 and E: version C's search, with an ending that checks itself, as a LangGraph graph.

    step -> tools -> step ... -> answer -> check -> done
                                 ^  ^        |
                                 |  +-repair-+-> abstain
                                 +--weigh----+   (version E, once, after its first answer)

Three endings differ from version C. A ninth tool call leads to an answer instead of
CAP_HIT. A quote that is not in the agreement word for word goes back to the model, at
most `MAX_QUOTE_REPAIRS` times. An answer that still cannot be used becomes an abstention,
marked as forced. A failed model call is a failure, as in every version.

Version E also weighs. Its first answer is a draft, kept for the record and not shown to the
model again. It then lists the wording for and against every allowed answer, and answers
with that list in view. If the list cannot be used, the draft stands.

The nodes call the project's own client, so that the spending ledger, the retries and the
offline `FakeClient` work as they do elsewhere.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from dealpoint.agent.harness import CURRENT, Harness
from dealpoint.agent.prompts import (
    answer_after_weighing_message,
    invalid_weighing_message,
    quote_repair_message,
    weighing_message,
)
from dealpoint.agent.schema import (
    ExecutionRecord,
    Finding,
    SavedAnswer,
    Weighing,
    validate_weighing_json,
    weighing_json_schema,
)
from dealpoint.agent.session import CallFailed, Session, opening_messages
from dealpoint.config import MAX_QUOTE_REPAIRS, MAX_TOOL_CALLS, SCHEMA_MAX_RETRIES
from dealpoint.corpus.document import Document
from dealpoint.corpus.retrievers import Retriever
from dealpoint.data.canonical import locate_quote
from dealpoint.llm.client import ChatResult


class State(TypedDict, total=False):
    session: Session
    step: ChatResult  # the model's latest tool calls
    within_limit: bool
    answer: SavedAnswer  # the latest one
    # Version E only. `run_graph` keeps hold of it, so that a failed call does not lose it.
    weighing: Weighing | None


def _step(state: State) -> State:
    return {"step": state["session"].next_step()}


def _tools(state: State) -> State:
    session = state["session"]
    within_limit = session.run_tools(state["step"])
    if not within_limit:
        session.steps["answered_at_tool_limit"] += 1
    return {"within_limit": within_limit}


def _answer(state: State) -> State:
    finding, error = state["session"].ask_answer()
    return {"answer": SavedAnswer(finding=finding, error=error)}


def _check(state: State) -> State:
    answer, weighing = state["answer"], state["weighing"]
    if answer.finding is not None:
        text = state["session"].doc.text
        quotes = [evidence.quote for evidence in answer.finding.evidence]
        answer.bad_quotes = [quote for quote in quotes if not locate_quote(quote, text)]
    if weighing is not None and weighing.first is None:
        saved = answer.model_copy(update={"usage": state["session"].usage()})
        if weighing.draft is None:
            weighing.draft = saved
        else:
            weighing.first = weighing.draft if weighing.error else saved
            if weighing.draft.finding and answer.finding and not weighing.error:
                weighing.changed = weighing.draft.finding.answer != answer.finding.answer
    return {}


def _weigh(state: State) -> State:
    """Get the wording for and against every allowed answer. An unusable reply goes back once."""
    session, weighing = state["session"], state["weighing"]
    assert weighing is not None
    before = list(session.messages)
    session.messages.append({"role": "user", "content": weighing_message(session.question)})
    for attempt in range(SCHEMA_MAX_RETRIES + 1):
        reply = session.ask_json(weighing_json_schema(session.question), attempt)
        entries, error = validate_weighing_json(reply.content, session.question)
        if entries is not None:
            weighing.entries = entries
            session.messages += [
                {"role": "assistant", "content": reply.content},
                {"role": "user", "content": answer_after_weighing_message()},
            ]
            return {}
        error = reply.problem or error
        if reply.finish_reason == "length":
            error = f"{error} (the token limit cut it off, so keep it short)"
        if attempt < SCHEMA_MAX_RETRIES:
            session.steps["weighing_returned"] += 1
            complaint = invalid_weighing_message(error)
            session.messages.append({"role": "user", "content": complaint})
    session.steps["weighing_dropped"] += 1
    session.messages = before
    weighing.error = error
    return {}


def _repair(state: State) -> State:
    """Tell the model what is wrong. The next node asks for the answer again."""
    session, answer = state["session"], state["answer"]
    if answer.problem == "invalid_answer":
        session.return_invalid_answer(answer.error)
    else:
        session.steps["quotes_returned"] += 1
        session.messages += [
            {"role": "assistant", "content": session.last_answer},
            {"role": "user", "content": quote_repair_message(answer.bad_quotes)},
        ]
    return {}


def _after_step(state: State) -> str:
    return "tools" if state["step"].tool_calls else "answer"


def _after_tools(state: State) -> str:
    return "step" if state["within_limit"] else "answer"


def _after_check(state: State) -> str:
    if state["weighing"] is not None and state["weighing"].first is None:
        return "weigh"
    problem, steps = state["answer"].problem, state["session"].steps
    if problem is None:
        return END
    if problem == "invalid_answer":
        return "repair" if steps["invalid_answer_returned"] < SCHEMA_MAX_RETRIES else END
    return "repair" if steps["quotes_returned"] < MAX_QUOTE_REPAIRS else END


def _after_weigh(state: State) -> str:
    return "check" if state["weighing"] and state["weighing"].error else "answer"


def _build():
    graph = StateGraph(State)
    for name, node in (
        ("step", _step),
        ("tools", _tools),
        ("answer", _answer),
        ("check", _check),
        ("weigh", _weigh),
        ("repair", _repair),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "step")
    graph.add_conditional_edges("step", _after_step, ["tools", "answer"])
    graph.add_conditional_edges("tools", _after_tools, ["step", "answer"])
    graph.add_edge("answer", "check")
    graph.add_conditional_edges("check", _after_check, ["weigh", "repair", END])
    graph.add_conditional_edges("weigh", _after_weigh, ["answer", "check"])
    graph.add_edge("repair", "answer")
    return graph.compile()


GRAPH = _build()

# The longest path: a step and its tools for each allowed call and for the refused one,
# then a draft, its check and the weighing, then an answer, its check and its repair for
# every answer that may be sent back. LangGraph raises an error at its limit, so the limit
# sits just above that path.
MAX_NODES = 2 * (MAX_TOOL_CALLS + 1) + 3 + 3 * (1 + SCHEMA_MAX_RETRIES + MAX_QUOTE_REPAIRS)


def run_graph(
    case: dict,
    doc: Document,
    retriever: Retriever,
    client,
    question,
    model: str,
    index_version: str | None = None,
    *,
    arm: str = "E1",
    weighs: bool = False,
    skill_block: str | None = None,
    harness: Harness = CURRENT,
) -> tuple[Finding | None, ExecutionRecord]:
    """Answer one question about one agreement. Same inputs and result as `run_agent`.

    `weighs` turns version E1 into version E.
    """
    weighing = Weighing() if weighs else None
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
        # LangGraph sends every step to LangSmith if LANGSMITH_TRACING is set, for example
        # by another project. This keeps it off whatever the environment says.
        with tracing_context(enabled=False):
            start: State = {"session": session, "weighing": weighing}
            answer = GRAPH.invoke(start, {"recursion_limit": MAX_NODES + 1})["answer"]
    except CallFailed as failure:
        finding, record = session.call_failed(failure)
    else:
        if answer.problem is not None:
            quotes = "not in the agreement: " + " | ".join(answer.bad_quotes)
            finding, record = session.forced_abstention(answer.problem, answer.error or quotes)
        else:
            finding, record = answer.finding, session.finished(answer.finding)
        if weighing is not None:
            weighing.final = SavedAnswer(finding=finding)
    record.weighing = weighing
    return finding, record
