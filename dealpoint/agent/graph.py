"""Version E: version C's search, with an ending that checks itself, as a LangGraph graph.

    step -> tools -> step ... -> answer -> check -> done
                                  ^          |
                                  +- repair -+-> abstain

Three endings differ from version C. A ninth tool call leads to an answer instead of
CAP_HIT. A quote that is not in the agreement word for word goes back to the model, at
most `MAX_QUOTE_REPAIRS` times. An answer that still cannot be used becomes an abstention,
marked as forced. A failed model call is a failure, as in every version.

The nodes call the project's own client, so that the spending ledger, the retries and the
offline `FakeClient` work as they do elsewhere.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from dealpoint.agent.harness import CURRENT, Harness
from dealpoint.agent.prompts import quote_repair_message
from dealpoint.agent.schema import ExecutionRecord, Finding, ForcedAbstention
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
    finding: Finding | None
    problem: ForcedAbstention | None  # what is wrong with the latest answer
    detail: str | None  # the same, in words
    bad_quotes: list[str]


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
    return {"finding": finding, "detail": error}


def _check(state: State) -> State:
    finding = state["finding"]
    if finding is None:
        return {"problem": "invalid_answer"}
    text = state["session"].doc.text
    bad = [e.quote for e in finding.evidence if not locate_quote(e.quote, text)]
    if bad:
        detail = "not in the agreement: " + " | ".join(bad)
        return {"problem": "unrepaired_quote", "detail": detail, "bad_quotes": bad}
    return {"problem": None}


def _repair(state: State) -> State:
    """Tell the model what is wrong. The next node asks for the answer again."""
    session = state["session"]
    if state["problem"] == "invalid_answer":
        session.return_invalid_answer(state["detail"])
    else:
        session.steps["quotes_returned"] += 1
        session.messages += [
            {"role": "assistant", "content": session.last_answer},
            {"role": "user", "content": quote_repair_message(state["bad_quotes"])},
        ]
    return {}


def _after_step(state: State) -> str:
    return "tools" if state["step"].tool_calls else "answer"


def _after_tools(state: State) -> str:
    return "step" if state["within_limit"] else "answer"


def _after_check(state: State) -> str:
    problem, steps = state["problem"], state["session"].steps
    if problem is None:
        return END
    if problem == "invalid_answer":
        return "repair" if steps["invalid_answer_returned"] < SCHEMA_MAX_RETRIES else END
    return "repair" if steps["quotes_returned"] < MAX_QUOTE_REPAIRS else END


def _build():
    graph = StateGraph(State)
    for name, node in (
        ("step", _step),
        ("tools", _tools),
        ("answer", _answer),
        ("check", _check),
        ("repair", _repair),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "step")
    graph.add_conditional_edges("step", _after_step, ["tools", "answer"])
    graph.add_conditional_edges("tools", _after_tools, ["step", "answer"])
    graph.add_edge("answer", "check")
    graph.add_conditional_edges("check", _after_check, ["repair", END])
    graph.add_edge("repair", "answer")
    return graph.compile()


GRAPH = _build()

# The longest path: a step and its tools for each allowed call and for the refused one,
# then an answer, its check and its repair for every answer that may be sent back. LangGraph
# raises an error at its limit, so the limit sits just above that path.
MAX_NODES = 2 * (MAX_TOOL_CALLS + 1) + 3 * (1 + SCHEMA_MAX_RETRIES + MAX_QUOTE_REPAIRS)


def run_graph(
    case: dict,
    doc: Document,
    retriever: Retriever,
    client,
    question,
    model: str,
    index_version: str | None = None,
    *,
    arm: str = "E",
    skill_block: str | None = None,
    harness: Harness = CURRENT,
) -> tuple[Finding | None, ExecutionRecord]:
    """Answer one question about one agreement. Same inputs and result as `run_agent`."""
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
    session.messages = opening_messages(session.question, skill_block)
    try:
        # LangGraph sends every step to LangSmith if LANGSMITH_TRACING is set, for example
        # by another project. This keeps it off whatever the environment says.
        with tracing_context(enabled=False):
            state = GRAPH.invoke({"session": session}, {"recursion_limit": MAX_NODES + 1})
    except CallFailed as failure:
        return session.call_failed(failure)
    if state["problem"] is not None:
        return session.forced_abstention(state["problem"], state["detail"])
    return state["finding"], session.finished(state["finding"])
