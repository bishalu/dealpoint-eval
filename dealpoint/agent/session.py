"""One case in progress: the conversation, what the model has read, and what it cost.

Every version of the agent makes its model calls through a `Session`, so that they share
the token limits, retries, tools and record. They differ in the order of the steps.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import replace

from dealpoint.agent._common import (
    build_record,
    call_with_response_format_downgrade,
    call_with_retries,
    describe_exception,
)
from dealpoint.agent.harness import Harness
from dealpoint.agent.prompts import (
    invalid_answer_message,
    opening_message,
    question_spec_block,
    refused_call_message,
    system_prompt,
)
from dealpoint.agent.schema import (
    ExecutionRecord,
    Finding,
    ForcedAbstention,
    TrajectoryStep,
    Usage,
    validate_finding_json,
)
from dealpoint.agent.tools import run_tool, tool_schemas
from dealpoint.config import (
    API_MAX_RETRIES,
    MAX_TOOL_CALLS,
    RAW_FINAL_TEXT_MAX_CHARS,
    SCHEMA_MAX_RETRIES,
    SEED,
)
from dealpoint.corpus.document import Document
from dealpoint.corpus.retrievers import Retriever
from dealpoint.llm.client import CallsBlockedError, ChatResult, build_system_message

# What `ExecutionRecord.harness_steps` counts.
HARNESS_STEPS = {
    "cut_off_step_repeated": "asked again for a step that the token limit cut off",
    "cut_off_step_dropped": "gave up on that step and asked for the answer",
    "invalid_step_repeated": "asked again for a step whose reply could not be used",
    "invalid_step_dropped": "gave up on that step and asked for the answer",
    "invalid_answer_returned": "sent an invalid answer back once",
    "answered_at_tool_limit": "asked for an answer when a ninth tool call was requested",
    "quotes_returned": "sent back an answer with a quote that is not in the agreement",
    "weighing_returned": "sent back a weighing that was invalid or left out an answer",
    "weighing_dropped": "gave up on the weighing and kept the draft",
}


def shown_question(question, case_id: str, harness: Harness):
    """The question with its allowed answers in the order that the model will see.

    `QUESTION_SPEC` lists the dataset's most common answer first. This order depends only on
    the seed, the case and the answers' own text, so it says nothing about which is common,
    and it is the same for every version of the agent.
    """
    if not harness.shuffles_options:
        return question

    def draw(option: str) -> str:
        return hashlib.sha256(f"{SEED}\0{case_id}\0{option}".encode()).hexdigest()

    return replace(question, options=tuple(sorted(question.options, key=draw)))


class CallFailed(Exception):
    """A model call failed for good. `__cause__` says why."""


def opening_messages(question, harness: Harness, skill_block: str | None = None) -> list[dict]:
    """How a version that uses tools starts."""
    contract = question_spec_block(question, harness.asks_for_whole_clause)
    static_prefix = system_prompt() + "\n\n" + contract
    if skill_block:
        static_prefix += "\n\n" + skill_block
    return [
        build_system_message(static_prefix),
        {"role": "user", "content": opening_message()},
    ]


def _max_tokens(limit: int | None, doublings: int) -> dict[str, int]:
    """The token limit as an argument, or no argument if the provider takes none."""
    return {} if limit is None else {"max_tokens": limit << doublings}


def _step_fault(result: ChatResult) -> str | None:
    """What kept a step from holding a usable tool call, if anything did."""
    if result.finish_reason == "length":
        usable = result.tool_calls and all(call.arguments for call in result.tool_calls)
        return None if usable else "cut_off"
    return "invalid" if result.problem else None


class Session:
    def __init__(
        self,
        *,
        case: dict,
        doc: Document,
        client,
        question,
        model: str,
        arm: str,
        harness: Harness,
        retriever: Retriever | None = None,
        index_version: str | None = None,
        trajectory: list[TrajectoryStep] | None = None,
    ) -> None:
        self.doc = doc
        # Prompts must be built from this and not from the `question` passed in.
        self.question = shown_question(question, case.get("case_id", ""), harness)
        self.harness = harness
        self.messages: list[dict] = []  # set by each version before its first call
        self.tool_calls = 0
        self.steps: Counter[str] = Counter()
        self.last_answer: str | None = None
        self._retriever = retriever
        self._client = client
        self._model = model
        self._arm = arm
        self._case_id = case.get("case_id", "")
        self._index_version = index_version
        self._trajectory = trajectory or []
        self._results: list[ChatResult] = []
        self._limits = client.limits(model, harness.version)
        self._answer_doublings = 0
        self._started = time.monotonic()

    # --- model calls -------------------------------------------------------

    def _call(self, chat, **kwargs):
        """Make one call. Every version records a failed one the same way."""
        if self._limits.temperature is not None:
            kwargs["temperature"] = self._limits.temperature
        if self._limits.extra_body:
            kwargs["extra_body"] = self._limits.extra_body
        try:
            return chat(
                self._client,
                API_MAX_RETRIES,
                model=self._model,
                messages=list(self.messages),
                **kwargs,
            )
        except CallsBlockedError:
            raise  # not this case's failure: it ends the run
        except Exception as exc:
            raise CallFailed from exc

    def next_step(self) -> ChatResult:
        """The model's next tool calls, or none when it has finished searching.

        A step that the token limit cut off is asked for again with twice the limit, and one
        that is invalid is asked for again once, like an invalid answer.
        """
        retries = {"cut_off": self.harness.cut_off_retries, "invalid": SCHEMA_MAX_RETRIES}
        tools = tool_schemas(self.harness)
        attempt = 0
        while True:
            room = _max_tokens(self._limits.step_tokens, attempt)
            result = self._call(call_with_retries, tools=tools, **room)
            self._results.append(result)
            fault = _step_fault(result)
            if fault is None or self.harness.cut_off_retries == 0:
                return result
            if attempt >= retries[fault]:
                self.steps[f"{fault}_step_dropped"] += 1
                return replace(result, tool_calls=[])
            self.steps[f"{fault}_step_repeated"] += 1
            attempt += 1

    def run_tools(self, step: ChatResult) -> bool:
        """Run the requested tool calls. False if some went beyond the limit and were refused."""
        self.messages.append(
            {
                "role": "assistant",
                # Several providers reject a null `content` beside `tool_calls`.
                "content": step.content if step.content is not None else "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in step.tool_calls
                ],
            }
        )
        within_limit = True
        for call in step.tool_calls:
            if self.tool_calls < MAX_TOOL_CALLS:
                text = self._run_tool(call)
            else:
                within_limit = False
                text = refused_call_message(MAX_TOOL_CALLS)
            self.messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        return within_limit

    def _run_tool(self, call) -> str:
        assert self._retriever is not None
        self.tool_calls += 1
        t0 = time.monotonic()
        result = run_tool(call.name, call.arguments, self.doc, self._retriever, self.harness)
        self._trajectory.append(
            TrajectoryStep(
                tool=call.name,
                args=call.arguments,
                chunk_ids=list(result.chunk_ids),
                char_ranges=list(result.char_ranges),
                t_ms=int((time.monotonic() - t0) * 1000),
            )
        )
        return result.text

    def ask_answer(self) -> tuple[Finding | None, str | None]:
        """One request for the final answer: `(finding, None)` or `(None, what is wrong)`."""
        result, _, downgrade_detail = self._call(
            call_with_response_format_downgrade,
            question=self.question,
            **_max_tokens(self._limits.answer_tokens, self._answer_doublings),
        )
        self._results.append(result)
        self.last_answer = result.content
        finding, error = validate_finding_json(result.content, self.question)
        if finding is not None:
            return finding, None
        error = result.problem or error
        if result.finish_reason == "length" and self.harness.cut_off_retries:
            error = f"{error} (the token limit cut it off, so keep it short)"
            self._answer_doublings = 1
        if downgrade_detail:
            error = f"{error} ({downgrade_detail})" if error else downgrade_detail
        return None, error

    def ask_json(self, response_format: dict, attempt: int = 0) -> ChatResult:
        """One request for JSON other than the answer. A repeat gets twice the room."""
        room = _max_tokens(self._limits.answer_tokens, attempt)
        result = self._call(call_with_retries, response_format=response_format, **room)
        self._results.append(result)
        return result

    def return_invalid_answer(self, error: str | None) -> None:
        self.steps["invalid_answer_returned"] += 1
        self.messages.append({"role": "user", "content": invalid_answer_message(error)})

    def answer_or_fail(self) -> tuple[Finding | None, ExecutionRecord]:
        """The ending of versions A to D: an answer invalid twice is a failure."""
        finding, error = self.ask_answer()
        for _ in range(SCHEMA_MAX_RETRIES):
            if finding is None:
                self.return_invalid_answer(error)
                finding, error = self.ask_answer()
        if finding is None:
            return None, self.record(
                "EXECUTION_FAILED",
                failure_reason="schema_invalid_after_retry",
                failure_detail=error,
                raw_final_text=self.last_answer,
            )
        return finding, self.finished(finding)

    # --- endings -----------------------------------------------------------

    def record(self, status: str, *, raw_final_text: str | None = None, **details):
        """The execution record, with everything spent so far."""
        results = self._results
        return build_record(
            status=status,  # type: ignore[arg-type]
            trajectory=self._trajectory,
            input_tokens=sum(r.input_tokens for r in results),
            output_tokens=sum(r.output_tokens for r in results),
            cost_usd=sum(r.cost_usd for r in results),
            cached_tokens=sum(r.cached_tokens for r in results),
            cache_write_tokens=sum(r.cache_write_tokens for r in results),
            tool_calls=self.tool_calls,
            wall_start=self._started,
            model=self._model,
            arm=self._arm,
            case_id=self._case_id,
            index_version=self._index_version,
            raw_final_text=raw_final_text[:RAW_FINAL_TEXT_MAX_CHARS] if raw_final_text else None,
            finish_reasons=[r.finish_reason for r in results],
            harness_steps=dict(self.steps),
            calls=[r.call for r in results if r.call],
            options_shown=list(self.question.options) if self.harness.shuffles_options else [],
            **{"failure_reason": None, **details},
        )

    def usage(self) -> Usage:
        """What the case has used so far."""
        return self.record("ANSWERED").usage

    def finished(self, finding: Finding) -> ExecutionRecord:
        return self.record("ABSTAINED" if finding.answer == "ABSTAIN" else "ANSWERED")

    def forced_abstention(
        self, reason: ForcedAbstention, detail: str | None
    ) -> tuple[Finding, ExecutionRecord]:
        """Replace an answer that cannot be used with an abstention, and say so."""
        finding = Finding(
            answer="ABSTAIN",
            evidence=[],
            rationale="Not the model's choice: its answer could not be used.",
        )
        record = self.record(
            "ABSTAINED",
            forced_abstention=reason,
            failure_detail=detail,
            raw_final_text=self.last_answer,
        )
        return finding, record

    def call_failed(self, failure: CallFailed) -> tuple[None, ExecutionRecord]:
        cause = failure.__cause__
        assert cause is not None
        return None, self.record(
            "EXECUTION_FAILED",
            failure_reason="api_error",
            failure_detail=describe_exception(cause),
            provider_failure=self._client.is_provider_failure(cause),
        )
