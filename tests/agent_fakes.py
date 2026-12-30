"""A tiny agreement and scripted model turns, for tests of the agent's loops."""

from __future__ import annotations

import json

from dealpoint.corpus.chunks import Chunk
from dealpoint.corpus.document import Document
from dealpoint.data.questions import QUESTION_BY_ID
from dealpoint.data.sections import Section
from dealpoint.llm.client import ScriptedToolCall, ScriptedTurn

QUESTION = QUESTION_BY_ID["q01"]
CASE = {"case_id": "doc__q01"}
GLM = "z-ai/glm-5.3-flash"
REAL_QUOTE = "converted into the right to receive cash consideration"
INVENTED_QUOTE = "converted into the right to receive shares of Parent"
TEXT = f"6.3. Merger Consideration. Each share shall be {REAL_QUOTE}."
DOC = Document(
    document_id="doc",
    agreement_id="doc",
    text=TEXT,
    sections=[Section(ref="6.3", title="Merger Consideration", start=0, end=len(TEXT))],
    body_start=0,
    body_end=len(TEXT),
)


class StubRetriever:
    def search(self, agreement_id: str, query: str, k: int = 5) -> list[Chunk]:
        return [Chunk(agreement_id, "doc:0", "6.3", 0, len(TEXT), TEXT)]


def search(times: int = 1) -> ScriptedTurn:
    """A turn that asks for `times` searches."""
    calls = [ScriptedToolCall("search_agreement", {"query": f"q{n}"}) for n in range(times)]
    return ScriptedTurn(tool_calls=calls)


def answer(*quotes: str, choice: str = "All Cash") -> ScriptedTurn:
    evidence = [{"section_ref": "6.3", "quote": quote} for quote in quotes]
    finding = {"answer": choice, "evidence": evidence, "rationale": "Section 6.3 says so."}
    return ScriptedTurn(content=json.dumps(finding))


def weighing(*answers: str) -> ScriptedTurn:
    """A weighing with one entry for each of `answers`, by default all that are allowed."""
    entries = [
        {"answer": each, "wording_for": [REAL_QUOTE], "wording_against": []}
        for each in answers or QUESTION.options
    ]
    return ScriptedTurn(content=json.dumps({"entries": entries}))


DONE_SEARCHING = ScriptedTurn(content="")
INVALID = ScriptedTurn(content="not JSON")
CUT_OFF = ScriptedTurn(content="", finish_reason="length")
