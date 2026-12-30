import pytest

from dealpoint.agent.harness import HARNESS_1, HARNESS_2
from dealpoint.agent.tools import (
    get_section,
    lookup_defined_term,
    run_tool,
    search_agreement,
    tool_schemas,
)
from dealpoint.config import CHUNK_TARGET_CHARS, MAX_TOOL_RESULT_CHARS
from dealpoint.corpus.chunks import Chunk
from dealpoint.corpus.document import Document
from dealpoint.data.sections import Section

pytestmark = pytest.mark.gate_m1


class StubRetriever:
    """A plain-list-backed stub -- no Qdrant, no ONNX."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks

    def search(self, agreement_id: str, query: str, k: int = 5) -> list[Chunk]:
        return [c for c in self._chunks if c.agreement_id == agreement_id][:k]


def _make_doc() -> Document:
    text = (
        "Article I THE MERGER 6.1. Foo. Some text about representations. "
        '6.3. Baz. "Material Adverse Effect" means a materially adverse change '
        "to the Company."
    )
    sections = [
        Section(ref="ARTICLE I", title="THE MERGER", start=0, end=text.index("6.1.")),
        Section(ref="6.1", title="Foo", start=text.index("6.1."), end=text.index("6.3. Baz")),
        Section(ref="6.3", title="Baz", start=text.index("6.3. Baz"), end=len(text)),
    ]
    return Document(
        document_id="doc_x",
        agreement_id="doc_x",
        text=text,
        sections=sections,
        body_start=0,
        body_end=len(text),
    )


def test_search_agreement_returns_section_ref_and_offsets():
    doc = _make_doc()
    chunk = Chunk(
        agreement_id="doc_x",
        chunk_id="doc_x:0-10",
        section_ref="6.1",
        start=0,
        end=10,
        text=doc.text[0:10],
    )
    retriever = StubRetriever([chunk])
    result = search_agreement(doc, retriever, "foo", k=5)
    assert "section 6.1" in result.text
    assert "chars 0-10" in result.text
    assert result.chunk_ids == ["doc_x:0-10"]
    assert result.char_ranges == [(0, 10)]


def test_search_agreement_miss_returns_message_not_exception():
    doc = _make_doc()
    retriever = StubRetriever([])
    result = search_agreement(doc, retriever, "nothing matches", k=5)
    assert "no results" in result.text
    assert result.chunk_ids == []


def test_get_section_hit():
    doc = _make_doc()
    result = get_section(doc, "6.3")
    assert "section 6.3" in result.text
    assert "Material Adverse Effect" in result.text
    assert len(result.char_ranges) == 1


def test_get_section_miss_returns_message():
    doc = _make_doc()
    result = get_section(doc, "99.99")
    assert 'no section matching "99.99"' in result.text


def test_lookup_defined_term_hit():
    doc = _make_doc()
    result = lookup_defined_term(doc, "Material Adverse Effect")
    assert "Material Adverse Effect" in result.text
    assert "section 6.3" in result.text


def test_lookup_defined_term_miss_returns_message():
    doc = _make_doc()
    result = lookup_defined_term(doc, "Nonexistent Term")
    assert 'no definition found for "Nonexistent Term"' in result.text


def _long_doc(text: str) -> Document:
    return Document(
        document_id="doc_long",
        agreement_id="doc_long",
        text=text,
        sections=[Section(ref="9.9", title="Long", start=0, end=len(text))],
        body_start=0,
        body_end=len(text),
    )


def test_harness_1_cuts_a_long_section_and_keeps_its_reference():
    long_text = "x " * (MAX_TOOL_RESULT_CHARS + 500)
    result = get_section(_long_doc(long_text), "9.9", harness=HARNESS_1)
    assert "section 9.9" in result.text
    assert "[truncated]" in result.text
    # header + truncated body should be much shorter than the raw section
    assert len(result.text) < len(long_text)


@pytest.mark.parametrize("tool", ["get_section", "lookup_defined_term"])
def test_a_long_result_can_be_read_to_its_end_and_the_record_holds_what_was_shown(tool):
    text = '"Knowledge" means ' + "".join(f"word{i} " for i in range(1500))
    doc = _long_doc(text)
    args = {"section_ref": "9.9"} if tool == "get_section" else {"term": "Knowledge"}
    read, page = "", 1
    while len(read) < len(text):
        result = run_tool(tool, {**args, "page": page}, doc, StubRetriever([]), HARNESS_2)
        ((start, end),) = result.char_ranges
        assert start == len(read)
        assert text[start:end] in result.text
        assert (f"page {page + 1} continues this" in result.text) == (end < len(text))
        read += text[start:end]
        page += 1
    assert read == text
    assert page > 2

    beyond = run_tool(tool, {**args, "page": page}, doc, StubRetriever([]), HARNESS_2)
    assert "there is no page" in beyond.text
    assert beyond.char_ranges == []


def test_a_search_passage_is_shown_whole():
    text = "y" * CHUNK_TARGET_CHARS
    chunk = Chunk("doc_long", "doc_long:0", "9.9", 0, len(text), text)
    doc, retriever = _long_doc(text), StubRetriever([chunk])
    assert text in search_agreement(doc, retriever, "y").text
    assert text not in search_agreement(doc, retriever, "y", harness=HARNESS_1).text


def test_search_agreement_never_returns_another_documents_chunks():
    doc = _make_doc()
    other_chunk = Chunk(
        agreement_id="other_doc",
        chunk_id="other_doc:0-5",
        section_ref="1.1",
        start=0,
        end=5,
        text="hello",
    )
    retriever = StubRetriever([other_chunk])
    result = search_agreement(doc, retriever, "anything", k=5)
    assert "no results" in result.text


def test_tool_schemas_search_agreement_exposes_only_query_and_k():
    schemas = tool_schemas()
    search_schema = next(s for s in schemas if s["function"]["name"] == "search_agreement")
    props = search_schema["function"]["parameters"]["properties"]
    assert set(props.keys()) == {"query", "k"}
