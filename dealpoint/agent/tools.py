"""The three agent tools: pure functions over a `Document` + a `Retriever`.

No LLM, no global state. Each tool returns a `ToolResult` whose rendered
`text` is what the model sees (section ref + canonical offsets on every
block, at most `harness.max_shown_chars` of it at once) plus
`chunk_ids`/`char_ranges` for the execution record's trajectory. A miss
returns an honest message, never an exception and never a silent empty
string — the agent needs to be able to tell "absent" from "broken".
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeVar

from dealpoint.agent.harness import CURRENT, Harness
from dealpoint.config import MAX_DEFINITION_CHARS, RETRIEVER_DEFAULT_K
from dealpoint.corpus.chunks import Chunk
from dealpoint.corpus.document import Document
from dealpoint.corpus.document import defined_term as _defined_term
from dealpoint.corpus.document import get_section as _get_section
from dealpoint.corpus.retrievers import Retriever

_F = TypeVar("_F", bound=Callable)


def _traced(**span_kwargs) -> Callable[[_F], _F]:
    """`@braintrust.traced(...)` when braintrust is importable, else a no-op
    decorator returning the function unchanged (spec §5, deliverable 3).

    Imported lazily so the offline suite and pyright stay clean when
    braintrust is absent, and so this decorator never changes tool output
    regardless of whether the optional dependency is installed.
    """
    try:
        import braintrust

        return braintrust.traced(**span_kwargs)
    except ImportError:

        def _identity(fn: _F) -> _F:
            return fn

        return _identity


@dataclass(frozen=True)
class ToolResult:
    text: str
    chunk_ids: list[str] = field(default_factory=list)
    char_ranges: list[tuple[int, int]] = field(default_factory=list)


def _show(
    section_ref: str, start: int, text: str, harness: Harness, page: int = 1
) -> tuple[str, tuple[int, int]]:
    """One passage as the model sees it, and the character range to record as seen.

    Harness 1 has no pages: it cut a long passage short and recorded all of it.
    """
    size = harness.max_shown_chars
    n_pages = max(1, math.ceil(len(text) / size))
    if page > n_pages:
        raise ValueError(f"there is no page {page}; the last one is {n_pages}")
    body = text[(page - 1) * size : page * size]
    if harness.pages:
        start += (page - 1) * size
        shown = (start, start + len(body))
    else:
        shown = (start, start + len(text))
    header = f"section {section_ref or '(none)'} | chars {shown[0]}-{shown[1]}"
    suffix = ""
    if n_pages > 1 and harness.pages:
        header += f" | page {page} of {n_pages}"
        suffix = f" \u2026[page {page + 1} continues this]" if page < n_pages else ""
    elif n_pages > 1:
        suffix = " \u2026[truncated]"
    return f"[{header}] {body}{suffix}", shown


def show_chunks(chunks: list[Chunk], harness: Harness) -> ToolResult:
    """Search results as the model sees them."""
    shown = [_show(c.section_ref, c.start, c.text, harness) for c in chunks]
    return ToolResult(
        text="\n\n".join(block for block, _ in shown),
        chunk_ids=[c.chunk_id for c in chunks],
        char_ranges=[char_range for _, char_range in shown],
    )


@_traced()
def search_agreement(
    doc: Document,
    retriever: Retriever,
    query: str,
    k: int = RETRIEVER_DEFAULT_K,
    harness: Harness = CURRENT,
) -> ToolResult:
    """Find candidate chunks in `doc` for `query`. Callable repeatedly."""
    chunks: list[Chunk] = retriever.search(doc.document_id, query, k=k)
    if not chunks:
        return ToolResult(text=f'no results for query "{query}" in this agreement')
    return show_chunks(chunks, harness)


@_traced()
def get_section(
    doc: Document, section_ref: str, page: int = 1, harness: Harness = CURRENT
) -> ToolResult:
    """Follow a cross-reference (e.g. "as set forth in Section 6.3(b)")."""
    section = _get_section(doc, section_ref)
    if section is None:
        return ToolResult(text=f'no section matching "{section_ref}" in this agreement')
    text = doc.text[section.start : section.end]
    block, shown = _show(section.ref, section.start, text, harness, max(page, 1))
    return ToolResult(text=block, char_ranges=[shown])


@_traced()
def lookup_defined_term(
    doc: Document, term: str, page: int = 1, harness: Harness = CURRENT
) -> ToolResult:
    """Return the `"Term" means ...` block for `term`, fuzzy on casing/quotes/prefix."""
    max_chars = None if harness.pages else MAX_DEFINITION_CHARS
    dt = _defined_term(doc, term, max_chars)
    if dt is None:
        return ToolResult(text=f'no definition found for "{term}" in this agreement')
    block, shown = _show(dt.section_ref, dt.start, dt.text, harness, max(page, 1))
    return ToolResult(text=block, char_ranges=[shown])


def run_tool(
    name: str, args: dict, doc: Document, retriever: Retriever, harness: Harness
) -> ToolResult:
    """The tool call that the model asked for. A bad call gets a message, never an exception."""
    try:
        if name == "search_agreement":
            k = int(args.get("k", RETRIEVER_DEFAULT_K) or RETRIEVER_DEFAULT_K)
            return search_agreement(doc, retriever, args.get("query", ""), k=k, harness=harness)
        page = int(args.get("page") or 1) if harness.pages else 1
        if name == "get_section":
            return get_section(doc, args.get("section_ref", ""), page, harness)
        if name == "lookup_defined_term":
            return lookup_defined_term(doc, args.get("term", ""), page, harness)
    except Exception as exc:  # noqa: BLE001 - a tool must never crash the loop
        return ToolResult(text=f"tool {name!r} raised an error: {exc}")
    return ToolResult(text=f"unknown tool {name!r}")


def tool_schemas(harness: Harness = CURRENT) -> list[dict]:
    """OpenAI-format tool definitions for the three tools.

    `search_agreement` exposes only `query` and `k` — the document is bound
    by the harness, never chosen by the model (brief §1.3).
    """
    page = {
        "page": {
            "type": "integer",
            "description": "which page of a long result to return",
            "default": 1,
        }
    }
    page = page if harness.pages else {}
    return [
        {
            "type": "function",
            "function": {
                "name": "search_agreement",
                "description": (
                    "Find candidate passages in the current agreement matching a query. "
                    "Callable repeatedly with different phrasing."
                ),
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "query": {"type": "string", "description": "search query"},
                        "k": {
                            "type": "integer",
                            "description": "number of results to return",
                            "default": RETRIEVER_DEFAULT_K,
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_section",
                "description": (
                    "Look up a section of the current agreement by its reference "
                    '(e.g. "6.3", "Section 6.3(b)", "Article VI"), to follow a '
                    "cross-reference."
                ),
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "section_ref": {"type": "string", "description": "section reference"},
                        **page,
                    },
                    "required": ["section_ref"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "lookup_defined_term",
                "description": (
                    'Return the `"Term" means ...` definition block for a defined term '
                    'in the current agreement (e.g. "Material Adverse Effect").'
                ),
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "term": {"type": "string", "description": "defined term to look up"},
                        **page,
                    },
                    "required": ["term"],
                },
            },
        },
    ]
