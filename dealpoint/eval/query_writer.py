"""The search text of version A1, which a model writes once for each question.

`python -m dealpoint.eval.query_writer --model ID [--yes]`

The fixed search text of version A was prepared in advance, with the possible answers
known. Here a model writes it from the same question block that version E sees
before its first search: the plain question, the dataset's label, the allowed answers and
the short notes on the question.
It gets no prepared search text, no agreement text and no correct answer.

The result is saved with the model, its settings, the prompt's hash and the date, and is
never written over. There is one call and one query per question, 12 in all, because a question reads the
same for every agreement. Only the order of its answers differs from case to case, so the
writer gets them in alphabetical order, which says nothing about which is common.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from dealpoint.agent._common import call_with_retries
from dealpoint.agent.harness import CURRENT
from dealpoint.agent.prompts import question_block
from dealpoint.agent.schema import extract_json_object
from dealpoint.agent.skill import notes_block
from dealpoint.config import (
    API_MAX_RETRIES,
    CLAUDE_SHORT_CALL_USD,
    MODEL_QUERIES_PATH,
    RETRIEVER_DEFAULT_K,
    USAGE_LEDGER_PATH,
)
from dealpoint.data.questions import QUESTION_SPEC
from dealpoint.eval.spend import (
    SpendCapError,
    assert_within_cap,
    assert_within_usage_cap,
    fetch_prices,
)
from dealpoint.llm.claude_cli import ClaudeClient, UsageLedger, run_settings, runs_through_claude
from dealpoint.llm.client import CallsBlockedError, ChatResult, OpenRouterRules

MAX_TOKENS = 2000
PROMPT = (
    "You help a user search one long merger agreement. Write one search query for finding "
    "the passage that answers the question below. It is the only search that will be made, "
    f"and only its first {RETRIEVER_DEFAULT_K} results will be read. Use words that the "
    "passage itself is likely to contain. Do not answer the question. Reply with only a "
    'JSON object: {"query": "..."}'
)
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "search_query",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
PURPOSE = "write_search_queries"


class QueryError(RuntimeError):
    """The model's reply, or the saved file, cannot be used."""


def prompt_hash() -> str:
    return hashlib.sha256(PROMPT.encode()).hexdigest()[:12]


def question_texts() -> dict[str, str]:
    """Question id -> what the writer is shown."""
    return {
        question.id: question_block(replace(question, options=tuple(sorted(question.options))))
        + f"\n\n{notes_block(question.id)}"
        for question in QUESTION_SPEC
    }


def write_query(client, model: str, question_text: str) -> str:
    """`question_text` is all that this function, and so the model, is given."""
    result = call_with_retries(
        client,
        API_MAX_RETRIES,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": question_text},
        ],
        model=model,
        response_format=RESPONSE_FORMAT,
        max_tokens=MAX_TOKENS,
        temperature=0,
        extra_body=client.limits(model, CURRENT.version).extra_body,
    )
    reply = extract_json_object(result.content)
    query = json.loads(reply).get("query") if reply else None
    if not isinstance(query, str) or not query.strip():
        raise QueryError(f"no query in the reply to {question_text!r}: {result.content!r}")
    return query.strip()


def estimate_usd(model: str) -> tuple[float, str]:
    """An upper estimate. On OpenRouter, every reply uses its whole token limit."""
    if runs_through_claude(model):
        return CLAUDE_SHORT_CALL_USD * len(QUESTION_SPEC), "list price, not a bill"
    prices, basis = fetch_prices()
    chars = sum(len(PROMPT) + len(text) for text in question_texts().values())
    tokens_in, tokens_out = chars / 3, MAX_TOKENS * len(QUESTION_SPEC)
    price = prices[model]
    return tokens_in * price["prompt"] + tokens_out * price["completion"], basis


def generate(client, model: str, path: Path) -> dict:
    """Write the query for every question, then save them all at once, in a new file."""
    if path.exists():
        raise QueryError(f"{path} exists already, and its queries are written only once")
    entries = {}
    for question_id, text in question_texts().items():
        if hasattr(client, "context"):
            client.context = {"purpose": PURPOSE, "question_id": question_id}
        entries[question_id] = {"question": text, "query": write_query(client, model, text)}
    payload = {
        "model": model,
        **run_settings(model),
        "prompt_hash": prompt_hash(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "questions": entries,
    }
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return payload


def load_queries(path: Path | None = None) -> dict[str, str]:
    """Question id -> the query written for it. A missing or outdated file is an error."""
    path = path or MODEL_QUERIES_PATH
    if not path.is_file():
        raise QueryError(f"{path} is missing. `just write-queries` writes it.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload["questions"]
    shown = {question_id: entry["question"] for question_id, entry in entries.items()}
    if payload["prompt_hash"] != prompt_hash() or shown != question_texts():
        raise QueryError(f"{path} was written for another prompt or other questions")
    queries = {question_id: entry["query"] for question_id, entry in entries.items()}
    empty = [question_id for question_id, query in queries.items() if not query.strip()]
    if empty:
        raise QueryError(f"{path} has no query for {', '.join(empty)}")
    return queries


class FakeWriter(OpenRouterRules):
    """Offline stand-in for the model. Its query is the first line of the question."""

    def chat(self, messages: list[dict], **_):
        return ChatResult(content=json.dumps({"query": messages[-1]["content"].splitlines()[0]}))


def _make_client(model: str) -> Callable:
    if runs_through_claude(model):
        return partial(ClaudeClient, UsageLedger(USAGE_LEDGER_PATH))
    from dealpoint.llm.client import OpenRouterClient

    return OpenRouterClient


def main(argv: list[str] | None = None, make_client: Callable | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dealpoint.eval.query_writer")
    parser.add_argument("--model", help="the model that the versions run on")
    parser.add_argument("--out", type=Path, help=f"default: {MODEL_QUERIES_PATH.name}")
    parser.add_argument("--yes", action="store_true", help="pay for it; else only the estimate")
    parser.add_argument("--fake", action="store_true", help="free dry run; needs --out")
    args = parser.parse_args(argv)

    if args.fake:
        if args.out is None or args.out.resolve() == MODEL_QUERIES_PATH.resolve():
            parser.error("--fake needs its own --out, so that it never passes for the real file")
        try:
            generate(FakeWriter(), "fake", args.out)
        except QueryError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"Wrote made-up queries to {args.out}")
        return 0

    if args.model is None:
        parser.error("--model is required: the queries come from the model under test")
    out = args.out or MODEL_QUERIES_PATH
    if out.exists():
        print(f"{out} exists already, and its queries are written only once.", file=sys.stderr)
        return 1
    usd, basis = estimate_usd(args.model)
    print(f"{len(QUESTION_SPEC)} calls to {args.model}: at most about ${usd:.4f} ({basis})")
    if not args.yes:
        print("Nothing was sent. Add --yes to run it.")
        return 0
    make_client = make_client or _make_client(args.model)
    try:
        if runs_through_claude(args.model):
            assert_within_usage_cap(usd, USAGE_LEDGER_PATH)
        else:
            assert_within_cap(usd)
        generate(make_client(milestone_tag="search_queries"), args.model, out)
    except (CallsBlockedError, QueryError, SpendCapError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
