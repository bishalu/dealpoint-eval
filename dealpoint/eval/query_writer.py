"""Search text that a model writes from the plain question alone.

`python -m dealpoint.eval.query_writer [--yes] [--fake]`

The fixed search text for each question was prepared with the dataset's answer options in
view, so scores that rest on it say little about a new question. Here a model gets the question as a user would
ask it, and nothing else: no search text, dataset label, answer option or agreement text.

The result is saved with the model, the prompt's hash and the date, so that searching with
it later is free and repeatable. There is one call per question, 12 in all, because a
question reads the same for every agreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from dealpoint.agent._common import call_with_retries
from dealpoint.agent.harness import CURRENT
from dealpoint.agent.schema import extract_json_object
from dealpoint.config import API_MAX_RETRIES, MODEL_QUERIES_PATH, WORKHORSE_MODEL
from dealpoint.data.questions import QUESTION_SPEC
from dealpoint.eval.spend import SpendCapError, assert_within_cap, fetch_prices
from dealpoint.llm.client import ChatResult, OpenRouterRules

N_QUERIES = 4
MAX_TOKENS = 2000
PROMPT = (
    "You help a user search one long merger agreement. Write "
    f"{N_QUERIES} short search queries for finding the passage that answers the user's "
    "question. Use words that the passage itself is likely to contain, and make the "
    'queries differ from one another. Reply with only a JSON object: {"queries": ["..."]}'
)
PURPOSE = "write_search_queries"


class QueryError(RuntimeError):
    """The model's reply, or the saved file, cannot be used."""


def prompt_hash() -> str:
    return hashlib.sha256(f"{PROMPT}\0{N_QUERIES}".encode()).hexdigest()[:12]


def plain_questions() -> dict[str, str]:
    """Question id -> the question as a user would ask it."""
    return {question.id: question.gloss for question in QUESTION_SPEC}


def write_queries(client, model: str, plain_question: str) -> list[str]:
    """`plain_question` is all that this function, and so the model, is given."""
    result = call_with_retries(
        client,
        API_MAX_RETRIES,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": plain_question},
        ],
        model=model,
        response_format={"type": "json_object"},
        max_tokens=MAX_TOKENS,
        temperature=0,
        extra_body=client.limits(model, CURRENT.version).extra_body,
    )
    reply = extract_json_object(result.content)
    queries = json.loads(reply).get("queries") if reply else None
    usable = isinstance(queries, list) and all(isinstance(q, str) and q for q in queries)
    if not usable or not queries:
        raise QueryError(f"no queries in the reply to {plain_question!r}: {result.content!r}")
    return queries[:N_QUERIES]


def estimate_usd(model: str) -> tuple[float, str]:
    """An upper estimate: every reply uses its whole token limit."""
    prices, basis = fetch_prices()
    chars = sum(len(PROMPT) + len(question) for question in plain_questions().values())
    tokens_in, tokens_out = chars / 3, MAX_TOKENS * len(QUESTION_SPEC)
    price = prices[model]
    return tokens_in * price["prompt"] + tokens_out * price["completion"], basis


def generate(client, model: str, path: Path) -> dict:
    """Write the queries for every question, then save them all at once."""
    entries = {}
    for question_id, question in plain_questions().items():
        if hasattr(client, "context"):
            client.context = {"purpose": PURPOSE, "question_id": question_id}
        entries[question_id] = {
            "question": question,
            "queries": write_queries(client, model, question),
        }
    payload = {
        "model": model,
        "prompt_hash": prompt_hash(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "questions": entries,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_queries(path: Path = MODEL_QUERIES_PATH) -> dict[str, list[str]]:
    """Plain question -> the queries written from it. An outdated file is an error."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = {qid: entry["question"] for qid, entry in payload["questions"].items()}
    if payload["prompt_hash"] != prompt_hash() or questions != plain_questions():
        raise QueryError(f"{path} was written for another prompt or other questions")
    return {entry["question"]: entry["queries"] for entry in payload["questions"].values()}


class FakeWriter(OpenRouterRules):
    """Offline stand-in for the model. Its queries are the question's own words."""

    def chat(self, messages: list[dict], **_):
        words = messages[-1]["content"].rstrip("?").split()
        queries = [" ".join(words[start::N_QUERIES]) for start in range(N_QUERIES)]
        return ChatResult(content=json.dumps({"queries": queries}))


def main(argv: list[str] | None = None, make_client: Callable | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dealpoint.eval.query_writer")
    parser.add_argument("--model", default=WORKHORSE_MODEL)
    parser.add_argument("--out", type=Path, help=f"default: {MODEL_QUERIES_PATH.name}")
    parser.add_argument("--yes", action="store_true", help="pay for it; else only the estimate")
    parser.add_argument("--fake", action="store_true", help="free dry run; needs --out")
    args = parser.parse_args(argv)

    if args.fake:
        if args.out is None:
            parser.error("--fake needs --out, so that a dry run never passes for the real file")
        generate(FakeWriter(), "fake", args.out)
        print(f"Wrote made-up queries to {args.out}")
        return 0

    out = args.out or MODEL_QUERIES_PATH
    if out.exists():
        print(f"{out} exists already. Remove it to pay for new queries.", file=sys.stderr)
        return 1
    usd, basis = estimate_usd(args.model)
    print(f"{len(QUESTION_SPEC)} calls to {args.model}: at most about ${usd:.4f} ({basis})")
    if not args.yes:
        print("Nothing was sent. Add --yes to run it.")
        return 0
    try:
        assert_within_cap(usd)
    except SpendCapError as exc:
        print(exc, file=sys.stderr)
        return 1
    if make_client is None:
        from dealpoint.llm.client import OpenRouterClient

        make_client = OpenRouterClient
    generate(make_client(milestone_tag="search_queries"), args.model, out)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
