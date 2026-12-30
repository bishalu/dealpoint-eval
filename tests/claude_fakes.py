"""A run on a Claude model without the `claude` tool: the replies are made up here."""

from __future__ import annotations

import json
import threading
import time

from dealpoint.config import FINAL_MODEL
from dealpoint.corpus.chunks import Chunk
from dealpoint.corpus.document import Document
from dealpoint.eval import results_file, spend
from dealpoint.eval import run as runner
from dealpoint.llm import claude_cli

CLAUSE = "Each share shall be converted into the right to receive cash without interest."
LIMIT = {
    "is_error": True,
    "num_turns": 1,
    "modelUsage": {},
    "result": "You've hit your 5-hour limit, someone@example.com \u00b7 resets 1:39pm",
    "api_error_status": 429,
}


def case(n: int, agreement: str | None = None, **fields) -> dict:
    return {
        "case_id": f"c{n}",
        "case_set": "test",
        "agreement_id": agreement or f"d{n}",
        "question_id": "q01",
        "gold_answer": "All Cash",
        "majority_answer": "All Cash",
        "gold_spans": [{"start": 0, "end": len(CLAUSE)}],
        **fields,
    }


def finding(answer: str = "All Cash", quote: str = CLAUSE) -> dict:
    return {
        "answer": answer,
        "evidence": [{"section_ref": "1", "quote": quote}],
        "rationale": "It says so.",
    }


class Search:
    def search(self, agreement_id: str, query: str, k: int = 5) -> list[Chunk]:
        text = f"{CLAUSE} [{agreement_id}]"
        return [Chunk(agreement_id, f"{agreement_id}:0", "1", 0, len(text), text)]


class ClaudeRuns:
    """Starts runs, and keeps what the calls saw.

    `answers` maps a case to its replies, in order: a finding, a complete reply such as
    `LIMIT`, or a function that waits or raises first. A case without any answers right.
    """

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.folder = tmp_path / "results"
        self.ledger = tmp_path / "usage.jsonl"
        self.answers: dict[str, list] = {}
        self.started: list[str] = []
        self.at_once = self.most_at_once = 0
        self._lock = threading.Lock()
        monkeypatch.setenv(spend.USAGE_CAP_ENV, "1000")
        monkeypatch.setattr(claude_cli, "claude_program", lambda: "/nowhere/claude")
        monkeypatch.setattr(claude_cli, "tool_version", lambda _: "9.9.9")
        monkeypatch.setattr(results_file, "git_sha7", lambda: "aaaaaaa")
        monkeypatch.setattr(runner, "USAGE_LEDGER_PATH", self.ledger)
        monkeypatch.setattr(runner, "_build_retriever", lambda *_: Search())
        monkeypatch.setattr("dealpoint.corpus.document.load_document", document)
        monkeypatch.setattr(claude_cli.ClaudeClient, "_run", self._reply_for())

    def _reply_for(self):
        def _run(client, system, prompt, model, schema):
            case_id = client.context["case_id"]
            with self._lock:
                self.started.append(case_id)
                self.at_once += 1
                self.most_at_once = max(self.most_at_once, self.at_once)
            try:
                time.sleep(0.002)
                return self._reply(case_id, system + prompt, model, schema)
            finally:
                with self._lock:
                    self.at_once -= 1

        return _run

    def _reply(self, case_id: str, sent: str, model: str, schema: dict) -> dict:
        wanted = schema["properties"]
        if "next" in wanted:
            structured = {"next": {"action": claude_cli.FINISHED}}
        elif "entries" in wanted:
            options = wanted["entries"]["items"]["properties"]["answer"]["enum"]
            empty = {"wording_for": [], "wording_against": []}
            structured = {"entries": [{"answer": option, **empty} for option in options]}
        else:
            planned = self.answers.get(case_id)
            structured = planned.pop(0) if planned else finding()
            if callable(structured):
                structured = structured()
            if "is_error" in structured:
                return structured
        # The number of the agreement that was really sent, whatever the client says.
        number = int(sent.split("[d")[1].split("]")[0]) if "[d" in sent else 0
        usage = {"inputTokens": 100_000, "outputTokens": number, "costUSD": 0.01}
        return {"num_turns": 2, "structured_output": structured, "modelUsage": {model: usage}}

    def start(self, cases: list[dict], arm: str = "A", **options) -> dict:
        self.started.clear()
        options = {"any_commit": True, "out_dir": self.folder, **options}
        return runner.run_eval_set("trial", arm, FINAL_MODEL, case_rows=cases, **options)

    def rows(self) -> list[dict]:
        paths = self.folder.glob("*.jsonl")
        return [json.loads(line) for path in paths for line in path.read_text().splitlines()]

    def calls(self) -> list[dict]:
        return [json.loads(line) for line in self.ledger.read_text().splitlines()]

    def pauses(self) -> list[dict]:
        paths = self.folder.glob("*_pauses.json")
        return [pause for path in paths for pause in json.loads(path.read_text())]


def document(document_id: str) -> Document:
    text = f"{CLAUSE} [{document_id}]"
    return Document(document_id, document_id.split("__")[0], text, [], 0, len(text))
