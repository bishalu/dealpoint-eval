"""Result rows on disk: strict reading for reports, append and resume for the runner."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from dealpoint.config import (
    COUNTERFACTUAL_JSONL_PATH,
    DEV_JSONL_PATH,
    REPO_ROOT,
    SKILL_DIR,
    TEST_JSONL_PATH,
    to_repo_path,
)
from dealpoint.eval.cases import git_sha7
from dealpoint.llm.claude_cli import run_settings

# Row field -> what to call it when it stops a resume.
SETTINGS = {
    "arm": "version",
    "harness_version": "harness",
    "model": "model",
    "effort": "effort",
    "tool_version": "version of the claude tool",
    "index_version": "search index",
    "chunk_version": "chunking",
    "prompt_version": "prompt",
    "git_sha7": "commit",
    "code_version": "code or case files",
}


class ResultsFileError(RuntimeError):
    """A results file is missing, empty or damaged."""


class ResumeError(RuntimeError):
    """An unfinished run was made with other settings."""


def read_rows(path: Path) -> list[dict]:
    """Every row of a finished results file. Anything less is an error, never zero rows."""
    if not path.is_file():
        raise ResultsFileError(f"results file is missing: {path}")
    rows = []
    # Not splitlines(): it also breaks at characters that a quote may contain.
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ResultsFileError(f"{path}, line {number} is not valid JSON: {exc}") from exc
    if not rows:
        raise ResultsFileError(f"results file is empty: {path}")
    return rows


def append_row(path: Path, row: dict) -> None:
    """Save one finished case so that it survives a crash right after."""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def replace_row(path: Path, row: dict) -> None:
    """Put `row` in place of the saved row for the same case, all at once."""
    rows = [row if old["case_id"] == row["case_id"] else old for old in read_rows(path)]
    unfinished = path.with_name(f"{path.name}.tmp")
    unfinished.unlink(missing_ok=True)
    for each in rows:
        append_row(unfinished, each)
    unfinished.replace(path)


def recover_rows(path: Path) -> list[dict]:
    """The finished rows of an interrupted run. Cuts a half-written last line off the file."""
    if not path.exists():
        return []
    content = path.read_bytes()
    end = content.rfind(b"\n") + 1
    if end < len(content):
        try:
            json.loads(content[end:])
        except ValueError:
            os.truncate(path, end)
        else:  # only the line break is missing
            end = len(content)
            with open(path, "ab") as fh:
                fh.write(b"\n")
    return read_rows(path) if end else []


def digest(paths: list[Path]) -> str:
    sha = hashlib.sha256()
    for path in sorted(paths):
        sha.update(path.relative_to(REPO_ROOT).as_posix().encode() + b"\0")
        sha.update(path.read_bytes() + b"\0")
    return sha.hexdigest()[:12]


def current_settings(
    arm: str, model: str, index_version: str, chunk_version: str, harness_version: int
) -> dict:
    """Everything that decides a result, as saved in each row.

    `code_version` covers edits that are not committed yet, which the commit cannot show.
    """
    skill_files = list(SKILL_DIR.rglob("*.md"))
    code_files = list((REPO_ROOT / "dealpoint").rglob("*.py"))
    case_files = [DEV_JSONL_PATH, TEST_JSONL_PATH, COUNTERFACTUAL_JSONL_PATH]
    return {
        "arm": arm,
        "harness_version": harness_version,
        "model": model,
        **run_settings(model),
        "index_version": index_version,
        "chunk_version": chunk_version,
        "prompt_version": digest([REPO_ROOT / "dealpoint/agent/prompts.py", *skill_files]),
        "git_sha7": git_sha7(),
        "code_version": digest([*code_files, *skill_files, *case_files]),
    }


def _refuse_other_settings(path: Path, rows: list[dict], settings: dict, any_commit: bool) -> None:
    for row in rows:
        changed = [
            f"{label}: {row.get(field, 'not recorded')} then, {settings.get(field, 'not recorded')} now"
            for field, label in SETTINGS.items()
            if row.get(field) != settings.get(field) and not (any_commit and field == "git_sha7")
        ]
        if changed:
            raise ResumeError(
                f"{to_repo_path(path)} holds a run with other settings ({'; '.join(changed)}). "
                "Restore those settings to resume it, or pass --start-over to set it aside "
                "and pay for every case again."
            )


def summary_path_for(results_path: Path) -> Path:
    return results_path.with_name(f"{results_path.stem}_summary.json")


def pauses_path_for(results_path: Path) -> Path:
    return results_path.with_name(f"{results_path.stem}_pauses.json")


def read_pauses(results_path: Path) -> list[dict]:
    path = pauses_path_for(results_path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save_pause(
    results_path: Path,
    *,
    reason: str,
    run_id: str,
    begun: list[str],
    calls: list[dict],
    n_finished: int,
    n_cases: int,
    time: str | None = None,
) -> None:
    """Write down that a run stopped, and what its unfinished cases had used.

    `begun` are the cases that had started and have no row. They run again from the start, so
    `calls`, the lines of the usage ledger, is all that is left of their first attempt.
    """
    lost: dict[str, dict] = {
        case_id: {"case_id": case_id, "calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0}
        for case_id in begun
    }
    for call in calls:
        if call.get("run_id") == run_id and call.get("case_id") in lost:
            case = lost[call["case_id"]]
            case["calls"] += 1
            for field in ("input_tokens", "output_tokens", "usd"):
                case[field] = round(case[field] + call.get(field, 0), 6)
    pause = {
        "time": time or datetime.now(UTC).isoformat(timespec="seconds"),
        # The file is published, and a message from the tool may name the account.
        "reason": re.sub(r"\S+@\S+", "(address left out)", reason),
        "run_id": run_id,
        "n_finished": n_finished,
        "n_cases": n_cases,
        "cases_to_run_again": list(lost.values()),
        "usd_lost": round(sum(case["usd"] for case in lost.values()), 6),
    }
    path = pauses_path_for(results_path)
    unfinished = path.with_name(f"{path.name}.tmp")
    pauses = [*read_pauses(results_path), pause]
    unfinished.write_text(json.dumps(pauses, indent=2, ensure_ascii=False) + "\n", "utf-8")
    unfinished.replace(path)


def save_missed_pauses(
    results_path: Path, *, reason: str, calls: list[dict], finished: set[str], n_cases: int
) -> None:
    """Write down runs that were killed before they could do it themselves.

    Their calls are in the usage ledger, for cases that have no row. A case whose first call
    had not come back leaves no trace.
    """
    known = {pause["run_id"] for pause in read_pauses(results_path)}
    killed: dict[str, list[dict]] = defaultdict(list)
    for call in calls:
        ours = call.get("results_file") == results_path.name and call["run_id"] not in known
        if ours and call["case_id"] not in finished:
            killed[call["run_id"]].append(call)
    for run_id, lost in killed.items():
        save_pause(
            results_path,
            reason=reason,
            run_id=run_id,
            begun=sorted({call["case_id"] for call in lost}),
            calls=lost,
            n_finished=len(finished),
            n_cases=n_cases,
            time=lost[-1]["ts"],
        )


def _set_aside(path: Path) -> None:
    n = 1
    while (kept := path.with_name(f"{path.name}.{n}")).exists():
        n += 1
    path.rename(kept)


def open_run(
    path: Path, name_prefix: str, settings: dict, start_over: bool, any_commit: bool = False
) -> list[dict]:
    """The rows already paid for, or `ResumeError` if they belong to other settings.

    The commit and index are part of the file name, so an unfinished run at another
    commit sits in a different file. `name_prefix` finds it: a run without a summary
    never finished. With `any_commit` the run may continue at another commit, as long as
    `code_version` is the same.
    """
    unfinished = [
        other
        for other in sorted(path.parent.glob("*.jsonl"))
        if other.name.startswith(name_prefix) and not summary_path_for(other).exists()
    ]
    for other in dict.fromkeys([path, *unfinished]):
        rows = recover_rows(other)
        same_run = rows and all(rows[0].get(f) == settings[f] for f in ("arm", "model"))
        if other != path and not same_run:
            continue
        if start_over:
            if rows:
                _set_aside(other)
        else:
            _refuse_other_settings(other, rows, settings, any_commit)
    return [] if start_over else recover_rows(path)
