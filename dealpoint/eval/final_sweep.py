"""Runs the final comparison of all eight versions on one model (docs/next-run.md).

`python -m dealpoint.eval.final_sweep dev|freeze|test [--usage] [--workers N]`

- `dev`: every version on the 58 development cases. May be repeated while tuning.
  `--arms` and `--cases` choose versions and cases, for small checks and tuning.
- `freeze`: writes down the code, prompts, settings, data and index that the test run must use.
- `test`: every version on the 167 test cases and the 30 redacted ones. Refuses to start,
  or to continue, if anything differs from the freeze, or if version E is not ahead of
  version A1 on the development cases and the owner has not decided to run it anyway.
- `--usage` runs nothing. It prints what a stage should use, from the development rows.

A stage that stopped continues with the same command. Finished cases are not run again.
`--fake --out-dir DIR` is a free dry run that saves nothing in the repository.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from dealpoint.agent.harness import CURRENT
from dealpoint.config import (
    ARMS,
    CANONICAL_DIR,
    CLAUDE_LONG_PROMPT_FACTOR,
    CLAUDE_LONG_PROMPT_TOKENS,
    FINAL_FREEZE_PATH,
    FINAL_GO_AHEAD_PATH,
    FINAL_MANIFEST_PATH,
    FINAL_MODEL,
    FINAL_ORDER,
    MODEL_QUERIES_PATH,
    PARALLEL_CASES,
    REPO_ROOT,
    SECTIONS_DIR,
    USAGE_LEDGER_PATH,
    from_repo_path,
    to_repo_path,
)
from dealpoint.corpus.chunks import chunk_version
from dealpoint.corpus.document import load_document
from dealpoint.corpus.retrievers import index_contents, index_version
from dealpoint.eval.cases import load_case_set, resolve_document_id
from dealpoint.eval.four_arm_sweep import append_manifest, load_manifest
from dealpoint.eval.query_writer import QueryError, load_queries
from dealpoint.eval.results_file import ResumeError, current_settings, digest, read_rows
from dealpoint.eval.run import MilestoneSpendCapError, RunStoppedError, run_eval_set
from dealpoint.eval.scoring_rule import tally
from dealpoint.eval.spend import USAGE_CAP_ENV, SpendCapError, realized_usd

TAG = "final"
FAIR, NEW = "A1", "E"  # the two versions that the comparison decides between
# What a commit must hold before it can be frozen.
FROZEN_FILES = ("dealpoint", "skills", "data/eval", "uv.lock")


class StageRefusedError(RuntimeError):
    """A stage was asked for that may not run now. The message says what is missing."""


def stage_cases(stage: str) -> list[dict]:
    if stage == "dev":
        return load_case_set("dev")
    redacted = [case for case in load_case_set("counterfactual") if case["kind"] == "redacted"]
    return [*load_case_set("test"), *redacted]


# --- the freeze ------------------------------------------------------------


def agreement_texts() -> str:
    """Short hash of every text that the cases ask about. Git does not keep these files."""
    cases = [*stage_cases("dev"), *stage_cases("test")]
    documents = {resolve_document_id(case) for case in cases}
    texts = [CANONICAL_DIR / f"{document}.txt" for document in documents]
    return digest([*texts, *(SECTIONS_DIR / f"{document}.json" for document in documents)])


def frozen_settings() -> dict:
    """Everything that decides a result, apart from the version, which `arms` lists.

    An error if a file is missing, so it also shows that a run has all that it needs.
    """
    load_queries()
    written_by = json.loads(MODEL_QUERIES_PATH.read_text(encoding="utf-8"))["model"]
    if written_by != FINAL_MODEL:
        raise QueryError(f"{MODEL_QUERIES_PATH} was written by {written_by}, not {FINAL_MODEL}")
    settings = current_settings(
        "all", FINAL_MODEL, index_version(), chunk_version(), CURRENT.version
    )
    del settings["arm"]
    return {
        **settings,
        "dependencies": digest([REPO_ROOT / "uv.lock"]),
        "saved_queries": digest([MODEL_QUERIES_PATH]),
        "agreement_texts": agreement_texts(),
        "index_contents": index_contents(),
        "arms": {arm: ARMS[arm] for arm in FINAL_ORDER},
    }


def uncommitted() -> str:
    done = subprocess.run(
        ["git", "status", "--porcelain", "--", *FROZEN_FILES],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.rstrip()


def freeze() -> dict:
    if FINAL_FREEZE_PATH.exists():
        raise StageRefusedError(
            f"{FINAL_FREEZE_PATH} exists. A second freeze needs the owner to remove it."
        )
    if changes := uncommitted():
        raise StageRefusedError(
            f"Commit these first, so that the frozen commit holds what is frozen:\n{changes}"
        )
    settings = frozen_settings()
    text = json.dumps(settings, indent=2, sort_keys=True) + "\n"
    FINAL_FREEZE_PATH.write_text(text, encoding="utf-8")
    return settings


def require_freeze() -> None:
    """The commit may differ, because the freeze file itself is committed afterwards.

    `code_version` covers every Python file, prompt and case file.
    """
    if not FINAL_FREEZE_PATH.exists():
        raise StageRefusedError("the test cases are run once, after `just final freeze`")
    frozen = json.loads(FINAL_FREEZE_PATH.read_text(encoding="utf-8"))
    now = frozen_settings()
    names = sorted(frozen.keys() | now.keys())
    changed = [name for name in names if now.get(name) != frozen.get(name)]
    changed = [name for name in changed if name != "git_sha7"]
    if changed:
        raise StageRefusedError(f"changed since the freeze: {', '.join(changed)}")


# --- the lead on the development cases -------------------------------------


def development_rows() -> dict[str, dict[str, list[dict]]]:
    """Code version -> version of the agent -> its rows for all development cases.

    The latest code comes first. Unfinished runs, and runs with a case left to try again
    because the service failed, are left out.
    """
    n_cases = len(stage_cases("dev"))
    runs: dict[str, dict[str, list[dict]]] = {}
    for entry in reversed(load_manifest(FINAL_MANIFEST_PATH)):
        if entry["stage"] == "dev" and entry["n_cases"] == n_cases and not entry["n_to_retry"]:
            rows = read_rows(from_repo_path(entry["results_path"]))
            runs.setdefault(rows[0]["code_version"], {})[entry["arm"]] = rows
    return runs


def require_lead() -> str:
    """Refuse unless E has more correct and fully cited cases than A1, or the owner decided.

    Returns the comparison in words.
    """
    both = [
        (code, runs) for code, runs in development_rows().items() if FAIR in runs and NEW in runs
    ]
    if not both:
        raise StageRefusedError(
            f"no development run has finished for both {FAIR} and {NEW} on the same code: "
            "repeat `just final dev`"
        )
    code, runs = both[0]
    cases = stage_cases("dev")
    correct = {arm: tally(cases, runs[arm])["correct"] for arm in (FAIR, NEW)}
    result = (
        f"{NEW} has {correct[NEW]} and {FAIR} has {correct[FAIR]} of {len(cases)} development "
        f"cases correct (code version {code})"
    )
    if correct[NEW] > correct[FAIR]:
        return result
    decision = {"run_the_test": True, "development": {"code_version": code, "correct": correct}}
    if FINAL_GO_AHEAD_PATH.exists():
        given = json.loads(FINAL_GO_AHEAD_PATH.read_text(encoding="utf-8"))
        signed = str(given.get("decided_by") or "").strip() and given.get("reason")
        if signed and decision.items() <= given.items():
            return f"{result}. {given['decided_by']} decided to run the test anyway"
    example = {**decision, "decided_by": "", "decided_on": "", "reason": ""}
    raise StageRefusedError(
        f"{result}, so {NEW} is not ahead and the test does not run. Only the owner can decide "
        f"to run it anyway, by saving this as {to_repo_path(FINAL_GO_AHEAD_PATH)} with a name, "
        f"a date and a reason filled in:\n{json.dumps(example, indent=2)}"
    )


# --- expected usage --------------------------------------------------------


def _expected(rows: list[dict], cases: list[dict]) -> dict:
    """The average development case, times the number of cases."""

    def total(field: str) -> float:
        return sum(row["record"]["usage"][field] for row in rows)

    scale = len(cases) / len(rows)
    return {
        "cases": len(cases),
        "calls": sum(len(row["record"]["calls"]) for row in rows) * scale,
        "input_tokens": total("input_tokens") * scale,
        "output_tokens": total("output_tokens") * scale,
        "usd": sum(row["usd"] for row in rows) * scale,
        "hours": total("wall_ms") * scale / 3_600_000,
    }


def _expected_whole(rows: list[dict], cases: list[dict]) -> dict:
    """The same for version W, whose usage depends on how long each agreement is.

    A question may reuse the text that the question before it has sent, and is then
    cheaper. Whether that happens is read off the development rows.
    """
    dev = {case["case_id"]: case for case in stage_cases("dev")}

    def chars(case: dict) -> int:
        return len(load_document(resolve_document_id(case)).text)

    def weight(tokens: float) -> float:
        long = tokens > CLAUDE_LONG_PROMPT_TOKENS
        return tokens * (CLAUDE_LONG_PROMPT_FACTOR if long else 1)

    prices: dict[bool, list[float]] = {True: [], False: []}
    tokens_sent = chars_sent = 0
    for row in rows:
        if not row["record"]["calls"]:
            continue
        first_call = row["record"]["calls"][0]
        tokens = first_call["input_tokens"]
        reused = first_call["cached_tokens"] > tokens / 2
        prices[reused].append(row["usd"] / weight(tokens))
        tokens_sent += tokens
        chars_sent += chars(dev[row["case_id"]])
    fresh = prices[False] or prices[True]
    new_text = sum(fresh) / len(fresh)
    same_text = sum(prices[True]) / len(prices[True]) if prices[True] else new_text

    expected = _expected(rows, cases)
    expected["input_tokens"] = expected["usd"] = 0
    asked_before: Counter[str] = Counter()
    for case in cases:
        tokens = chars(case) * tokens_sent / chars_sent
        price = same_text if asked_before[resolve_document_id(case)] else new_text
        asked_before[resolve_document_id(case)] += 1
        expected["input_tokens"] += tokens
        expected["usd"] += price * weight(tokens)
    return expected


def expected_usage(stage: str, workers: int = PARALLEL_CASES) -> str:
    """A table of what every version should use, from its latest development run."""
    latest: dict[str, list[dict]] = {}
    for runs in development_rows().values():
        latest = {**runs, **latest}
    missing = [arm for arm in FINAL_ORDER if arm not in latest]
    if missing:
        raise StageRefusedError(
            f"no finished development run for {', '.join(missing)}: run `just final dev` first"
        )
    cases = stage_cases(stage)
    heading = f"{'version':<8}{'cases':>6}{'calls':>7}{'tokens in':>13}{'tokens out':>12}"
    lines = [heading + f"{'list price':>12}{'hours':>7}"]
    totals: Counter[str] = Counter()
    for arm in FINAL_ORDER:
        whole = ARMS[arm]["loop"] == "whole_agreement"
        usage = (_expected_whole if whole else _expected)(latest[arm], cases)
        usage["hours"] /= workers
        totals.update(usage)
        lines.append(_usage_line(arm, usage))
    lines.append(_usage_line("all", totals))
    used = realized_usd(USAGE_LEDGER_PATH)
    lines.append(
        f"\nHours are rough, for {workers} cases side by side and without pauses. The list price "
        "is not a bill: the calls count against the subscription's limits. The usage ledger "
        f"holds ${used:.2f} so far, so {USAGE_CAP_ENV} must be above ${used + totals['usd']:.2f}."
    )
    return "\n".join(lines)


def _usage_line(name: str, usage) -> str:
    return (
        f"{name:<8}{usage['cases']:>6}{usage['calls']:>7.0f}{usage['input_tokens']:>13,.0f}"
        f"{usage['output_tokens']:>12,.0f}{'$' + format(usage['usd'], '.2f'):>12}"
        f"{usage['hours']:>7.1f}"
    )


# --- running ---------------------------------------------------------------


def run_stage(
    stage: str,
    *,
    arms: tuple[str, ...] = FINAL_ORDER,
    case_ids: list[str] | None = None,
    workers: int = PARALLEL_CASES,
    start_over: bool = False,
    fake: bool = False,
    out_dir: Path | None = None,
    manifest_path: Path = FINAL_MANIFEST_PATH,
) -> list[dict]:
    """Run the versions one after another, and list each finished run in the manifest.

    A run of chosen cases gets files of its own and is not listed, so that it can never
    pass for a run of the whole stage.
    """
    if stage == "test":
        if start_over or case_ids or arms != FINAL_ORDER:
            raise StageRefusedError(
                "the test runs once, for every version and case: --start-over, --arms and "
                "--cases are only for development"
            )
        if not fake:
            require_freeze()
            print(require_lead(), file=sys.stderr)
    elif not fake:
        frozen_settings()  # nothing is missing

    cases = stage_cases(stage)
    if case_ids:
        unknown = set(case_ids) - {case["case_id"] for case in cases}
        if unknown:
            raise StageRefusedError(f"not development cases: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["case_id"] in case_ids]

    entries = []
    for arm in arms:
        if stage == "test" and not fake:
            require_freeze()  # again, because the versions before this one took hours
        print(f"version {arm}: {len(cases)} cases", file=sys.stderr)
        summary = run_eval_set(
            case_set="final_check" if case_ids else f"final_{stage}",
            arm=arm,
            model=FINAL_MODEL,
            case_rows=cases,
            fake=fake,
            out_dir=out_dir,
            milestone_tag=TAG,
            start_over=start_over,
            workers=workers,
            any_commit=True,
        )
        kept = ("arm", "model", "n_cases", "n_to_retry", "harness_version", "index_version")
        kept += ("git_sha7", "est_usd", "realized_usd", "results_path", "summary_path")
        entry = {"stage": stage, **{key: summary[key] for key in kept}}
        if not case_ids:
            append_manifest(entry, manifest_path)
        entries.append(entry)
    return entries


def _versions(text: str) -> tuple[str, ...]:
    chosen = text.split(",")
    if unknown := set(chosen) - set(FINAL_ORDER):
        raise argparse.ArgumentTypeError(f"unknown version: {', '.join(sorted(unknown))}")
    return tuple(arm for arm in FINAL_ORDER if arm in chosen)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dealpoint.eval.final_sweep")
    parser.add_argument("stage", choices=["dev", "freeze", "test"])
    parser.add_argument(
        "--usage", action="store_true", help="print the expected usage of the stage, run nothing"
    )
    parser.add_argument(
        "--arms", type=_versions, default=FINAL_ORDER, help="with dev: versions, such as A1,E"
    )
    parser.add_argument(
        "--cases", type=lambda text: text.split(","), help="with dev: case ids, split by commas"
    )
    parser.add_argument(
        "--workers", type=int, default=PARALLEL_CASES, help="how many cases run side by side"
    )
    parser.add_argument(
        "--start-over",
        action="store_true",
        help="with dev: set aside the saved rows and run every case again",
    )
    parser.add_argument("--fake", action="store_true", help="free dry run; needs --out-dir")
    parser.add_argument("--out-dir", type=Path, help="where a dry run writes")
    args = parser.parse_args(argv)
    if args.fake != (args.out_dir is not None):
        parser.error("--fake and --out-dir go together, so that a dry run saves nothing here")

    try:
        if args.stage == "freeze":
            result: object = freeze()
        elif args.usage:
            print(expected_usage(args.stage, args.workers))
            return 0
        else:
            result = run_stage(
                args.stage,
                arms=args.arms,
                case_ids=args.cases,
                workers=args.workers,
                start_over=args.start_over,
                fake=args.fake,
                out_dir=args.out_dir,
                manifest_path=(
                    args.out_dir / FINAL_MANIFEST_PATH.name if args.fake else FINAL_MANIFEST_PATH
                ),
            )
    except (
        FileNotFoundError,
        KeyboardInterrupt,
        MilestoneSpendCapError,
        QueryError,
        ResumeError,
        RunStoppedError,
        SpendCapError,
        StageRefusedError,
    ) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
