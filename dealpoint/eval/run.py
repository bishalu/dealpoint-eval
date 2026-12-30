"""The eval runner: an arm x model over a case set (spec §4).

`python -m dealpoint.eval.run --set dev|test|counterfactual --arm A1|A|B|C|D|E1|E|W --model <id>
                              [--limit N] [--cases id,id] [--fake] [--out-dir DIR]
                              [--harness 1|2] [--start-over]`

Appends one result row per case (finding, execution record, every score) to
`data/results/{set}_{arm}_{model_slug}_{index_version}_{git_sha7}.jsonl` as soon
as the case finishes, and writes a summary JSON once all of them have. Running
the same command again after an interruption runs only the cases without a row.
A saved row is final, with one exception: a case that the model service failed is run
again, at most `MAX_PROVIDER_RETRIES` times, whichever version it was. Retrying any other
failure would give some versions more chances than others.
Works with no network except OpenRouter, and with Braintrust entirely absent.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from dealpoint.agent.harness import CURRENT, HARNESSES, Harness
from dealpoint.agent.versions import build_version_retriever, require_inputs, run_version
from dealpoint.config import ARMS, MAX_PROVIDER_RETRIES, RESULTS_DIR, to_repo_path
from dealpoint.corpus.chunks import Chunk, chunk_document
from dealpoint.corpus.chunks import chunk_version as _chunk_version
from dealpoint.eval.cases import (
    load_case_set,
    resolve_document_id,
    resolve_question,
    slugify_model,
)
from dealpoint.eval.query_writer import QueryError
from dealpoint.eval.results_file import (
    ResumeError,
    append_row,
    current_settings,
    open_run,
    replace_row,
    summary_path_for,
)
from dealpoint.eval.scorers import majority_baseline, score_case, summarise
from dealpoint.eval.scoring_rule import tally
from dealpoint.eval.spend import SpendCapError

if TYPE_CHECKING:
    from dealpoint.corpus.retrievers import Retriever

MILESTONE_ABSOLUTE_ENV = "DEALPOINT_MILESTONE_ABSOLUTE_USD"
MILESTONE_SPEND_START_ENV = "DEALPOINT_MILESTONE_SPEND_START_USD"


class MilestoneSpendCapError(RuntimeError):
    """Raised when a sweep would push this milestone's own new spend over its
    per-milestone absolute (spec §5, "Milestone spend guard in the runner").
    """


class RunStoppedError(RuntimeError):
    """The spend cap was reached. The finished cases are saved."""


def _assert_within_milestone_absolute(est_usd: float) -> None:
    """Refuse to start a sweep when (ledger realized - start) + estimate > absolute.

    Reads `DEALPOINT_MILESTONE_ABSOLUTE_USD` and `DEALPOINT_MILESTONE_SPEND_START_USD`
    from the environment. Both are optional; without them this guard does nothing.
    `MAX_OPENROUTER_SPEND_USD` applies either way (`assert_within_cap`).
    """
    import os

    absolute_raw = os.environ.get(MILESTONE_ABSOLUTE_ENV, "").strip()
    start_raw = os.environ.get(MILESTONE_SPEND_START_ENV, "").strip()
    if not absolute_raw or not start_raw:
        return
    try:
        absolute = float(absolute_raw)
        start = float(start_raw)
    except ValueError:
        return
    from dealpoint.eval.spend import realized_usd

    realized = realized_usd()
    new_spend = realized - start
    projected = new_spend + est_usd
    if projected > absolute:
        raise MilestoneSpendCapError(
            f"projected new milestone spend ${projected:.4f} (already spent ${new_spend:.4f} "
            f"since baseline ${start:.4f} + estimate ${est_usd:.4f}) exceeds this milestone's "
            f"absolute ${absolute:.2f} ({MILESTONE_ABSOLUTE_ENV})"
        )


def _assert_affordable(est_usd: float) -> None:
    from dealpoint.eval.spend import assert_within_cap

    assert_within_cap(est_usd)
    _assert_within_milestone_absolute(est_usd)


class OfflineChunkRetriever:
    """Deterministic, offline stand-in for the dense retriever.

    Arm A always calls `retriever.search(...)`, so `--fake` runs would
    otherwise require a built Qdrant index. This returns the first `k`
    section-bounded chunks for the document, computed straight from the
    canonical text -- no index, no embeddings, no network.
    """

    def search(self, agreement_id: str, query: str, k: int = 5) -> list[Chunk]:
        from dealpoint.corpus.document import load_document

        doc = load_document(agreement_id)
        chunks = chunk_document(doc)
        return chunks[:k]


def _build_client(fake: bool, milestone_tag: str):
    if fake:
        from dealpoint.llm.client import FakeClient, ScriptedTurn

        return FakeClient(
            script=[
                ScriptedTurn(content=None, tool_calls=None),
                ScriptedTurn(
                    content=json.dumps(
                        {
                            "answer": "ABSTAIN",
                            "evidence": [],
                            "rationale": "Fake client scripted response for the eval runner.",
                        }
                    )
                ),
            ]
            * 200  # generous: enough turns for both arms across a --limit sweep
        )
    from dealpoint.llm.client import OpenRouterClient

    return OpenRouterClient(milestone_tag=milestone_tag)


# Qdrant local mode allows exactly one open client per index path (spec §5
# wiring note: "Construct the retriever once per sweep, not per case"). This
# module-level cache goes further -- once per *process* -- because a second
# `QdrantClient(path=...)` opened while the first is still alive (even
# transiently, before Python's GC gets around to collecting the first one)
# raises `RuntimeError: already accessed by another instance`. Caching by a
# key that only depends on the *retriever config* (never on `arm`) means
# repeated calls across arms/sweeps in one process reuse the same client.
_RETRIEVER_CACHE: dict[str, Retriever | None] = {}


def _build_retriever(fake: bool, arm: str) -> Retriever | None:
    """Build (or reuse) the search that a version uses.

    Every version shares one `DenseRetriever`, because Qdrant local mode allows one open
    client per index: a second one raises `RuntimeError: already accessed by another
    instance`, which would fail every case of the version that came second.
    """
    if fake:
        return OfflineChunkRetriever()

    dense = _RETRIEVER_CACHE.get("open index")
    if dense is None:
        from dealpoint.corpus.retrievers import DenseRetriever

        dense = _RETRIEVER_CACHE["open index"] = DenseRetriever()
    key = json.dumps(ARMS[arm]["retriever"], sort_keys=True)
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = build_version_retriever(arm, dense=dense)
    return _RETRIEVER_CACHE[key]


def _to_retry(row: dict, harness: Harness) -> bool:
    """Whether a saved case may be run again: only if the model service failed it."""
    return (
        harness.retries_provider_failures
        and row["record"].get("provider_failure", False)
        and len(row.get("earlier_attempts", [])) < MAX_PROVIDER_RETRIES
    )


def _add_earlier_attempts(row: dict, failed: dict) -> None:
    """Keep the failed attempt's reason and cost in the row that replaces it."""
    attempt = {"failure_detail": failed["record"]["failure_detail"], "usd": failed["usd"]}
    earlier = failed.get("earlier_attempts", [])
    row["earlier_attempts"] = [*earlier, attempt]
    row["usd"] += failed["usd"]


def _select_cases(case_set: list[dict], cases_arg: str | None, limit: int | None) -> list[dict]:
    if cases_arg:
        wanted = [c.strip() for c in cases_arg.split(",") if c.strip()]
        by_id = {c["case_id"]: c for c in case_set}
        selected = [by_id[cid] for cid in wanted if cid in by_id]
    else:
        selected = sorted(case_set, key=lambda c: c["case_id"])
    if limit is not None:
        selected = selected[:limit]
    return selected


def result_stem(case_set_name: str, arm: str, model: str, index_version: str, sha7: str) -> str:
    return f"{case_set_name}_{arm}_{slugify_model(model)}_{index_version}_{sha7}"


def run_eval_set(
    case_set: str,
    arm: str,
    model: str,
    limit: int | None = None,
    cases: str | None = None,
    case_rows: list[dict] | None = None,
    fake: bool = False,
    out_dir: Path | None = None,
    milestone_tag: str = "m2",
    extra_context: dict | None = None,
    client: object | None = None,
    start_over: bool = False,
    harness: Harness = CURRENT,
) -> dict:
    """Run one arm x model over (a slice of) one case set. Returns the summary dict.

    Writes the result JSONL and summary JSON under `out_dir` (default
    `data/results/`). Every case is wrapped in its own `try/except` so one
    crashing case does not throw away the whole sweep.

    Cases that already have a saved row are not run again, unless the model service
    failed them (`_to_retry`). `ResumeError` if the
    saved rows were made with other settings; `start_over` sets them aside and
    runs every case. Spending is checked before the run and after every case, and
    `RunStoppedError` ends the run when the next case would pass the cap. The
    check uses the average cost of a case, so the last case can overshoot a little.

    `case_set` is normally one of `"dev"`/`"test"`/`"counterfactual"`, loaded
    from its JSONL and (optionally) filtered by `cases`. When `case_rows` is
    given instead (the frozen `test_subset_v1` case, which spans both `test`
    and `counterfactual`), those rows are used directly, in the order given,
    and `case_set` is used only as a label for the output filename -- each
    row's own `case_set` field (from its source JSONL) still drives scoring
    (spec deliverable 4/6).

    `extra_context` (M6, spec deliverable 1 "Metered-call discipline"): merged
    into every per-case `client.context` dict on top of the runner's own
    `arm`/`case_id`/`case_set`/`git_sha7` keys -- e.g.
    `{"purpose": "probe", "probe_model": "..."}` for a slate-verification
    probe, so the ledger records it as a probe rather than a case run.

    `client` (M6, `dealpoint.eval.pareto_slate.probe_candidate`): a pre-built
    client (real or `FakeClient`) to use instead of constructing one
    internally -- lets a caller drive this exact code path offline with a
    scripted `FakeClient`. Default `None` preserves the existing
    `_build_client(fake, milestone_tag)` behaviour byte-for-byte.
    """
    from dealpoint.agent.schema import ExecutionRecord, Usage
    from dealpoint.corpus.document import load_document
    from dealpoint.corpus.retrievers import index_version as compute_index_version

    if case_rows is not None:
        selected = list(case_rows)
        if limit is not None:
            selected = selected[:limit]
    else:
        all_cases = load_case_set(case_set)
        selected = _select_cases(all_cases, cases, limit)
    selected = list({case["case_id"]: case for case in selected}.values())  # each case once

    index_version = "offline" if fake else compute_index_version()
    chunk_ver = _chunk_version()
    settings = current_settings(arm, model, index_version, chunk_ver, harness.version)
    sha7 = settings["git_sha7"]

    out_dir = out_dir if out_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{result_stem(case_set, arm, model, index_version, sha7)}.jsonl"
    summary_path = summary_path_for(results_path)

    prefix = f"{case_set}_{arm}_{slugify_model(model)}_"
    saved = {
        row["case_id"]: row for row in open_run(results_path, prefix, settings, start_over)
    }
    failed = {case_id: row for case_id, row in saved.items() if _to_retry(row, harness)}
    to_run = [
        case for case in selected if case["case_id"] not in saved or case["case_id"] in failed
    ]
    n_resumed = len(selected) - len(to_run)

    per_case = 0.0
    est_usd: float | None = None
    est_basis: str | None = None
    if not fake:
        from dealpoint.eval.spend import per_case_usd

        per_case, est_basis = per_case_usd(arm, model, harness_version=harness.version)
        est_usd = round(per_case * len(selected), 6)

    if to_run:
        require_inputs(arm)
        if not fake:
            _assert_affordable(per_case * len(to_run))
        client = client if client is not None else _build_client(fake, milestone_tag)
        retriever = _build_retriever(fake, arm)
        summary_path.unlink(missing_ok=True)  # it no longer describes a finished run

    started_at = datetime.now(UTC).isoformat()
    run_id = uuid.uuid4().hex[:12]

    for n_run, case in enumerate(to_run):
        if n_run and not fake:
            try:
                _assert_affordable(per_case)
            except (SpendCapError, MilestoneSpendCapError) as exc:
                raise RunStoppedError(
                    f"Stopped with {n_resumed + n_run} of {len(selected)} cases finished and "
                    f"saved in {to_repo_path(results_path)}. {exc} To run the other cases, "
                    "raise the cap and repeat the same command."
                ) from exc

        if hasattr(client, "context"):
            # `run_id` lets dealpoint.eval.spend.per_case_usd tell repeated
            # executions of one case apart, also at the same commit.
            case_context = {
                "arm": arm,
                "case_id": case["case_id"],
                "case_set": case_set,
                "git_sha7": sha7,
                "run_id": run_id,
                "harness_version": harness.version,
            }
            if extra_context:
                case_context.update(extra_context)
            client.context = case_context  # type: ignore[attr-defined]

        try:
            document_id = resolve_document_id(case)
            doc = load_document(document_id)
            question = resolve_question(case)
            finding, record = run_version(
                arm, case, doc, retriever, client, question, model, index_version, harness
            )
        except Exception as exc:  # noqa: BLE001 - one bad case must not kill the sweep
            from dealpoint.agent._common import describe_exception

            finding = None
            doc = None
            record = ExecutionRecord(
                status="EXECUTION_FAILED",
                failure_reason="tool_error",
                trajectory=[],
                usage=Usage(),
                wall_ms=0,
                model=model,
                arm=arm,
                case_id=case.get("case_id", ""),
                index_version=index_version,
                chunk_version=chunk_ver,
                failure_detail=describe_exception(exc),
            )

        scores = score_case(case, finding, record, doc)

        from dealpoint.eval.scorers import skill_adherence_detail

        row = {
            "case_id": case["case_id"],
            "case_set": case.get("case_set", case_set),
            "question_id": case["question_id"],
            **settings,
            "finding": finding.model_dump() if finding is not None else None,
            "record": record.model_dump(),
            "scores": scores,
            # Per-rule adherence detail: metadata, not a Braintrust score
            # (spec §3 -- the 6-score budget is fixed; `skill_adherence`
            # itself is the only score name).
            "skill_rules": skill_adherence_detail(case, finding, record, doc),
            "usd": record.usage.cost_usd,
        }
        if case["case_id"] in failed:
            _add_earlier_attempts(row, failed[case["case_id"]])
            replace_row(results_path, row)
        else:
            append_row(results_path, row)
        saved[case["case_id"]] = row

    rows = [saved[case["case_id"]] for case in selected]
    status_counts: dict[str, int] = {}
    for row in rows:
        status = row["record"]["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    ended_at = datetime.now(UTC).isoformat()
    realized = round(sum(r["usd"] for r in rows), 6)

    summary = {
        "set": case_set,
        "arm": arm,
        "model": model,
        "index_version": index_version,
        "chunk_version": chunk_ver,
        "git_sha7": sha7,
        "harness_version": harness.version,
        "n_cases": len(rows),
        "n_resumed": n_resumed,
        "n_retried": sum("earlier_attempts" in row for row in rows),
        "n_to_retry": sum(_to_retry(row, harness) for row in rows),
        "started_at": started_at,
        "ended_at": ended_at,
        "headline": tally(selected, rows),
        "scores": summarise(rows),
        "majority_baseline": majority_baseline(selected),
        "realized_usd": realized,
        "est_usd": est_usd,
        "est_basis": est_basis,
        "status_counts": status_counts,
    }

    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")

    summary["results_path"] = to_repo_path(results_path)
    summary["summary_path"] = to_repo_path(summary_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dealpoint.eval.run")
    parser.add_argument("--set", choices=["dev", "test", "counterfactual"])
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cases", default=None, help="comma-separated case ids")
    parser.add_argument(
        "--subset", default=None, help="e.g. test_subset_v1: run exactly this frozen subset"
    )
    parser.add_argument(
        "--tranche", type=int, default=None, choices=[1, 2],
        help="with --subset: run only tranche 1 or 2",
    )
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--milestone-tag", default="m2")
    parser.add_argument(
        "--harness",
        type=int,
        default=CURRENT.version,
        choices=sorted(HARNESSES),
        help="1 repeats the settings of the runs saved up to September 2026",
    )
    parser.add_argument(
        "--start-over",
        action="store_true",
        help="set aside the rows saved by an earlier run and pay for every case again",
    )
    args = parser.parse_args(argv)

    if not args.subset and not args.set:
        parser.error("either --set or --subset is required")

    case_rows = None
    case_set = args.set or "test"
    if args.subset:
        from dealpoint.eval.subset import load_subset_cases

        case_rows = load_subset_cases(args.subset, tranche=args.tranche)
        case_set = f"{args.subset}" + (f"_tranche{args.tranche}" if args.tranche else "")

    try:
        summary = run_eval_set(
            case_set=case_set,
            arm=args.arm,
            model=args.model,
            limit=args.limit,
            cases=args.cases,
            case_rows=case_rows,
            fake=args.fake,
            out_dir=args.out_dir,
            milestone_tag=args.milestone_tag,
            start_over=args.start_over,
            harness=HARNESSES[args.harness],
        )
    except (
        QueryError,
        ResumeError,
        RunStoppedError,
        SpendCapError,
        MilestoneSpendCapError,
    ) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
