"""Runs the comparison of five versions, in the order that docs/next-run.md sets.

`python -m dealpoint.eval.five_arm_sweep dev|freeze|test [--fake --out-dir DIR]`

- `dev`: every version on the 58 development cases. May be repeated while tuning.
- `freeze`: writes down the code, prompts, settings and index that the test run must use.
- `test`: every version on the 167 test cases and the 30 redacted ones. Refuses to start,
  or to resume, if anything differs from the freeze.

The finished comparison of four versions has its own manifest and is never touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dealpoint.agent.harness import CURRENT
from dealpoint.config import (
    ARMS,
    FIVE_ARM_FREEZE_PATH,
    FIVE_ARM_MANIFEST_PATH,
    FIVE_ARM_ORDER,
    REPO_ROOT,
    WORKHORSE_MODEL,
)
from dealpoint.corpus.chunks import chunk_version
from dealpoint.corpus.retrievers import index_version
from dealpoint.eval.cases import load_case_set
from dealpoint.eval.four_arm_sweep import append_manifest
from dealpoint.eval.results_file import ResumeError, current_settings, digest
from dealpoint.eval.run import MilestoneSpendCapError, RunStoppedError, run_eval_set
from dealpoint.eval.spend import SpendCapError, assert_within_cap, estimate

MODEL = WORKHORSE_MODEL
TAG = "five_arm"


class NotFrozenError(RuntimeError):
    """The test run was asked for without a freeze, or with something changed since."""


def stage_cases(stage: str) -> list[dict]:
    if stage == "dev":
        return load_case_set("dev")
    redacted = [case for case in load_case_set("counterfactual") if case["kind"] == "redacted"]
    return [*load_case_set("test"), *redacted]


def frozen_settings() -> dict:
    """Everything that decides a result, apart from the version, which `arms` lists."""
    settings = current_settings("all", MODEL, index_version(), chunk_version(), CURRENT.version)
    del settings["arm"]
    settings["dependencies"] = digest([REPO_ROOT / "uv.lock"])
    return {**settings, "arms": {arm: ARMS[arm] for arm in FIVE_ARM_ORDER}}


def freeze(path: Path = FIVE_ARM_FREEZE_PATH) -> dict:
    if path.exists():
        raise NotFrozenError(f"{path} exists. A second freeze needs the owner to remove it.")
    settings = frozen_settings()
    path.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return settings


def require_freeze(path: Path = FIVE_ARM_FREEZE_PATH) -> None:
    """The commit may differ, because the freeze file itself is committed afterwards.

    `code_version` covers every Python file, prompt and case file.
    """
    if not path.exists():
        raise NotFrozenError("the test cases are run once, after `just five-versions freeze`")
    frozen, now = json.loads(path.read_text(encoding="utf-8")), frozen_settings()
    changed = [key for key in now if key != "git_sha7" and now[key] != frozen.get(key)]
    if changed:
        raise NotFrozenError(f"changed since the freeze: {', '.join(changed)}")


def run_stage(
    stage: str,
    *,
    fake: bool = False,
    out_dir: Path | None = None,
    manifest_path: Path = FIVE_ARM_MANIFEST_PATH,
    limit: int | None = None,
) -> list[dict]:
    """Run every version, and list each finished run in the manifest."""
    if stage == "test" and not fake:
        require_freeze()
    if not fake:
        assert_within_cap(estimate(f"five_arm_{stage}")["est_usd"])
    entries = []
    for arm in FIVE_ARM_ORDER:
        summary = run_eval_set(
            case_set=f"five_arm_{stage}",
            arm=arm,
            model=MODEL,
            case_rows=stage_cases(stage),
            limit=limit,
            fake=fake,
            out_dir=out_dir,
            milestone_tag=TAG,
        )
        kept = ("arm", "model", "n_cases", "n_to_retry", "harness_version", "index_version")
        kept += ("git_sha7", "est_usd", "realized_usd", "results_path", "summary_path")
        entry = {"stage": stage, **{key: summary[key] for key in kept}}
        append_manifest(entry, manifest_path)
        entries.append(entry)
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dealpoint.eval.five_arm_sweep")
    parser.add_argument("stage", choices=["dev", "freeze", "test"])
    parser.add_argument("--fake", action="store_true", help="free dry run; needs --out-dir")
    parser.add_argument("--out-dir", type=Path, help="where a dry run writes")
    parser.add_argument("--limit", type=int, help="with --fake: cases per version")
    args = parser.parse_args(argv)
    if args.fake != (args.out_dir is not None):
        parser.error("--fake and --out-dir go together, so that a dry run saves nothing here")
    if args.limit is not None and not args.fake:
        parser.error("--limit is only for a dry run")

    try:
        if args.stage == "freeze":
            result: object = freeze()
        elif args.fake:
            manifest = args.out_dir / FIVE_ARM_MANIFEST_PATH.name
            result = run_stage(
                args.stage,
                fake=True,
                out_dir=args.out_dir,
                manifest_path=manifest,
                limit=args.limit,
            )
        else:
            result = run_stage(args.stage)
    except (
        NotFrozenError,
        ResumeError,
        RunStoppedError,
        SpendCapError,
        MilestoneSpendCapError,
    ) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
