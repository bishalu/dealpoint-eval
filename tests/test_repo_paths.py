"""Stored paths are relative to the repository, so saved runs load on any machine."""

from __future__ import annotations

import json

import pytest

from dealpoint import config
from dealpoint.config import (
    FOUR_ARM_MANIFEST_V1_PATH,
    JUDGED_SUBSET_PATH,
    PARETO_MANIFEST_PATH,
    REPO_ROOT,
    from_repo_path,
    to_repo_path,
)
from dealpoint.eval.four_arm_sweep import MANIFEST_PATH
from dealpoint.eval.report import load_rows_from_manifest


def test_a_run_saved_on_another_machine_loads_here(tmp_path, monkeypatch):
    row = {"case_id": "contract_0__q01"}

    # Save a run in one checkout.
    theirs = tmp_path / "theirs"
    results = theirs / "data" / "results" / "run.jsonl"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", theirs)
    entry = {"model": "m", "arm": "A", "results_path": to_repo_path(results)}
    manifest = theirs / "manifest.json"
    manifest.write_text(json.dumps([entry]), encoding="utf-8")

    # Move it to another checkout and load it from an unrelated folder.
    ours = theirs.rename(tmp_path / "ours")
    monkeypatch.setattr(config, "REPO_ROOT", ours)
    monkeypatch.chdir(tmp_path)

    assert entry["results_path"] == "data/results/run.jsonl"
    assert load_rows_from_manifest(ours / "manifest.json") == {("m", "A"): [row]}


def test_a_path_outside_the_repository_stays_absolute(tmp_path):
    outside = tmp_path / "run.jsonl"
    assert from_repo_path(to_repo_path(outside)) == outside.resolve()


@pytest.mark.parametrize(
    "path",
    [MANIFEST_PATH, FOUR_ARM_MANIFEST_V1_PATH, PARETO_MANIFEST_PATH, JUDGED_SUBSET_PATH],
    ids=lambda path: path.name,
)
def test_every_committed_run_is_listed_by_relative_path(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload["variants"] if isinstance(payload, dict) else payload
    stored = [e["results_path"] for e in entries if e.get("results_path")]
    assert stored
    for results_path in stored:
        assert results_path.startswith("data/results/")
        assert (REPO_ROOT / results_path).is_file()
