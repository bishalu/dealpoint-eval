"""The five-version run: its own order and files, and a test stage that needs the freeze."""

from __future__ import annotations

import json

import pytest

from dealpoint.config import ARM_ORDER, ARMS, FIVE_ARM_ORDER
from dealpoint.eval import five_arm_sweep as sweep
from dealpoint.eval.four_arm_sweep import MANIFEST_PATH
from dealpoint.eval.spend import SWEEP_DEFS, estimate


@pytest.fixture
def settings(monkeypatch):
    values = {"git_sha7": "aaaaaaa", "code_version": "one", "harness_version": 2}
    monkeypatch.setattr(sweep, "frozen_settings", lambda: dict(values))
    return values


def test_the_finished_comparison_keeps_its_own_order_and_files():
    assert (*ARM_ORDER, "E") == FIVE_ARM_ORDER == tuple(ARMS)
    assert sweep.FIVE_ARM_MANIFEST_PATH != MANIFEST_PATH
    for leg in SWEEP_DEFS["four_arm"]["legs"]:
        assert "E" not in leg["arms"]


def test_each_stage_is_priced_for_every_version():
    dev, test = estimate("five_arm_dev"), estimate("five_arm_test")
    assert dev["cases"] == 5 * 58
    assert test["cases"] == 5 * (167 + 30)


def test_the_test_cases_wait_for_the_freeze(tmp_path, settings):
    path = tmp_path / "freeze.json"
    with pytest.raises(sweep.NotFrozenError, match="freeze"):
        sweep.require_freeze(path)
    sweep.freeze(path)
    settings["git_sha7"] = "bbbbbbb"  # the commit that adds the freeze file
    sweep.require_freeze(path)
    settings["code_version"] = "two"
    with pytest.raises(sweep.NotFrozenError, match="code_version"):
        sweep.require_freeze(path)
    with pytest.raises(sweep.NotFrozenError, match="exists"):
        sweep.freeze(path)


def test_the_freeze_names_everything_that_decides_a_result(monkeypatch):
    monkeypatch.setattr(sweep, "index_version", lambda: "index")
    frozen = sweep.frozen_settings()
    assert frozen["arms"] == {arm: ARMS[arm] for arm in FIVE_ARM_ORDER}
    assert {
        "model", "harness_version", "index_version", "chunk_version",
        "prompt_version", "code_version", "dependencies", "git_sha7",
    } <= set(frozen)


def test_a_paid_test_run_stops_before_any_case_without_a_freeze(monkeypatch, tmp_path, settings):
    monkeypatch.setattr(sweep, "FIVE_ARM_FREEZE_PATH", tmp_path / "none.json")
    monkeypatch.setattr(sweep, "require_freeze", lambda: _raise(sweep.NotFrozenError("no freeze")))
    monkeypatch.setattr(sweep, "run_eval_set", lambda **_: _raise(AssertionError("a case ran")))
    assert sweep.main(["test"]) == 1


def _raise(error: Exception):
    raise error


def test_every_version_runs_the_same_cases_into_its_own_manifest(monkeypatch, tmp_path):
    ran = []

    def run(**options):
        ran.append((options["arm"], [case["case_id"] for case in options["case_rows"]]))
        keys = ("arm", "model", "n_cases", "n_to_retry", "harness_version", "index_version")
        keys += ("git_sha7", "est_usd", "realized_usd", "results_path", "summary_path")
        return {**dict.fromkeys(keys, 0), "arm": options["arm"], "results_path": options["arm"]}

    monkeypatch.setattr(sweep, "run_eval_set", run)
    monkeypatch.setattr(sweep, "load_case_set", _cases)
    assert sweep.main(["test", "--fake", "--out-dir", str(tmp_path)]) == 0
    assert ran == [(arm, ["t1", "r1"]) for arm in "ABCDE"]
    manifest = json.loads((tmp_path / "five_arm_manifest.json").read_text())
    assert [entry["arm"] for entry in manifest] == list("ABCDE")


def _cases(name: str) -> list[dict]:
    if name == "test":
        return [{"case_id": "t1"}]
    return [{"case_id": "r1", "kind": "redacted"}, {"case_id": "o1", "kind": "out_of_scope"}]


def test_a_dry_run_cannot_write_into_the_repository():
    with pytest.raises(SystemExit):
        sweep.main(["dev", "--fake"])
