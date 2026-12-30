"""The committed runs, scored again from their saved rows, and the reports built from them."""

from __future__ import annotations

import json
import shutil

import pytest

from dealpoint import config
from dealpoint.config import (
    EARLIER_RESULTS_PATH,
    FOUR_ARM_JSON_PATH,
    FOUR_ARM_MD_PATH,
    PARETO_JSON_PATH,
    PARETO_MD_PATH,
    PARETO_SVG_PATH,
    RESULTS_DIR,
)
from dealpoint.eval import pareto_report, report
from dealpoint.eval.four_arm_sweep import MANIFEST_PATH, load_manifest
from dealpoint.eval.results_file import ResultsFileError

GLM = "z-ai/glm-5.3-flash"
HAIKU = "anthropic/claude-haiku-4.5"


@pytest.fixture(scope="module")
def versions() -> dict:
    scores = report.build_scoreboard(report.load_legs(MANIFEST_PATH))["scores"]
    return {(s["model"], s["version"]): s for s in scores}


@pytest.mark.parametrize(
    ("model", "version", "n", "old_rule", "new_rule"),
    [
        (GLM, "A", 24, 13, 13),
        (GLM, "B", 24, 10, 9),
        (GLM, "C", 24, 14, 12),
        (GLM, "D", 24, 11, 11),
        (HAIKU, "A", 12, 5, 5),
        (HAIKU, "D", 12, 5, 5),
    ],
)
def test_versions_recompute(versions, model, version, n, old_rule, new_rule):
    score = versions[model, version]
    assert score["n_answerable"] == n
    assert score["grounded_accuracy_scored_only"]["correct"] == old_rule
    assert score["correct"] == new_rule


def _generate_four_arm(folder):
    outputs = [folder / name for name in ("r.json", "r.md", "page.md")]
    shutil.copy(EARLIER_RESULTS_PATH, outputs[2])
    report.generate_report(out_json=outputs[0], out_md=outputs[1], page_path=outputs[2])
    return outputs, [FOUR_ARM_JSON_PATH, FOUR_ARM_MD_PATH, EARLIER_RESULTS_PATH]


def _generate_pareto(folder):
    outputs = [folder / name for name in ("p.json", "p.md", "p.svg", "page.md")]
    shutil.copy(EARLIER_RESULTS_PATH, outputs[3])
    pareto_report.generate_report(*outputs[:3], page_path=outputs[3])
    return outputs, [PARETO_JSON_PATH, PARETO_MD_PATH, PARETO_SVG_PATH, EARLIER_RESULTS_PATH]


@pytest.mark.parametrize("generate", [_generate_four_arm, _generate_pareto])
def test_reports_rebuild_byte_for_byte_from_any_folder(generate, tmp_path, monkeypatch):
    committed = None
    for folder in (tmp_path / "one", tmp_path / "two"):
        folder.mkdir()
        monkeypatch.chdir(folder)
        outputs, committed = generate(folder)
        for made, expected in zip(outputs, committed, strict=True):
            assert made.read_bytes() == expected.read_bytes(), expected.name


def test_the_models_recompute():
    scoreboard = json.loads(PARETO_JSON_PATH.read_text(encoding="utf-8"))["scoreboard"]
    correct = {s["model"]: (s["correct"], s["n_answerable"]) for s in scoreboard["scores"]}
    assert correct == {
        GLM: (11, 24),
        HAIKU: (5, 12),
        "deepseek/deepseek-v4-flash": (8, 24),
        "qwen/qwen3.7-flash": (6, 24),
        "google/gemini-3.1-flash-lite": (12, 24),
    }
    assert [s["n_answerable"] for s in scoreboard["shared"]] == [12] * 5


@pytest.mark.parametrize("damage", ["missing", "empty"])
def test_a_missing_or_empty_results_file_fails_the_report(damage, tmp_path, monkeypatch):
    broken = tmp_path / load_manifest(MANIFEST_PATH)[1]["results_path"]
    shutil.copytree(RESULTS_DIR, broken.parent)
    if damage == "missing":
        broken.unlink()
    else:
        broken.write_text("")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)

    outputs = [tmp_path / name for name in ("r.json", "r.md", "page.md")]
    with pytest.raises(ResultsFileError, match=f"results file is {damage}: .*{broken.name}"):
        report.generate_report(MANIFEST_PATH, outputs[0], outputs[1], page_path=outputs[2])
    assert not any(path.exists() for path in outputs)


def test_a_missing_manifest_fails_the_report(tmp_path):
    with pytest.raises(ResultsFileError, match="manifest"):
        report.generate_report(tmp_path / "none.json", tmp_path / "r.json", tmp_path / "r.md")
