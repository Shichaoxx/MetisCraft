"""检查软标签统计口径与冻结模型产物。Soft targets and frozen-run provenance."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from metiscraft import pipeline, trace
from metiscraft.config import Recipe, canonical_sha256
from metiscraft.data.store import DatasetVersion, sha256_file, write_sha256sums
from metiscraft.evaluate.metrics import metrics_for_kind, prior_probabilities
from tests.modeling.tiny import tiny_tokenizer


def test_shallow_module_path_has_no_checkout():
    assert trace.checkout_of(Path("/metiscraft/trace.py")) is None


def test_prior_keeps_input_arrays_and_option_order():
    target = np.array([0.25, 0.75])
    row = {"task_id": "t", "kind": "choice", "choice_ids": ["x", "y"], "target": target}
    rows = [row, {**row, "target": [0.75, 0.25]}, {**row, "choice_ids": ["y", "x"]}]
    assert prior_probabilities(iter(rows)) == {
        ("t", "choice", ("x", "y")): [0.5, 0.5],
        ("t", "choice", ("y", "x")): [0.25, 0.75],
    }
    assert target.tolist() == [0.25, 0.75]


@pytest.mark.parametrize("kind", ["choice", "score", "multi_label"])
def test_ragged_soft_targets_keep_question_and_event_denominators(kind):
    targets = [[0.2, 0.8], [0.3, 0.6, 0.1]]
    probs = [[0.5, 0.5], [0.5, 0.25, 0.25]]
    rows = [{"soft": t, "has_hard_label": False} for t in targets]
    result = metrics_for_kind(kind, rows, probs)
    categorical = kind != "multi_label"
    terms = [(y, p) for t, q in zip(targets, probs, strict=True) for y, p in zip(t, q, strict=True)]
    count = len(rows) if categorical else len(terms)
    loss = sum(-y * math.log(p) for y, p in terms)
    if not categorical:
        loss -= sum((1 - y) * math.log(1 - p) for y, p in terms)
    assert result["nll_soft"] == pytest.approx(loss / count)
    assert result["brier_soft"] == pytest.approx(sum((p - y) ** 2 for y, p in terms) / count)
    # 总长度相同也必须逐题对齐。Equal total length must not hide a row mismatch.
    with pytest.raises(ValueError, match="same shape"):
        metrics_for_kind(kind, rows, probs[::-1])


def test_frozen_run_keeps_both_recipe_hashes_and_sealed_metadata(tmp_path, monkeypatch):
    class Constant(torch.nn.Module):
        backbone = torch.nn.Identity()
        head = None

        def forward(self, batch):
            return torch.zeros((len(batch["input_ids"]), 1))

    def forbidden(*args, **kwargs):
        pytest.fail("a parameter-free model should never enter the training loop")

    monkeypatch.setattr(pipeline, "train_loop", forbidden)
    monkeypatch.setattr(pipeline, "init_distributed", lambda: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(pipeline, "git_info", lambda: ({"commit": "abc"}, ""))
    monkeypatch.setattr(pipeline, "env_info", dict)
    monkeypatch.chdir(tmp_path)
    dv = DatasetVersion(tmp_path / "data" / "toy" / "v1")
    rows = {
        role: [
            {
                "id": role,
                "task_id": "t",
                "input": {"query": role},
                "question": {"type": "noul"},
                "supervision": {"kind": "noul", "labels": True},
            }
        ]
        for role in ("train", "dev")
    }
    dv.write_splits(rows, {role: "test" for role in rows}, {}, terms=["research_only"])
    write_sha256sums(dv.root)
    recipe = Recipe.model_validate(
        {
            "task": "test",
            "data": {"dataset": "toy"},
            "model": {"base": "demo", "finetune": {"kind": "frozen"}},
            "readout": {"kind": "answer_token"},
            "calibrate": {"method": "none"},
            "paths": {"data_root": "data", "runs_root": "runs", "models_root": "models"},
        }
    )
    run = pipeline.run_recipe(recipe, model_factory=lambda *_: (Constant(), tiny_tokenizer(), {}))
    meta = trace.read_artifact_meta(run / "artifact")
    assert meta["train"] == {"steps": 0}
    assert meta["commercial_use"] is False
    assert meta["dataset"]["terms"] == ["research_only"]
    assert meta["recipe_sha256"] == recipe.sha256() != meta["resolved_config_sha256"]
    report = (run / "report.md").read_text()
    for stem, field in (("config.raw", "recipe_sha256"), ("config", "resolved_config_sha256")):
        sha = canonical_sha256(yaml.safe_load((run / f"{stem}.yaml").read_text()))
        assert meta[field] == sha == (run / f"{stem}.sha256").read_text().strip()
        assert f"- {field}: {sha}" in report
    assert json.loads((run / "data.json").read_text())["manifests"] == {
        p.name: sha256_file(p) for p in dv.manifests_dir.glob("*.json")
    }
    metrics = json.loads((run / "eval" / "metrics.json").read_text())
    assert metrics["dev"]["model"]["noul"]["brier"] == 0.25
    assert metrics["dev"]["prior"]["noul"]["brier"] < 1e-12
