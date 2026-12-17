"""覆盖可变候选、温度分组和报告格式。Guard ragged choices, calibration and reports."""

import numpy as np
import pytest
import torch

from metiscraft import calibrate
from metiscraft.evaluate.metrics import (
    ECE_NOTE,
    binary_auc,
    evaluate,
    evaluate_methods,
    macro_f1,
    metrics_for_kind,
)
from metiscraft.evaluate.report import render_report
from metiscraft.judgments import probabilities


@pytest.mark.parametrize("kind", ["choice", "score", "multi_label", "noul"])
@pytest.mark.parametrize("temp", [0.05, 1.0, 20.0])
def test_cpu_probability_lists_match_torch_on_extremes_and_ties(kind, temp):
    scores = [-1e4, -100, -0.01, 0, 0.01, 3, 4, 4, 100, 1e4]
    for row in (scores, scores[2:-2], [-1000], [3, 3, 3]):
        values = torch.tensor(row, dtype=torch.float64) / temp
        expected = values.softmax(-1) if kind in ("choice", "score") else values.sigmoid()
        if kind == "noul":
            expected = expected[:1]
        assert probabilities(kind, row, temp) == pytest.approx(expected.tolist(), abs=1e-15)


def test_methods_share_targets_only_within_each_row():
    """候选顺序和首项标签逐题变化，跨过缓冲边界。Vary order and index zero across a flush."""
    rows = []
    for i in range(131):
        ids = ["a", "b"] if i % 2 else ["b", "a"]
        scores = [4, -4] if ids[0] == "a" else [-4, 4]
        rows.append(dict(task_id="t", kind="choice", labels="a", choice_ids=ids, scores=scores))
    models = {"raw": None, "warm": {"temperatures": {"*|choice": 2.0}}}
    priors = {("t", "choice", ("a", "b")): [0.1, 0.9], ("t", "choice", ("b", "a")): [0.9, 0.1]}
    results = evaluate_methods(iter(rows), models, priors)
    for name, calibration in models.items():
        assert results[name] == evaluate(rows, calibration)
        assert results[name]["choice"]["accuracy"] == 1.0
    assert results["prior"]["choice"]["accuracy"] == 0.0


def test_binary_auc_excludes_masked_labels_from_class_counts():
    """缺失标签不计入负例。Keep masked labels out of the negative count."""
    labels = np.ma.array([1, 0, 0], mask=[False, False, True])
    assert binary_auc(np.array([0.7, 0.2, 0.9]), labels) == 1.0


def test_f1_includes_classes_seen_on_only_one_side():
    # 类别 3 仅出现在金标，5 仅出现在预测。Labels 3 and 5 contribute zero each.
    assert macro_f1([0, 2, 2, 3], [0, 2, 5, 2]) == 0.375
    row = {"choice_ids": ["a", "b"], "labels": []}
    result = metrics_for_kind("multi_label", [row], [[0.1, 0.2]])
    assert result["exact_match"] == 1.0
    assert result["micro_f1"] == result["macro_f1"] == 0.0


def test_stream_updates_before_reading_the_next_row():
    # 上游可以复用同一行缓冲区。The producer can reuse its row buffer.
    def rows():
        row = {"kind": "noul", "task_id": "a", "labels": False, "scores": [-1]}
        yield row
        row.update(labels=True, scores=[1])
        yield row
        row.clear()

    metrics = evaluate(rows())["noul"]
    assert metrics["accuracy"] == metrics["auc"] == 1
    assert metrics["n"] == 2


def test_accumulate_across_full_and_ragged_tail_batches():
    # 前两批只有正例，最后一条带入负例。AUC must rank across all batches.
    labels = [{"labels": True, "soft": [0.8]}] * 256 + [{"labels": False, "soft": [0.2]}]
    binary = metrics_for_kind("noul", iter(labels), [[0.8]] * 256 + [[0.2]])
    assert binary["auc"] == 1 and binary["brier_soft"] == 0
    assert binary["brier"] == pytest.approx(0.04)
    assert binary["ece"] == pytest.approx(0.2)

    first = {"choice_ids": ["a", "b"], "labels": ["a"]}
    last = {"choice_ids": ["a", "b", "c"], "labels": ["b"]}
    rows = [first] * 128 + [last]
    result = metrics_for_kind("multi_label", rows, [[1, 0]] * 128 + [[1, 0, 1]])
    assert result["micro_f1"] == pytest.approx(256 / 259)
    assert result["exact_match"] == pytest.approx(128 / 129)
    assert result["brier"] == pytest.approx(3 / 259)
    assert "macro_f1" not in result


def test_ragged_multilabel_counts_each_event_once():
    rows = [
        {"choice_ids": ["a", "b"], "labels": ["a"]},
        {"choice_ids": ["c", "d", "e"], "labels": ["c", "d"]},
    ]
    result = metrics_for_kind("multi_label", rows, [[0.5, 0.1], [0.8, 0.2, 0.9]])
    assert result["exact_match"] == 0.5
    assert result["micro_f1"] == pytest.approx(2 / 3)
    assert "macro_f1" not in result
    assert result["brier"] == pytest.approx((0.25 + 0.01 + 0.04 + 0.64 + 0.81) / 5)


def test_calibration_masks_ragged_targets():
    rows = [
        {"scores": [2, -1], "target": [0.8, 0.2]},
        {"scores": torch.tensor([3]), "target": [1]},
        {"scores": [0, 0.5, 1], "target": [0, 0, 1]},
    ]
    scores, valid, targets = calibrate._stack(rows)
    assert scores.dtype == targets.dtype == torch.float64
    assert scores.tolist() == [[2, -1, 0], [3, 0, 0], [0, 0.5, 1]]
    assert valid.tolist() == [[True, True, False], [True, False, False], [True] * 3]
    assert targets.tolist() == [[0.8, 0.2, 0], [1, 0, 0], [0, 0, 1]]
    rows[0]["target"] = [0, 1, 0]
    with pytest.raises(ValueError, match="same shape"):
        calibrate._stack(rows)


def test_calibration_checks_scores_before_targets():
    """先报告无效分数，再读取缺失的目标。Report invalid scores before missing targets."""
    with pytest.raises(TypeError, match="len"):
        calibrate.mean_nll("noul", [{"scores": None}])


def test_calibration_reuses_only_identical_task_groups(monkeypatch):
    calls = []

    def fit(kind, rows):
        calls.append((kind, len(rows)))
        return float(len(rows))

    monkeypatch.setattr(calibrate, "fit_temperature", fit)
    row = {"task_id": "a", "kind": "choice", "target": [1, 0]}
    second = {**row, "task_id": "b"}
    rows = [row, row, {**second, "target": None}]
    single = calibrate.fit_calibration(rows, min_rows=2)
    assert calls == [("choice", 2)]
    assert single["temperatures"] == {"*|choice": 2.0, "a|choice": 2.0}
    both = calibrate.fit_calibration([*rows, second], min_rows=2)
    assert both["rows"] == {"*|choice": 3, "a|choice": 2}
    assert calibrate.temperature_for(both, "a", "choice") == 2.0
    assert calibrate.temperature_for(both, "b", "choice") == 3.0


def test_report_preserves_sparse_method_rows_and_undefined_notes():
    header = {"task": "demo", "base": None, "dataset": "toy"}
    results = {
        "prior": {"noul": {"n": 3, "accuracy": 1 / 3}},
        "model": {
            "noul": {"n": 3, "accuracy": 0, "auc": None, "undefined_reasons": {"auc": "one class"}},
            "choice": {"n": 2, "macro_f1": float("nan")},
        },
    }
    assert (
        render_report(header, {"dev": results})
        == f"""# MetisCraft report: demo

- dataset: toy
- {ECE_NOTE}

## dev

**choice**

| method | n | macro_f1 |
|---|---|---|
| model | 2 | - |


**noul**

| method | n | accuracy | auc |
|---|---|---|---|
| prior | 3 | 0.3333 | - |
| model | 3 | 0.0000 | - |

- model: auc: one class
"""
    )
