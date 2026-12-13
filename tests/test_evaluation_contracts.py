"""覆盖可变候选、温度分组和报告格式。Guard ragged choices, calibration and reports."""

import pytest
import torch

from metiscraft import calibrate
from metiscraft.evaluate.metrics import ECE_NOTE, macro_f1, metrics_for_kind
from metiscraft.evaluate.report import render_report


def test_f1_includes_classes_seen_on_only_one_side():
    # 类别 3 仅出现在金标，5 仅出现在预测。Labels 3 and 5 contribute zero each.
    assert macro_f1([0, 2, 2, 3], [0, 2, 5, 2]) == 0.375
    row = {"choice_ids": ["a", "b"], "labels": []}
    result = metrics_for_kind("multi_label", [row], [[0.1, 0.2]])
    assert result["exact_match"] == 1.0
    assert result["micro_f1"] == result["macro_f1"] == 0.0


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
