"""用公开指标定义交叉检查保存的预测。Cross-check saved predictions with scikit-learn."""

import json

import numpy as np
import pytest
from sklearn.metrics import classification_report as reference
from sklearn.metrics import confusion_matrix

from metiscraft.evaluate.metrics import classification_report, metrics_for_kind


def row(kind, ids, labels, scores, **extra):
    return {
        "task_id": "routing",
        "kind": kind,
        "choice_ids": ids,
        "labels": labels,
        "scores": scores,
        **extra,
    }


def test_permuted_options_preserve_ids_and_tie_breaking():
    ids = ["security", "billing", "unused", "__null__"]
    preds = [
        row("choice", ids, "billing", [1, 1, 0, 0]),
        row("choice", ids, "billing", [3, 2, 1, 0]),
        row("choice", ids[::-1], "security", [0, 1, 2, 3]),
        row("choice", ids, None, [0, 2, 0, 1], has_hard_label=True),
        row("choice", ids, None, [0, 0, 0, 0], soft=[0.25] * 4),
        row("choice", ids, None, [0, 0, 0, 0], soft=[0.25] * 4, has_hard_label=False),
    ]
    result = classification_report(iter(preds))
    json.dumps(result, allow_nan=False)
    assert result["n"] == 6 and result["n_hard"] == 4
    (group,) = result["groups"]
    assert group["task_id"] == "routing" and group["n_hard"] == 4
    gold = ["billing", "billing", "security", "__null__"]
    predicted = ["security", "security", "security", "billing"]
    expected = reference(gold, predicted, output_dict=True, zero_division=0)
    assert group["macro_f1"] == pytest.approx(expected["macro avg"]["f1-score"])
    assert group["weighted_f1"] == pytest.approx(expected["weighted avg"]["f1-score"])
    for label in set(gold + predicted):
        actual, ref = group["per_class"][label], expected[label]
        for key in ("precision", "recall", "support"):
            assert actual[key] == pytest.approx(ref[key])
        assert actual["predicted"] == predicted.count(label)
        assert actual["f1"] == pytest.approx(ref["f1-score"])
    assert group["per_class"]["unused"]["f1"] == 0
    matrix = confusion_matrix(gold, predicted, labels=ids)
    assert group["confusions"] == [
        {"gold": "billing", "predicted": "security", "count": int(matrix[1, 0])},
        {"gold": "__null__", "predicted": "billing", "count": int(matrix[3, 1])},
    ]


def test_separate_tasks_different_candidate_sets_and_ordered_levels():
    ids = ["a", "b"]
    first = row("choice", ids, "b", [1, 0])
    groups = classification_report(
        [
            first,
            {**first, "task_id": "other"},
            {**first, "choice_ids": ["c", "b"]},
            row("score", ids, 1, [1, 0]),
            row("score", ids[::-1], 1, [1, 0]),
            row("noul", [], False, [0.0]),
        ]
    )["groups"]
    assert len(groups) == 6
    assert [g["confusions"][0]["gold"] for g in groups] == ["b", "b", "b", "b", "a", "false"]
    assert groups[3]["choice_ids"] == ids and groups[4]["choice_ids"] == ids[::-1]
    assert groups[-1]["per_class"]["true"]["predicted"] == 1


def test_multilabel_report_uses_all_columns_without_pairing_errors():
    ids = ["happy", "sad", "afraid", "surprised"]
    rows = [
        row("multi_label", ids, ["happy", "afraid"], [0, -1, -1, -1]),
        row("multi_label", ids[::-1], ["happy"], [-1, -1, 1, 1]),
    ]
    (group,) = classification_report(rows)["groups"]
    expected = reference(
        np.array([[1, 0, 1, 0], [1, 0, 0, 0]]),
        np.array([[1, 0, 0, 0], [1, 1, 0, 0]]),
        target_names=ids,
        output_dict=True,
        zero_division=0,
    )
    assert group["confusions"] == []
    assert group["macro_f1"] == pytest.approx(expected["macro avg"]["f1-score"])
    assert group["weighted_f1"] == pytest.approx(expected["weighted avg"]["f1-score"])
    assert group["per_class"]["happy"]["f1"] == 1
    assert group["per_class"]["sad"]["predicted"] == 1
    assert group["per_class"]["afraid"]["support"] == 1


def test_no_observed_hard_labels_and_empty_multilabel():
    assert classification_report(iter([])) == {"n": 0, "n_hard": 0, "groups": []}
    soft = row("noul", [], None, [0.1], soft=[0.8])
    assert classification_report([soft]) == {"n": 1, "n_hard": 0, "groups": []}
    empty = row("multi_label", ["a", "b"], [], [-0.1, -0.3])
    (group,) = classification_report([empty])["groups"]
    assert group["weighted_f1"] == group["macro_f1"] == 0


@pytest.mark.parametrize(
    "invalid",
    [
        {"raw_scores": [1, 2]},
        row("choice", ["a", "b"], "a", [0.1]),
        row("choice", ["a", "a"], "a", [1, 2]),
        row("choice", ["a", "b"], "c", [1, 2]),
        row("noul", [], True, [float("nan")]),
        row("noul", [], True, [False]),
        row("noul", [], True, None),
        row("choice", [1, "1"], "1", [1, 2]),
        row("choice", None, "a", [1, 2]),
        row("choice", ["a", "b"], "a", [1, 2], has_hard_label="false"),
        row("multi_label", ["a", "b"], [["a"]], [1, 2]),
        row("noul", [], 1, [0.2]),
        row("score", ["a", "b"], -1, [1, 2]),
        row("multi_label", ["a", "b"], ["c"], [1, 2]),
    ],
)
def test_invalid_predictions_rejected(invalid):
    with pytest.raises(ValueError):
        classification_report([invalid])


def test_ragged_categorical_errors_are_normalized_per_question():
    rows = [
        row("choice", ["a", "b"], "b", [1, 2]),
        row("choice", ["c", "d", "e"], "e", [1, 2, 3]),
    ]
    probs = [[0.1, 0.9], [0.2, 0.5, 0.3]]
    result = metrics_for_kind("choice", rows, probs)
    assert result["nll"] == pytest.approx(-np.log([0.9, 0.3]).mean())
    assert result["brier"] == pytest.approx((0.01 + 0.01 + 0.04 + 0.25 + 0.49) / 2)
    assert result["accuracy"] == 0.5
    assert "macro_f1" not in result
    with pytest.raises(ValueError, match="same shape"):
        metrics_for_kind("choice", rows, probs[::-1])


@pytest.mark.parametrize("kind,labels", [("score", [np.int64(1), 0]), ("choice", ["high", "low"])])
def test_metrics_accept_mixed_sequence_types(kind, labels):
    rows = [
        row(kind, np.array(["low", "high"]), labels[0], [0.35, 0.65]),
        row(kind, ("low", "high"), labels[1], [0.7, 0.3]),
    ]
    result = metrics_for_kind(kind, rows, [r["scores"] for r in rows])
    assert result["accuracy"] == result["macro_f1"] == 1


def test_artifact_evaluation_streams_capped_rows_with_shared_offsets(tmp_path, monkeypatch):
    import torch

    from metiscraft.config import ReadoutConfig
    from metiscraft.data.store import DatasetVersion, write_sha256sums
    from metiscraft.pipeline import evaluate_artifact
    from metiscraft.serve.predictor import Predictor
    from tests.modeling.tiny import tiny_tokenizer

    sizes = []

    class Fixed(torch.nn.Module):
        readout = ReadoutConfig(kind="candidate_scalar")

        def forward(self, batch):
            size = len(batch["input_ids"])
            sizes.append(size)
            return torch.zeros((size, 1))

    dv = DatasetVersion(tmp_path / "toy" / "v1")
    rows = [
        {
            "id": str(i),
            "task_id": "topics",
            "input": {"query": "demo"},
            "question": {"type": "multi_label"},
            "candidates": [{"id": "topic"}],
            "supervision": {"kind": "multi_label", "labels": []},
        }
        for i in range(5)
    ]
    dv.write_splits({"dev": rows}, {"dev": "toy"}, {})
    write_sha256sums(dv.root)
    monkeypatch.setenv("METISCRAFT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(DatasetVersion, "load", lambda *_: pytest.fail("eager split load"))
    predictor = Predictor(
        Fixed(),
        tiny_tokenizer(),
        {"model": {"max_length": 96}, "train": {"pos_weight": 3.0}},
        {"temperatures": {"*|multi_label": 2.0}},
        torch.device("cpu"),
    )
    monkeypatch.setattr(Predictor, "load", lambda *a, **k: predictor)
    metrics = evaluate_artifact(tmp_path, "toy", batch_size=2, max_eval=3)["dev"]
    assert sizes == [2, 1]
    raw = metrics["model"]["multi_label"]
    assert raw["n"] == 3 and raw["exact_match"] == 1.0
    assert raw["brier"] == pytest.approx(0.25**2)
    assert metrics["model + temperature"]["multi_label"]["brier"] > raw["brier"]

    # 同一份预测交给逐类报告，无需再次前向。Consume the export without rescoring.
    from metiscraft.cli import main
    from metiscraft.data.store import read_jsonl

    out = tmp_path / "exports" / "eval"
    args = ["eval", str(tmp_path), "toy", "--batch-size", "2", "--max-eval", "3"]
    with pytest.raises(ValueError, match="outside sealed"):
        main([*args, "--output-dir", str(dv.root / "out")])
    dv.verify()
    args.extend(["--output-dir", str(out)])
    with pytest.raises(FileNotFoundError, match="test"):
        main([*args, "--split", "dev", "test"])
    assert not out.exists() and not list(out.parent.iterdir())
    with pytest.raises(ValueError, match="unknown split"):
        main([*args, "--split", "../escape"])
    assert not out.exists() and not list(out.parent.iterdir())
    sizes.clear()
    assert main(args) == 0
    assert json.loads((out / "metrics.json").read_text()) == {"dev": metrics}
    predictions = out / "dev.predictions.jsonl"
    saved = list(read_jsonl(predictions))
    assert [r["id"] for r in saved] == ["0", "1", "2"]
    assert all("input" not in r and r["labels"] == [] for r in saved)
    assert saved[0]["scores"][0] == pytest.approx(-np.log(3))
    report = tmp_path / "classes.json"
    assert main(["report", str(predictions), "--output", str(report)]) == 0
    assert json.loads(report.read_text()) == classification_report(saved)
    with pytest.raises(FileExistsError):
        main(args)
    assert list(read_jsonl(predictions)) == saved
    assert sizes == [2, 1]

    # 提前结束迭代也不能改变模型与梯度模式。Early exit must restore both modes.
    predictor.model.train()
    with torch.enable_grad():
        stream = predictor._scores(iter(rows), 2)
        assert next(stream)["id"] == "0" and sizes[-1] == 2
        assert predictor.model.training and torch.is_grad_enabled()
        stream.close()
