import hashlib
import importlib
from pathlib import Path

import numpy as np
import pytest

from metiscraft.data.prepare import prepare_dataset
from metiscraft.data.store import IntegrityError, sha256_file
from tests.data.fixtures import fake_fetcher


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "recipes" / "banking77"))
    return importlib.import_module("run_baselines")


def test_baseline_split_roles_and_label_order(runner, tmp_path, monkeypatch):
    dv = prepare_dataset("banking77", tmp_path, fetcher=fake_fetcher)
    splits = {role: dv.load(role) for role in runner.SPLIT_SIZES}
    class_ids = [opt["id"] for opt in splits["train"][0]["question"]["options"]]
    monkeypatch.setattr(runner, "CLASS_COUNT", len(class_ids))
    monkeypatch.setattr(runner, "SPLIT_SIZES", {role: len(rows) for role, rows in splits.items()})

    def fit(method, texts, labels, class_count, **kwargs):
        assert method == "tfidf" and class_count == len(class_ids)
        assert texts == [r["input"]["context"]["state"] for r in splits["train"]]
        assert labels == [class_ids.index(r["supervision"]["labels"]) for r in splits["train"]]
        return lambda texts: np.tile([0.0, -2.0, 1.0], (len(texts), 1)), {}

    def calibrate(rows):
        assert [r["id"] for r in rows] == [r["id"] for r in splits["calib"]]
        for row in rows:
            assert row["choice_ids"] == class_ids
            assert row["target"][class_ids.index(row["labels"])] == 1
            assert sum(row["target"]) == 1
        return {"temperatures": {"banking77|choice": 2.0}}

    monkeypatch.setattr(runner, "fit_model", fit)
    monkeypatch.setattr(runner, "fit_calibration", calibrate)
    result = runner.run("tfidf", tmp_path, None, "cpu", 42)
    dedup = result["dataset"]["calibration_deduplication"]
    assert dedup["rows_after"] == len(splits["calib"])
    assert dedup["checked_against"] == ["dev", "test"]
    for role in ("dev", "test"):
        rows = splits[role]
        expected = np.mean([r["supervision"]["labels"] == class_ids[2] for r in rows])
        for metrics in result["metrics"][role].values():
            assert metrics["choice"]["accuracy"] == pytest.approx(expected)
            assert metrics["choice"]["n"] == len(rows)
        paired = result["predictions"][role]
        assert [(r["id"], r["gold"]) for r in paired] == [
            (r["id"], r["supervision"]["labels"]) for r in rows
        ]
        for row in paired:
            assert row["prediction"] == class_ids[2]
            assert row["confidence"] == pytest.approx(np.exp(0.5) / np.exp([0, -1, 0.5]).sum())
        identity = result["dataset"]["splits"][role]
        assert identity["sha256"] == sha256_file(dv.split_path(role))
        assert (
            identity["ordered_ids_sha256"]
            == hashlib.sha256("".join(row["id"] + "\n" for row in rows).encode()).hexdigest()
        )

    with dv.split_path("test").open("a") as out:
        out.write("\n")
    with pytest.raises(IntegrityError, match="changed"):
        runner.run("tfidf", tmp_path, None, "cpu", 42)


def test_scores_keep_declared_non_alphabetical_class_order(runner):
    items = [runner.Example("row", "message", 1)]
    ids = ["z", "a", "m"]
    (row,) = runner.score_rows(items, np.array([[2.5, 8, 1.25]]), ids)
    assert row["choice_ids"] == ids
    assert row["labels"] == "a" and row["target"] == [0, 1, 0]
    assert row["scores"] == [2.5, 8, 1.25]
    for invalid in (np.array([[2, 8]]), np.array([[2, np.nan, 1]])):
        with pytest.raises(ValueError, match="finite logit"):
            runner.score_rows(items, invalid, ids)
