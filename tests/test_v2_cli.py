"""从用户命令检查增量功能。Exercise the new CLI entry points."""

import json
from types import SimpleNamespace

import pytest

from metiscraft.cli import main
from metiscraft.config import Recipe
from metiscraft.data.store import read_jsonl, write_jsonl
from metiscraft.serve.predictor import Predictor


def test_schema_matches_the_parser(capsys):
    assert main(["config", "schema"]) == 0
    assert json.loads(capsys.readouterr().out) == Recipe.model_json_schema()


@pytest.mark.parametrize("cmd", ["predict", "eval"])
@pytest.mark.parametrize("bad", ["0", "-1", "2.5", "true"])
def test_bad_batch_size_rejected_before_model_load(cmd, bad):
    with pytest.raises(SystemExit) as exc:
        main([cmd, "missing", "test", "--batch-size", bad])
    assert exc.value.code == 2


def test_eval_options_and_json(tmp_path, monkeypatch):
    def fake_eval(artifact, dataset, **kwargs):
        assert kwargs["batch_size"] == 17 and kwargs["splits"] == ["dev"]
        assert kwargs["calibration_dir"] == tmp_path
        return {}

    monkeypatch.setattr("metiscraft.pipeline.evaluate_artifact", fake_eval)
    out = tmp_path / "out.json"
    main(
        [
            "eval",
            "run",
            "test",
            "--calibration",
            str(tmp_path),
            "--batch-size",
            "17",
            "--output",
            str(out),
        ]
    )
    assert json.loads(out.read_text()) == {}


@pytest.mark.parametrize("size", [1, 3, 11])
def test_predict_custom_batches(tmp_path, monkeypatch, size):
    sizes = []

    def predict(rows, batch_size):
        assert batch_size == size
        sizes.append(len(rows))
        return rows

    def answer(row, batch_size):
        assert batch_size == size
        return row

    echo = SimpleNamespace(answer_request=answer, predict_records=predict)
    monkeypatch.setattr(Predictor, "load", lambda *a, **kw: echo)
    file = tmp_path / "mixed.jsonl"
    rows = [{"id": i} for i in range(23)]
    rows[11]["questions"] = {}
    write_jsonl(file, rows)
    main(["predict", "run", str(file), "--batch-size", str(size), "--output", str(file)])
    assert list(read_jsonl(file)) == rows
    assert sizes == [min(size, 11 - i) for i in range(0, 11, size)] * 2


def test_stream_yields_before_reading_next_batch():
    seen = []
    source = (seen.append(i) or {"id": i} for i in range(5))

    def calibrated(batch, size):
        assert size == 2
        for row in batch:
            yield (
                row,
                dict(row, task_id="t", kind="choice", choice_ids=["a"], scores=[2]),
                [1],
                None,
            )

    predictor = object.__new__(Predictor)
    predictor.meta = {}
    predictor._calibrated = calibrated
    results = predictor.iter_records(source, batch_size=2)
    assert next(results)["id"] == 0
    assert seen == [0, 1]
    assert [r["id"] for r in results] == [1, 2, 3, 4]
    assert predictor.predict_records(iter([{"id": 10}]), batch_size=2)[0]["id"] == 10


def test_report_stdout_file_and_retry(tmp_path, capsys):
    src, out = tmp_path / "dev.predictions.jsonl", tmp_path / "report.json"
    row = dict(task_id="分流", kind="choice", choice_ids=["a", "b"], labels="b", scores=[2, 1])
    write_jsonl(src, [row])
    args = ["report", str(src)]
    assert main(args) == 0
    sent = json.loads(capsys.readouterr().out)
    assert sent["groups"][0]["confusions"] == [dict(gold="b", predicted="a", count=1)]
    with pytest.raises(ValueError, match="differ"):
        main([*args, "--output", str(src)])
    assert list(read_jsonl(src)) == [row]
    assert main([*args, "--output", str(out)]) == 0
    write_jsonl(src, [row, {"id": "unlabeled"}])
    with pytest.raises(ValueError):
        main([*args, "--output", str(out)])
    assert json.loads(out.read_text()) == sent
