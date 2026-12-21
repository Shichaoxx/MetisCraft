"""从用户命令检查增量功能。Exercise the new CLI entry points."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from metiscraft.cli import build_parser, main
from metiscraft.config import Recipe
from metiscraft.data.store import read_jsonl, write_jsonl
from metiscraft.serve.predictor import Predictor


def test_schema_matches_the_parser(capsys):
    assert main(["config", "schema"]) == 0
    assert json.loads(capsys.readouterr().out) == Recipe.model_json_schema()


def test_flag_types_and_defaults_are_scoped_to_the_command():
    """同名参数在各自命令中保留原类型和默认值。Keep per-command types and defaults."""
    parse = build_parser().parse_args
    run = parse(["eval", "artifact", "toy", "--output", "metrics.json", "--batch-size", "3"])
    show = parse(["data", "show", "toy", "-n", "4"])
    assert (run.split, run.batch_size, run.output) == (["dev"], 3, Path("metrics.json"))
    assert (show.split, show.n) == ("dev", 4)
    assert parse(["serve", "artifact"]).port == 8000
    assert parse(["predict", "artifact", "rows.jsonl"]).batch_size is None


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


def test_eval_output_modes_are_exclusive():
    with pytest.raises(SystemExit) as exc:
        main(["eval", "missing", "test", "--output", "a.json", "--output-dir", "b"])
    assert exc.value.code == 2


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


def test_report_overwrite_sync_and_retry(tmp_path, monkeypatch):
    """同步失败保留旧报告，重试不改变权限。Preserve the old report and permissions on retry."""
    source, report = tmp_path / "rows.jsonl", tmp_path / "report.json"
    write_jsonl(source, [dict(task_id="t", kind="noul", scores=[1], labels=True)])
    report.write_text("previous", encoding="utf-8")
    report.chmod(0o640)
    mode = report.stat().st_mode
    args = ["report", str(source), "--output", str(report)]

    def fail_sync(fd):
        assert os.fstat(fd).st_size > 0
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError, match="sync failed"):
            main(args)
    assert report.read_text() == "previous"
    assert set(tmp_path.iterdir()) == {source, report}
    assert main(args) == 0
    assert json.loads(report.read_text())["n"] == 1
    assert report.stat().st_mode == mode
    assert set(tmp_path.iterdir()) == {source, report}


def test_report_rejects_truncated_output(tmp_path, monkeypatch):
    """模拟替换成功后读到空文件。Simulate truncation despite a successful rename."""
    source, report = tmp_path / "rows.jsonl", tmp_path / "report.json"
    write_jsonl(source, [dict(task_id="t", kind="noul", scores=[1], labels=True)])
    # 直接拦截实际调用，兼容 Python 3.10 的路径实现。Patch the Path API across Python versions.
    replace = Path.replace

    def truncate(src, dest):
        saved = replace(src, dest)
        saved.write_bytes(b"")
        return saved

    monkeypatch.setattr(Path, "replace", truncate)
    with pytest.raises(OSError, match="output size"):
        main(["report", str(source), "--output", str(report)])
    assert report.read_bytes() == b""


def test_data_show_keeps_unicode_and_legacy_numbers(tmp_path, capsys):
    """旧数据允许非有限值，预测输出仍须严格。Keep legacy rows readable and predictions strict."""
    from metiscraft.cli import predict_jsonl
    from metiscraft.data.store import DatasetVersion

    version = DatasetVersion(tmp_path / "sample" / "v1")
    rows = [{"text": "中文", "value": float("nan")}, {"text": "second"}]
    version.write_splits({"dev": rows}, {"dev": "test"}, {})
    assert main(["data", "show", "sample", "--data-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "".join(
        json.dumps(row, ensure_ascii=False, indent=2) + "\n" for row in rows
    )
    echo = SimpleNamespace(predict_records=lambda records: records)
    target = tmp_path / "predictions.jsonl"
    target.write_text("old output", "utf-8")
    with pytest.raises(ValueError, match="JSON compliant"):
        predict_jsonl(echo, version.split_path("dev"), target)
    assert target.read_text("utf-8") == "old output"


def test_short_write_does_not_replace_existing_report(tmp_path, monkeypatch):
    """同步后发现短写时，保留原报告并清理临时文件。Keep the previous report on short writes."""
    source, output = tmp_path / "rows.jsonl", tmp_path / "report.json"
    write_jsonl(source, [dict(task_id="t", kind="noul", scores=[1], labels=True)])
    output.write_text("previous", "utf-8")
    monkeypatch.setattr(os, "fsync", lambda fd: os.ftruncate(fd, 0))
    with pytest.raises(OSError, match="output size changed before replacement"):
        main(["report", str(source), "--output", str(output)])
    assert output.read_text("utf-8") == "previous"
    assert set(tmp_path.iterdir()) == {source, output}
