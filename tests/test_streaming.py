"""批量文件的边界、失败与重试。Streaming and failure semantics."""

import json

import pytest

from metiscraft.cli import predict_jsonl
from metiscraft.data.store import read_jsonl, write_jsonl


class Echo:
    def __init__(self):
        self.sizes = []

    def predict_records(self, rows):
        self.sizes.append(len(rows))
        return rows

    def answer_request(self, row):
        return {"id": row["id"], "answered": True}


def test_mixed_batches_and_in_place_retry(tmp_path):
    path = tmp_path / "mixed.jsonl"
    rows = [{"id": i} for i in range(29)]
    for index in (0, 10, 11):
        rows[index]["questions"] = {}
    write_jsonl(path, rows)
    predictor = Echo()
    predict_jsonl(predictor, path, path)
    assert predictor.sizes == [8, 1, 8, 8, 1]
    assert list(read_jsonl(path)) == [
        {"id": i, "answered": True} if "questions" in r else r for i, r in enumerate(rows)
    ]


@pytest.mark.parametrize("bad", ['{"id":', '{"id":NaN}'])
def test_failure_after_first_batch_keeps_prior_output(tmp_path, bad):
    source = tmp_path / "rows.jsonl"
    output = tmp_path / "predictions.jsonl"
    output.write_text("previous")
    source.write_text('{"id":0}\n' * 16 + bad)
    predictor = Echo()
    with pytest.raises(ValueError):
        predict_jsonl(predictor, source, output)
    assert predictor.sizes[0] == 8
    assert output.read_text() == "previous"
    assert set(tmp_path.iterdir()) == {source, output}


def test_stdout_and_empty_file(tmp_path, capsys):
    source = tmp_path / "rows.jsonl"
    write_jsonl(source, [{"id": "测试"}])
    predict_jsonl(Echo(), source, None)
    assert json.loads(capsys.readouterr().out) == {"id": "测试"}
    source.write_text("")
    predict_jsonl(Echo(), source, source)
    assert source.read_bytes() == b""
