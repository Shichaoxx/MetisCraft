"""检查转换器的采样边界和标签顺序。Check preview limits and label ordering."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from metiscraft.data import converters
from metiscraft.data.converters.common import iter_parquet
from metiscraft.data.converters.jev_sets import _flat_question
from metiscraft.registry import Registry


def test_builtin_registration_preserves_external_plugins(monkeypatch):
    # 使用独立注册表，避免影响其他测试。Keep test plugins out of the shared registry.
    builtin = type(converters.get_converter("boolq"))
    assert (builtin.name, builtin.version) == ("boolq", "2")
    monkeypatch.setattr(converters, "CONVERTERS", Registry("converter"))

    class Derived(builtin):
        pass

    @converters.register
    class External(converters.Converter):
        name = "external"

    assert (Derived.name, Derived.version) == ("boolq", "2")
    assert converters.CONVERTERS.names() == ["external"]
    assert isinstance(converters.get_converter("external"), External)
    assert External.version == "1"


def test_preview_bounds_batches_and_stops_before_next_shard(monkeypatch):
    opened = []

    class Shard:
        def __init__(self, path):
            opened.append(path)

        def iter_batches(self, batch_size):
            assert batch_size == 3
            yield pa.record_batch({"i": range(batch_size)})

    monkeypatch.setattr(pq, "ParquetFile", Shard)
    paths = [Path("first"), Path("second")]
    assert list(iter_parquet(paths, 0)) == []
    assert list(iter_parquet(paths, 3)) == [{"i": 0}, {"i": 1}, {"i": 2}]
    assert opened == paths[:1]


def test_repeated_option_names_preserve_description_and_soft_label_order():
    target = [0.7, 0.3]
    options = ["same: first", "same: second"]
    question, label, soft = _flat_question("choice", options, target, True)
    assert [o.id for o in question.options] == ["0", "1"]
    assert [o.text for o in question.options] == options
    assert label is None and soft == target
    assert _flat_question("choice", ["same", "same"], target, False) is None


def test_jsonl_limit_counts_physical_lines_and_sst5_rejects_blanks(tmp_path):
    """保留普通 JSONL 与 SST5 的空行规则。Keep source-specific blank line behavior."""
    import json

    import pytest

    from metiscraft.data.registry import get_entry
    from metiscraft.data.store import read_jsonl

    path = tmp_path / "train.jsonl"
    row = {"text": "first", "label": "1"}
    path.write_text(f'{json.dumps(row)}\n  \n{{"text": "third", "label": "2"}}\n', "utf-8")
    assert list(read_jsonl(path, limit=2)) == [row]
    assert [r["text"] for r in read_jsonl(path)] == ["first", "third"]

    ctx = converters.ConverterContext(get_entry("sst5"), tmp_path, max_rows=2)
    records = converters.get_converter("sst5").iter_split(ctx, "train")
    assert next(records)["provenance"]["index"] == 0
    with pytest.raises(json.JSONDecodeError):
        next(records)
