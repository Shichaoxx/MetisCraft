"""Helpers shared by converters: file discovery, streaming reads, dataset cards."""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import yaml

from metiscraft.data.contract import Group, Input, Option, Record
from metiscraft.data.converters import Converter, ConverterContext

SHARD = re.compile(r"^(?P<split>.+?)-\d{5}-of-\d{5}\.parquet$")


def parquet_dir(ctx: ConverterContext) -> Path:
    """The raw directory holding the configured parquet shards, taken from ``files``."""
    for pattern in ctx.entry.files:
        if pattern.endswith(".parquet"):
            return ctx.raw_dir / Path(pattern).parent
    raise ValueError(f"{ctx.entry.name}: no parquet pattern in files")


def parquet_files(ctx: ConverterContext, split: str) -> list[Path]:
    base = parquet_dir(ctx)
    shards = base.glob("*.parquet")
    if files := sorted(p for p in shards if (m := SHARD.match(p.name)) and m["split"] == split):
        return files
    raise FileNotFoundError(f"{ctx.entry.name}: no parquet shards for split {split!r} in {base}")


def iter_parquet(files: list[Path], max_rows: int | None = None) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    # 小样本预览不展开整批对象。Limit Arrow batches for small previews.
    size = 2048 if max_rows is None else min(max_rows, 2048)
    batches = (batch for path in files for batch in pq.ParquetFile(path).iter_batches(size))
    yield from islice((row for batch in batches for row in batch.to_pylist()), max_rows)


def parquet_rows(ctx: ConverterContext, split: str) -> Iterator[dict[str, Any]]:
    return iter_parquet(parquet_files(ctx, split), ctx.max_rows)


def read_card(raw_dir: Path) -> dict[str, Any]:
    """YAML front matter of the dataset card (``README.md``), or ``{}``."""
    path = raw_dir / "README.md"
    text = path.read_text("utf-8") if path.is_file() else ""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    return yaml.safe_load(match.group(1)) or {} if match else {}


def _find_class_label(spec: Any) -> list[str] | None:
    if not isinstance(spec, dict):
        return None
    if "class_label" not in spec:
        labels = map(_find_class_label, spec.values())
        return next((names for names in labels if names is not None), None)
    names = spec["class_label"]["names"]
    ordered = (names[k] for k in sorted(names, key=int)) if isinstance(names, dict) else names
    return list(map(str, ordered))


def class_names(card: dict[str, Any], feature: str, config: str | None = None) -> list[str]:
    info = card.get("dataset_info")
    blocks = info if isinstance(info, list) else [info]
    for block in (b for b in blocks if isinstance(b, dict)):
        if config is not None and block.get("config_name") not in (config, None):
            continue
        for feat in block.get("features") or []:
            if feat.get("name") == feature and (names := _find_class_label(feat)) is not None:
                return names
    raise ValueError(f"no class names for feature {feature!r} (config {config!r}) in the card")


def humanize(label: str) -> str:
    return label.replace("_", " ").strip()


def numbered_options(texts: list[str]) -> list[Option]:
    """以原始位置作为等级或重名选项的 ID。Index levels and ambiguous names in source order."""
    return [Option(id=str(i), text=text) for i, text in enumerate(texts)]


def split_labels(ctx: ConverterContext, feature: str) -> list[str]:
    # 同一个数据版本只需解析一次标签顺序。Reuse card labels across splits of this conversion.
    if feature not in ctx._labels:
        ctx._labels[feature] = class_names(read_card(ctx.raw_dir), feature, ctx.entry.config)
    return ctx._labels[feature].copy()


def sourced_record(ctx, row, state, question, supervision, origin, **group_fields) -> Record:
    """单题数据保留来源任务与原分组。Keep source tasks and groups for single-question rows."""
    name = ctx.entry.name
    fields: dict[str, Any] = dict(id=f"{name}:{row['id']}", task_id=f"{name}/{row['source']}")
    fields.update(input=Input._from_state(row["question"], state), question=question)
    group = Group(id=row["group_id"], **group_fields)
    return Record(**fields, group=group, supervision=supervision, provenance=origin)


def provenance(
    ctx: ConverterContext,
    converter: Converter,
    split: str,
    index: int | str,
    input_hash: str,
    *,
    label_form: str = "hard",
    teacher: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # 数据源、转换器及本行标签分开记录。Keep source, conversion and row metadata in order.
    entry = ctx.entry
    info: dict[str, Any] = dict(dataset=entry.name, source=entry.hf or entry.git)
    info.update(config=entry.config, split=split, index=index)
    info.update(converter=converter.name, converter_version=converter.version)
    info.update(input_hash=input_hash, label_form=label_form, teacher=teacher, extra=extra or {})
    return info
