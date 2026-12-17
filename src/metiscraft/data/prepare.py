"""校验并原子发布注册数据集。Prepare and atomically publish a registered dataset."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from metiscraft.data.converters import ConverterContext, get_converter
from metiscraft.data.dedup import eval_first_filter
from metiscraft.data.fetch import FetchResult, fetch_raw
from metiscraft.data.registry import DatasetEntry, get_entry
from metiscraft.data.store import ROLES, DatasetVersion, _metadata, list_files, validate_limit
from metiscraft.data.usage import _group_keys, validate_split_isolation

Fetcher = Callable[[DatasetEntry, Path, Path], list[str] | FetchResult]


def bucket(row: dict[str, Any]) -> float:
    """A stable number in [0, 1) from the row's group (or input hash), for carving splits."""
    key = _group_keys(row)[1] or row["provenance"]["input_hash"]
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000


def assign_roles(
    entry: DatasetEntry, upstream: dict[str, list[dict[str, Any]]]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    splits = entry.splits
    origin = {role: splits[role] for role in ROLES if role in splits}
    roles = {role: upstream[source] for role, source in origin.items()}
    if "calib" in splits or "dev" in splits or splits.keys().isdisjoint({"val", "train"}):
        return roles, origin
    if "val" in splits:
        source, f = splits["val"], 0.5
        origin["calib"] = f"{source} (first half by hash)"
        origin["dev"] = f"{source} (second half by hash)"
    else:
        source, f = splits["train"], entry.carve_fraction
        origin["calib"] = origin["dev"] = f"{source} (carved {f:.0%} by hash)"
        roles["train"] = []
    # 每个样本只算一次哈希，保留原顺序。Hash once per row, preserving source order.
    roles["calib"], roles["dev"] = [], []
    for row in upstream[source]:
        value = bucket(row)
        role = "calib" if value < f else "dev" if value < 2 * f else "train"
        roles[role].append(row)
    return roles, origin


def prepare_dataset(
    name: str,
    data_root: Path,
    *,
    max_rows: int | None = None,
    fetcher: Fetcher | None = None,
    staging_parent: Path | None = None,
) -> DatasetVersion:
    validate_limit(max_rows, "max_rows")
    entry = get_entry(name)
    if entry.converter is None:
        raise NotImplementedError(f"{name} is registered but has no converter")
    data_root = Path(data_root)
    suffix = "" if max_rows is None else f"-max{max_rows}"
    target = DatasetVersion(data_root / name / (entry.default_version + suffix))
    if target.root.exists():
        target.verify()
        return target

    converter = get_converter(entry.converter)
    with target.staging(staging_parent) as stage:
        fetched = (fetch_raw if fetcher is None else fetcher)(entry, data_root, stage.raw_dir)
        if not isinstance(fetched, FetchResult):
            fetched = FetchResult(files=list(fetched))
        ctx = ConverterContext(entry, stage.raw_dir, max_rows)
        splits = dict.fromkeys(entry.splits.values())
        roles, origin = assign_roles(entry, {s: list(converter.iter_split(ctx, s)) for s in splits})
        manifests, report = dict(fetched.manifests), {}
        # 训练避开全部其他划分，校准只避开评测集。Remove fitting roles in order.
        held_out = roles.copy()
        if (training := held_out.pop("train", None)) is not None:
            roles["train"], report = eval_first_filter(training, held_out)
        if entry.deduplicate_calibration:
            original = held_out.pop("calib")
            roles["calib"], _ = eval_first_filter(original, held_out)
            kept_ids = {row["id"] for row in roles["calib"]}
            audit = report["calibration"] = dict(checked_against=sorted(held_out))
            audit.update(rows_before=len(original), rows_after=len(roles["calib"]))
            audit["excluded_ids"] = [r["id"] for r in original if r["id"] not in kept_ids]
            validate_split_isolation(roles)
        if report:
            manifests["dedup_report.json"] = report
        source: dict[str, Any] = {"hf": entry.repo if entry.hf else None}
        if entry.git:
            source["git"] = entry.git
        source.update(revision=entry.revision, config=entry.config, files=fetched.files)
        identity = {"name": converter.name, "version": converter.version}
        meta = _metadata(entry, entry.tier, {**source, **fetched.source}, entry.judgments, identity)
        meta.update(max_rows=max_rows, conversion_stats=dict(ctx.stats), lineage=entry.lineage)
        stage.write_splits(roles, origin, manifests, **meta)
        for path in list_files(stage.raw_dir, include_sums=True):
            path.chmod(path.stat().st_mode & ~0o222)
    return target
