"""校验并原子发布注册数据集。Prepare and atomically publish a registered dataset."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from metiscraft.data.converters import ConverterContext, get_converter
from metiscraft.data.dedup import eval_first_filter
from metiscraft.data.fetch import FetchResult
from metiscraft.data.registry import DatasetEntry, get_entry
from metiscraft.data.store import ROLES, DatasetVersion
from metiscraft.data.usage import EVALUATION_ROLES, validate_split_isolation

Fetcher = Callable[[DatasetEntry, Path, Path], list[str] | FetchResult]


def bucket(row: dict[str, Any]) -> float:
    """A stable number in [0, 1) from the row's group (or input hash), for carving splits."""
    group = row.get("group") or {}
    key = group.get("split_key") or group.get("id") or row["provenance"]["input_hash"]
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000


def assign_roles(
    entry: DatasetEntry, upstream: dict[str, list[dict[str, Any]]]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    splits = entry.splits
    origin = {role: splits[role] for role in ROLES if role in splits}
    roles = {role: upstream[source] for role, source in origin.items()}
    if "calib" in splits or "dev" in splits:
        return roles, origin
    if "val" in splits:
        source, f = splits["val"], 0.5
        origin["calib"] = f"{source} (first half by hash)"
        origin["dev"] = f"{source} (second half by hash)"
    elif "train" in roles:
        source, f = splits["train"], entry.carve_fraction
        origin["calib"] = origin["dev"] = f"{source} (carved {f:.0%} by hash)"
        roles["train"] = []
    else:
        return roles, origin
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
    if max_rows is not None and (
        isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0
    ):
        raise ValueError("max_rows must be a positive integer")
    entry = get_entry(name)
    if entry.converter is None:
        raise NotImplementedError(f"{name} is registered but has no converter")
    data_root = Path(data_root)
    version = (
        entry.default_version if max_rows is None else f"{entry.default_version}-max{max_rows}"
    )
    target = DatasetVersion(data_root / name / version)
    if target.root.exists():
        target.verify()
        return target

    if fetcher is None:
        from metiscraft.data.fetch import fetch_raw as fetcher
    converter = get_converter(entry.converter)
    with target.staging(staging_parent) as stage:
        fetched = fetcher(entry, data_root, stage.raw_dir)
        if not isinstance(fetched, FetchResult):
            fetched = FetchResult(files=list(fetched))
        ctx = ConverterContext(entry=entry, raw_dir=stage.raw_dir, max_rows=max_rows)
        roles, origin = assign_roles(
            entry,
            {s: list(converter.iter_split(ctx, s)) for s in dict.fromkeys(entry.splits.values())},
        )
        manifests = dict(fetched.manifests)
        report = {}
        if "train" in roles:
            eval_sets = {role: rows for role, rows in roles.items() if role != "train"}
            roles["train"], report = eval_first_filter(roles["train"], eval_sets)
        if entry.deduplicate_calibration:
            held_out = {role: rows for role, rows in roles.items() if role in EVALUATION_ROLES}
            original = roles["calib"]
            roles["calib"], _ = eval_first_filter(original, held_out)
            kept_ids = {row["id"] for row in roles["calib"]}
            report["calibration"] = {
                "checked_against": sorted(held_out),
                "rows_before": len(original),
                "rows_after": len(roles["calib"]),
                "excluded_ids": [row["id"] for row in original if row["id"] not in kept_ids],
            }
            validate_split_isolation(roles)
        if report:
            manifests["dedup_report.json"] = report
        stage.write_splits(
            roles,
            origin,
            manifests,
            tier=entry.tier,
            source={
                "hf": entry.repo if entry.hf else None,
                **({"git": entry.git} if entry.git else {}),
                "revision": entry.revision,
                "config": entry.config,
                "files": fetched.files,
                **fetched.source,
            },
            license=entry.license,
            terms=entry.terms,
            judgment=entry.judgments,
            converter={"name": converter.name, "version": converter.version},
            max_rows=max_rows,
            conversion_stats=dict(ctx.stats),
            lineage=entry.lineage,
        )
        for path in stage.raw_dir.rglob("*"):
            if path.is_file() and not path.is_symlink():
                path.chmod(path.stat().st_mode & ~0o222)
    return target
