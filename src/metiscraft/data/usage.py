"""Fail-fast separation of training, calibration and held-out evaluation data."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

from metiscraft.config import Recipe, _read_json, _require, require_path
from metiscraft.data.contract import content_hash
from metiscraft.data.store import ROLES, DatasetVersion, purpose_files, read_jsonl, resolve_version

EVALUATION_ROLES = frozenset({"dev", "test", "eval_only"})


def record_input_hash(row: Mapping[str, Any]) -> str:
    """Compute an identity from the actual input, independent of supplied provenance."""
    return content_hash({key: val for key, val in row["input"].items() if val is not None})


def _group_keys(row):
    """划分与泄漏检测使用同一分组回退规则。Share the split key fallback for carving and audits."""
    group = row.get("group") or {}
    gid = group.get("id")
    return gid, group.get("split_key") or gid


class SplitIsolation:
    """逐行收集输入和分组标识，避免保存整条记录。Track only input and group keys."""

    def __init__(self):
        self.keys = defaultdict(lambda: {"input": set(), "group": set(), "split_key": set()})

    def add(self, role: str, row: Mapping[str, Any]) -> str:
        keys, digest = self.keys[role], record_input_hash(row)
        keys["input"].add(digest)
        upstream = (row.get("provenance") or {}).get("input_hash")
        gid, split = _group_keys(row)
        # 仅使用可用的来源和分组标识。Skip missing provenance or group identifiers.
        for key, value in (("input", upstream), ("group", gid), ("split_key", split)):
            if value:
                keys[key].add(value)
        return digest

    def validate(self):
        for (left, keys), (right, other) in combinations(self.keys.items(), 2):
            # 评测集之间可以重叠。Only fitting roles require isolation from every other role.
            if left in EVALUATION_ROLES and right in EVALUATION_ROLES:
                continue
            for kind, values in keys.items():
                if not values.isdisjoint(other[kind]):
                    hint = "keep training, calibration and evaluation inputs/groups separate"
                    raise ValueError(f"data leakage: {left} and {right} share {kind}; {hint}")


def validate_split_isolation(
    roles: Mapping[str, Iterable[Mapping[str, Any]]], *, required: Collection[str] = ()
) -> None:
    isolation = SplitIsolation()
    for role, rows in roles.items():
        for row in rows:
            isolation.add(role, row)
        _require(role not in required or role in isolation.keys, f"{role}: required split is empty")
    isolation.validate()


def distinct_files(paths: Mapping[str, Path]) -> None:
    """原始与派生划分都拒绝共用 inode。Reject aliases in raw and derived splits."""
    seen = {}
    for role, path in paths.items():
        stat = path.stat()
        other = seen.setdefault((stat.st_dev, stat.st_ino), role)
        error = f"split files must be distinct: {other} and {role} use the same source file"
        _require(role == other, error)


def validate_usage(recipe: Recipe, dv: DatasetVersion) -> None:
    """Validate roles, file declarations and input/group isolation before model loading.

    The caller verifies the sealed dataset with ``dv.verify()`` first. Check all
    available roles, including held-out splits not selected for this run.
    """
    if recipe.data.train_split != "train":
        raise ValueError("data.train_split must be 'train'; held-out labels cannot train a model")
    # The prior baseline also reads this split when training data is unavailable.
    if recipe.calibrate.split != "calib" or recipe.data.calib_split != "calib":
        raise ValueError("calibration must use the 'calib' split, never train/dev/test/eval_only")
    if recipe.data.dev_split != "dev" or recipe.data.test_split != "test":
        raise ValueError("data.dev_split and data.test_split must keep their declared roles")
    required = set(recipe.eval.splits)
    _require(required <= EVALUATION_ROLES, "eval.splits may contain only dev, test and eval_only")
    required |= {"train", "calib"} if recipe.calibrate.method == "temperature" else {"train"}
    paths = {role: path for role in ROLES if (path := dv.split_path(role)).is_file()}
    if missing := required - paths.keys():
        raise ValueError(f"{dv.name}@{dv.version}: required {min(missing)} split is missing")
    distinct_files(paths)
    splits, relative = dv.meta().get("splits", {}), dv._relative_paths(paths)
    for key, rel in relative.items():
        _require(splits.get(key, {}).get("file") == rel, f"{key}: dataset.yaml must declare {rel}")
    for name, expected in purpose_files(relative).items():
        manifest = dv.manifests_dir / name
        _require(manifest.is_file(), f"missing dataset purpose manifest: {name}")
        files = _read_json(manifest).get("files")
        if not isinstance(files, list) or set(files) != set(expected):
            raise ValueError(f"{name}: file declarations do not match dataset split roles")
    validate_split_isolation({r: read_jsonl(p) for r, p in paths.items()}, required=required)


def validated_inputs(recipe: Recipe) -> tuple[DatasetVersion, Path]:
    """预检和训练共用已解析路径与校验。Validate the same inputs for preflight and training."""
    data, runs = (require_path(recipe.paths, key) for key in ("data_root", "runs_root"))
    dv = resolve_version(data, recipe.data.dataset, recipe.data.version)
    dv.verify()
    validate_usage(recipe, dv)
    return dv, runs
