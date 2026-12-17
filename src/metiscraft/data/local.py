"""Import user-owned Record JSONL files into an immutable DatasetVersion."""

from __future__ import annotations

import json
import shutil
from bisect import insort
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from metiscraft.config import _read_yaml, _require, _Strict, _write_yaml, canonical_sha256
from metiscraft.data.contract import HASH_VERSION, Provenance, Record
from metiscraft.data.usage import SplitIsolation, distinct_files

from .store import DatasetVersion, IntegrityError, SplitRole, _lines, _metadata, sha256_file

PathComponent = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]


class LocalManifest(_Strict):
    name: PathComponent
    version: PathComponent
    source: str = Field(min_length=1)
    license: str = Field(min_length=1)
    terms: list[str]
    splits: dict[SplitRole, str] = Field(min_length=1)


def import_dataset(manifest_path: Path, data_root: Path) -> DatasetVersion:
    """Import relative JSONL files; identical re-imports verify, conflicting ones fail.

    Splits are explicit and preserved. Cross-purpose duplicates are rejected, not
    silently discarded. Source files are copied into the sealed version so their
    identity remains inspectable after the original files move or change.
    """
    manifest_path = Path(manifest_path).resolve()
    spec = LocalManifest.model_validate(_read_yaml(manifest_path))
    root = manifest_path.parent
    target = DatasetVersion(Path(data_root) / spec.name / spec.version)
    paths = {}
    for role, relative in spec.splits.items():
        paths[role] = (root / relative).resolve()
        if Path(relative).is_absolute() or not paths[role].is_relative_to(root):
            raise ValueError(f"{role}: split path must stay relative to the manifest directory")
    distinct_files(paths)

    hashes = {role: sha256_file(path) for role, path in paths.items()}
    manifest = spec.model_dump()
    fingerprint = canonical_sha256({"manifest": manifest, "files": hashes})
    if target.root.exists():
        target.verify()
        if target.meta().get("local_import_sha256") != fingerprint:
            reason = "version exists with different local inputs; choose a new version"
            raise FileExistsError(f"{target.root}: {reason}")
        return target

    converter = {"name": "local_record_jsonl", "version": "2"}
    origin: dict[str, Any] = dict(dataset=spec.name, source=spec.source)
    origin.update(converter=converter["name"], converter_version=converter["version"])
    dump: dict[str, Any] = dict(mode="json", exclude_none=True)
    ids: set[str] = set()
    judgments: list[str] = []
    isolation = SplitIsolation()

    def records(role: str, raw_dir: Path):
        # 转换前核对暂存副本，拒绝短拷贝或变动的输入。Verify each snapshot before streaming.
        snapshot = shutil.copyfile(paths[role], raw_dir / f"{role}.jsonl")
        if sha256_file(snapshot) != hashes[role]:
            raise IntegrityError(f"{role}: copied snapshot does not match the original input")
        for i, line in _lines(snapshot):
            try:
                rec = Record.model_validate(json.loads(line), context="local_import")
                if not rec.id.strip() or not rec.task_id.strip():
                    raise ValueError("record id and task_id must be nonempty")
                _require(rec.id not in ids, f"duplicate record id {rec.id!r}")
                _require(rec.supervision is not None, "dataset records must include supervision")
                ids.add(rec.id)
                if rec.question.type not in judgments:
                    insort(judgments, rec.question.type)
                row = rec.model_dump(**dump)
                original = row.pop("provenance", None)
                info: dict[str, Any] = dict(origin, split=role, index=i)
                info["input_hash"] = isolation.add(role, row)
                info["label_form"] = "soft" if "soft" in row["supervision"] else "hard"
                info["extra"] = {"imported_provenance": original} if original else {}
                row["provenance"] = Provenance(**info).model_dump(**dump)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{spec.splits[role]}:{i}: {exc}") from exc
            yield row
        if role not in isolation.keys:
            raise ValueError(f"{role}: split must contain at least one supervised record")

    with target.staging() as stage:
        _write_yaml(stage.raw_dir / "manifest.yaml", manifest)
        imported = {"sha256": fingerprint, "hash_version": HASH_VERSION, "source_files": hashes}
        # 先写各划分，再序列化过程中收集的题型。Splits populate judgments before metadata.
        source = {"local": spec.source, "files": hashes}
        meta = _metadata(spec, "local", source, judgments, converter)
        meta["local_import_sha256"] = fingerprint
        rows = {role: records(role, stage.raw_dir) for role in paths}
        stage.write_splits(rows, spec.splits, {"local_import.json": imported}, **meta)
        isolation.validate()
    return target
