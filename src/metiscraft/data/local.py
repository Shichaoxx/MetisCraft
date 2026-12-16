"""Import user-owned Record JSONL files into an immutable DatasetVersion."""

from __future__ import annotations

import json
import shutil
from bisect import insort
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import Field

from metiscraft.config import canonical_sha256
from metiscraft.data.contract import HASH_VERSION, Provenance, Record, _Strict
from metiscraft.data.store import DatasetVersion, IntegrityError, SplitRole, sha256_file
from metiscraft.data.usage import SplitIsolation, distinct_files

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
    spec = LocalManifest.model_validate(yaml.safe_load(manifest_path.read_text("utf-8")))
    ids: set[str] = set()
    judgments: list[str] = []
    isolation = SplitIsolation()

    def records(role: str, file: Path):
        with file.open(encoding="utf-8") as lines:
            for index, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    rec = Record.model_validate(json.loads(line), context="local_import")
                    if not rec.id.strip() or not rec.task_id.strip():
                        raise ValueError("record id and task_id must be nonempty")
                    if rec.id in ids:
                        raise ValueError(f"duplicate record id {rec.id!r}")
                    if rec.supervision is None:
                        raise ValueError("dataset records must include supervision")
                    ids.add(rec.id)
                    if rec.question.type not in judgments:
                        insort(judgments, rec.question.type)
                    row = rec.model_dump(mode="json", exclude_none=True)
                    original = row.pop("provenance", None)
                    row["provenance"] = Provenance(
                        dataset=spec.name,
                        source=spec.source,
                        split=role,
                        index=index,
                        converter="local_record_jsonl",
                        converter_version="2",
                        input_hash=isolation.add(role, row),
                        label_form="soft" if rec.supervision.soft is not None else "hard",
                        extra={"imported_provenance": original} if original else {},
                    ).model_dump(mode="json", exclude_none=True)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{spec.splits[role]}:{index}: {exc}") from exc
                yield row
        if role not in isolation.keys:
            raise ValueError(f"{role}: split must contain at least one supervised record")

    root = manifest_path.parent
    target = DatasetVersion(Path(data_root) / spec.name / spec.version)
    paths = {}
    for role, relative in spec.splits.items():
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"{role}: split path must stay relative to the manifest directory")
        paths[role] = path
    distinct_files(paths)

    hashes = {role: sha256_file(path) for role, path in paths.items()}
    manifest = spec.model_dump()
    fingerprint = canonical_sha256({"manifest": manifest, "files": hashes})
    if target.root.exists():
        target.verify()
        if target.meta().get("local_import_sha256") != fingerprint:
            raise FileExistsError(
                f"{target.root}: version exists with different local inputs; choose a new version"
            )
        return target

    # 逐行转换前核对暂存副本，拒绝短拷贝或变动的输入。Verify snapshots before streaming.
    with target.staging() as stage:
        for role, path in paths.items():
            paths[role] = shutil.copyfile(path, stage.raw_dir / f"{role}.jsonl")
            if sha256_file(paths[role]) != hashes[role]:
                raise IntegrityError(f"{role}: copied snapshot does not match the original input")
        text = yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True)
        (stage.raw_dir / "manifest.yaml").write_text(text, "utf-8")
        imported = {"sha256": fingerprint, "hash_version": HASH_VERSION, "source_files": hashes}
        # 先写各划分，再序列化过程中收集的题型。Splits populate judgments before metadata.
        stage.write_splits(
            {role: records(role, path) for role, path in paths.items()},
            spec.splits,
            {"local_import.json": imported},
            tier="local",
            source={"local": spec.source, "files": hashes},
            license=spec.license,
            terms=spec.terms,
            judgment=judgments,
            converter={"name": "local_record_jsonl", "version": "2"},
            local_import_sha256=fingerprint,
        )
        isolation.validate()
    return target
