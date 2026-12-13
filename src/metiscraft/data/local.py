"""Import user-owned Record JSONL files into an immutable DatasetVersion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from metiscraft.config import canonical_sha256
from metiscraft.data.contract import HASH_VERSION, Provenance, Record
from metiscraft.data.store import ROLES, DatasetVersion
from metiscraft.data.usage import record_input_hash, validate_split_isolation

PathComponent = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]


class LocalManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: PathComponent
    version: PathComponent
    source: str = Field(min_length=1)
    license: str = Field(min_length=1)
    terms: list[str]
    splits: dict[str, str]

    @field_validator("splits")
    @classmethod
    def split_roles(cls, value: dict[str, str]) -> dict[str, str]:
        if not value or set(value) - set(ROLES):
            raise ValueError(f"splits must use one or more roles from {ROLES}")
        return value


def import_dataset(manifest_path: Path, data_root: Path) -> DatasetVersion:
    """Import relative JSONL files; identical re-imports verify, conflicting ones fail.

    Splits are explicit and preserved. Cross-purpose duplicates are rejected, not
    silently discarded. Source files are copied into the sealed version so their
    identity remains inspectable after the original files move or change.
    """
    manifest_path = Path(manifest_path).resolve()
    spec = LocalManifest.model_validate(yaml.safe_load(manifest_path.read_text("utf-8")))
    raw: dict[str, bytes] = {}
    source_hashes = {}
    rows_by_role: dict[str, list[dict[str, Any]]] = {}
    ids: set[str] = set()
    source_files: set[tuple[int, int]] = set()
    for role, relative in spec.splits.items():
        rel = Path(relative)
        path = (manifest_path.parent / rel).resolve()
        if rel.is_absolute() or not path.is_relative_to(manifest_path.parent):
            raise ValueError(f"{role}: split path must stay relative to the manifest directory")
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino)
        if inode in source_files:
            raise ValueError(f"{role}: the same source file cannot supply multiple split roles")
        source_files.add(inode)
        raw[role] = path.read_bytes()
        source_hashes[role] = hashlib.sha256(raw[role]).hexdigest()

    fingerprint = canonical_sha256({"manifest": spec.model_dump(), "files": source_hashes})
    target = DatasetVersion(Path(data_root) / spec.name / spec.version)
    if target.root.exists():
        target.verify()
        if target.meta().get("local_import_sha256") != fingerprint:
            raise FileExistsError(
                f"{target.root}: version exists with different local inputs; choose a new version"
            )
        # 仅对新版本执行规范化，旧版本原样返回。Preserve identical legacy imports.
        return target

    for role, relative in spec.splits.items():
        rows = []
        for index, line in enumerate(raw[role].decode("utf-8").splitlines(), start=1):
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
                row = rec.model_dump(mode="json", exclude_none=True)
                original = row.get("provenance")
                row["provenance"] = Provenance(
                    dataset=spec.name,
                    source=spec.source,
                    split=role,
                    index=index,
                    converter="local_record_jsonl",
                    converter_version="2",
                    input_hash=record_input_hash(row),
                    label_form="soft" if rec.supervision.soft is not None else "hard",
                    extra={"imported_provenance": original} if original else {},
                ).model_dump(mode="json", exclude_none=True)
                rows.append(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{relative}:{index}: {exc}") from exc
        if not rows:
            raise ValueError(f"{role}: split must contain at least one supervised record")
        rows_by_role[role] = rows
    validate_split_isolation(rows_by_role)

    with target.staging() as stage:
        (stage.raw_dir / "manifest.yaml").write_text(
            yaml.safe_dump(spec.model_dump(), sort_keys=False, allow_unicode=True), "utf-8"
        )
        for role, content in raw.items():
            (stage.raw_dir / f"{role}.jsonl").write_bytes(content)
        imported = {
            "sha256": fingerprint,
            "hash_version": HASH_VERSION,
            "source_files": source_hashes,
        }
        stage.write_splits(
            rows_by_role,
            spec.splits,
            {"local_import.json": imported},
            tier="local",
            source={"local": spec.source, "files": source_hashes},
            license=spec.license,
            terms=spec.terms,
            judgment=sorted(
                {row["question"]["type"] for rows in rows_by_role.values() for row in rows}
            ),
            converter={"name": "local_record_jsonl", "version": "2"},
            local_import_sha256=fingerprint,
        )
    return target
