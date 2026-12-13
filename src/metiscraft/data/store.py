"""Versioned dataset directories (design §4.1).

    <data_root>/<dataset>/<version>/
      dataset.yaml  raw/  derived/  derived/eval_only/  manifests/  SHA256SUMS

A version directory is written once and never modified: preparing a dataset that
already exists only verifies it.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any

import yaml

from metiscraft import __version__

SUMS_FILE = "SHA256SUMS"
META_FILE = "dataset.yaml"
ROLES = ("train", "calib", "dev", "test", "eval_only")
EVAL_ONLY_ROLES = ("test", "eval_only")


def purpose_files(files: dict[str, str]) -> dict[str, list[str]]:
    """划分用途与清单共用同一规则。Share role rules between writing and validation."""
    return {
        "algorithm_input.json": [
            path for role, path in files.items() if role not in EVAL_ONLY_ROLES
        ],
        "eval_only.json": [path for role, path in files.items() if role in EVAL_ONLY_ROLES],
    }


class IntegrityError(RuntimeError):
    """A dataset version or artifact does not match its checksums."""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_files(root: Path) -> list[Path]:
    """All regular files under ``root`` except the checksum file; symlinks are refused."""
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath) / name
            if path.is_symlink():
                raise IntegrityError(f"symlinks are not allowed: {path}")
        folder = Path(dirpath)
        files.extend(folder / name for name in filenames if folder != root or name != SUMS_FILE)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def write_sha256sums(root: Path) -> Path:
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in list_files(root)]
    sums = root / SUMS_FILE
    sums.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return sums


def read_sha256sums(root: Path) -> dict[str, str]:
    """分词器与数据集采用同一清单语法。Parse tokenizer and dataset manifests uniformly."""
    sums = root / SUMS_FILE
    if not sums.is_file():
        raise IntegrityError(f"{root}: missing {SUMS_FILE}")
    listed: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise IntegrityError(f"{root}: bad entry in {SUMS_FILE}: {line!r}")
        if rel in listed:
            raise IntegrityError(f"{root}: duplicate entry in {SUMS_FILE}: {rel}")
        listed[rel] = digest
    return listed


def verify_sha256sums(root: Path) -> int:
    listed = read_sha256sums(root)
    actual = {p.relative_to(root).as_posix(): p for p in list_files(root)}
    problems = [f"missing {rel}" for rel in sorted(listed.keys() - actual)]
    problems.extend(f"unlisted {rel}" for rel in sorted(actual.keys() - listed))
    for rel in sorted(listed.keys() & actual):
        if sha256_file(actual[rel]) != listed[rel]:
            problems.append(f"changed {rel}")
    if problems:
        raise IntegrityError(f"{root}: " + "; ".join(problems))
    return len(listed)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """One JSON object per line. Keys keep their order, so object states stay as the upstream
    wrote them and a prompt rendered from a record can match the upstream's byte for byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path, limit: int | None = None) -> Iterator[dict[str, Any]]:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError("limit must be a positive integer")
    with open(path, encoding="utf-8") as fh:
        yield from (json.loads(line) for line in islice(fh, limit) if line.strip())


@dataclass(frozen=True)
class DatasetVersion:
    root: Path

    @property
    def name(self) -> str:
        return self.root.parent.name

    @property
    def version(self) -> str:
        return self.root.name

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def derived_dir(self) -> Path:
        return self.root / "derived"

    @property
    def manifests_dir(self) -> Path:
        return self.root / "manifests"

    @property
    def meta_path(self) -> Path:
        return self.root / META_FILE

    def split_path(self, role: str) -> Path:
        if role not in ROLES:
            raise ValueError(f"unknown split role {role!r}; roles: {', '.join(ROLES)}")
        folder = self.derived_dir / "eval_only" if role in EVAL_ONLY_ROLES else self.derived_dir
        return folder / f"{role}.jsonl"

    def meta(self) -> dict[str, Any]:
        return yaml.safe_load(self.meta_path.read_text("utf-8"))

    def has_split(self, role: str) -> bool:
        return self.split_path(role).is_file()

    def load(self, role: str, limit: int | None = None) -> list[dict[str, Any]]:
        path = self.split_path(role)
        if not path.is_file():
            raise FileNotFoundError(f"{self.name}@{self.version} has no {role} split")
        return list(read_jsonl(path, limit))

    @contextmanager
    def staging(self, parent: Path | None = None) -> Iterator[DatasetVersion]:
        """只发布校验完整的版本。Publish only a fully verified directory."""
        destination = self.root.parent
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=parent or destination) as tmp:
            stage = DatasetVersion(Path(tmp) / self.name / self.version)
            stage.raw_dir.mkdir(parents=True)
            yield stage
            write_sha256sums(stage.root)
            stage.verify()
            try:
                self._publish(stage.root)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                # 跨盘时先复制到目标盘的隐藏目录。Copy across devices before publication.
                with tempfile.TemporaryDirectory(prefix=".publish-", dir=destination) as local:
                    copy = DatasetVersion(Path(local) / self.version)
                    shutil.copytree(stage.root, copy.root, symlinks=True)
                    copy.verify()
                    self._publish(copy.root)

    def _publish(self, directory: Path) -> None:
        if self.root.exists() or self.root.is_symlink():
            raise FileExistsError(f"{self.root}: another import created this version")
        directory.rename(self.root)

    def write_splits(
        self,
        roles: Mapping[str, Iterable[dict[str, Any]]],
        origins: Mapping[str, str],
        manifests: Mapping[str, Any],
        **metadata: Any,
    ) -> None:
        """统一记录划分、用途和版本元数据。Write splits, purposes and version metadata."""
        splits = {}
        for role, rows in roles.items():
            path = self.split_path(role)
            splits[role] = {
                "file": path.relative_to(self.root).as_posix(),
                "rows": write_jsonl(path, rows),
                "from": origins[role],
            }
        files = purpose_files({role: info["file"] for role, info in splits.items()})
        self.manifests_dir.mkdir()
        purposes = {name: {"files": paths} for name, paths in files.items()}
        for name, content in {**manifests, **purposes}.items():
            if Path(name).name != name:
                raise ValueError(f"expected a manifest file name, got {name!r}")
            text = content if isinstance(content, str) else json.dumps(content, indent=2) + "\n"
            (self.manifests_dir / name).write_text(text, encoding="utf-8")
        meta = {
            "name": self.name,
            "version": self.version,
            "status": "ready",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metiscraft_version": __version__,
            **metadata,
            "splits": splits,
            "eval_frozen": True,
        }
        self.meta_path.write_text(
            yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), "utf-8"
        )

    def verify(self) -> int:
        if not self.meta_path.is_file():
            raise IntegrityError(f"{self.root}: missing {META_FILE}")
        count = verify_sha256sums(self.root)
        status = self.meta().get("status")
        if status != "ready":
            raise IntegrityError(f"{self.root}: status is {status!r}, not 'ready'")
        return count


def list_versions(data_root: Path, name: str) -> list[DatasetVersion]:
    base = Path(data_root) / name
    return [
        DatasetVersion(p)
        for p in sorted(base.glob("*"))
        if p.is_dir() and not p.name.startswith((".", "_")) and (p / META_FILE).is_file()
    ]


def resolve_version(data_root: Path, name: str, version: str | None = None) -> DatasetVersion:
    if version:
        dv = DatasetVersion(Path(data_root) / name / version)
        if not dv.meta_path.is_file():
            raise FileNotFoundError(f"{name}@{version} is not prepared under {data_root}")
        return dv
    versions = list_versions(data_root, name)
    if not versions:
        raise FileNotFoundError(
            f"{name} is not prepared under {data_root}; run metiscraft data prepare {name}"
        )
    if len(versions) > 1:
        names = ", ".join(v.version for v in versions)
        raise ValueError(f"{name} has several versions ({names}); set data.version")
    return versions[0]
