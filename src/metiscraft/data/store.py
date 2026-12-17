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
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Literal, get_args

from metiscraft import __version__
from metiscraft.config import _read_yaml, _require, _write_yaml

SUMS_FILE = "SHA256SUMS"
META_FILE = "dataset.yaml"
SplitRole = Literal["train", "calib", "dev", "test", "eval_only"]
ROLES = get_args(SplitRole)
EVAL_ONLY_ROLES = ("test", "eval_only")


def purpose_files(files: dict[str, str]) -> dict[str, list[str]]:
    """划分用途与清单共用同一规则。Share role rules between writing and validation."""
    groups = {"algorithm_input.json": [], "eval_only.json": []}
    for role, path in files.items():
        groups["eval_only.json" if role in EVAL_ONLY_ROLES else "algorithm_input.json"].append(path)
    return groups


class IntegrityError(RuntimeError):
    """A dataset version or artifact does not match its checksums."""


_check = partial(_require, error=IntegrityError)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def list_files(root: Path, *, include_sums: bool = False) -> list[Path]:
    """数据集和基座只接受常规文件。Inventory regular files, rejecting links and special files."""

    def fail(error: OSError) -> None:
        raise IntegrityError(f"cannot inspect directory: {error}") from error

    files = []
    for folder, dirs, names in os.walk(root, onerror=fail):
        for name in dirs + names:
            path = Path(folder) / name
            mode = path.lstat().st_mode
            _check(not stat.S_ISLNK(mode), f"symlinks are not allowed: {path}")
            if stat.S_ISDIR(mode):
                continue
            _check(stat.S_ISREG(mode), f"expected regular files: {path}")
            if include_sums or path != root / SUMS_FILE:
                files.append(path)
    return sorted(files, key=Path.as_posix)


def write_sha256sums(root: Path) -> Path:
    lines = (f"{sha256_file(p)}  {p.relative_to(root).as_posix()}\n" for p in list_files(root))
    sums = root / SUMS_FILE
    sums.write_text("".join(lines), encoding="utf-8")
    return sums


def read_sha256sums(
    root: Path, *, check_name: Callable[[str], str] | None = None
) -> dict[str, str]:
    """基座清单还允许二进制标记，并严格核对路径。Base manifests also accept binary markers."""
    sums = root / SUMS_FILE
    _check(sums.is_file(), f"{root}: missing {SUMS_FILE}")
    pattern = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)" if check_name else r"([0-9a-f]{64})  (.+)")
    listed: dict[str, str] = {}
    for line in filter(str.strip, sums.read_text(encoding="utf-8").splitlines()):
        if not (match := pattern.fullmatch(line)):
            raise IntegrityError(f"{root}: bad entry in {SUMS_FILE}: {line!r}")
        digest, rel = match.groups()
        if check_name:
            rel = check_name(rel)
        elif rel.startswith("/") or ".." in Path(rel).parts:
            raise IntegrityError(f"{root}: bad entry in {SUMS_FILE}: {line!r}")
        _check(rel != SUMS_FILE, f"{SUMS_FILE} cannot list itself")
        _check(rel not in listed, f"{root}: duplicate entry in {SUMS_FILE}: {rel}")
        listed[rel] = digest.lower()
    _check(not check_name or bool(listed), f"{SUMS_FILE} is empty")
    return listed


def verify_sha256sums(root: Path) -> int:
    actual = {p.relative_to(root).as_posix(): p for p in list_files(root)}
    return verify_files(root, read_sha256sums(root), actual)


def verify_files(root, listed, actual, *, model_files: set[str] | None = None) -> int:
    """模型只要求关键文件入清单，已列文件全部校验。Verify every listed digest for both stores."""
    return _check_files(root, listed, actual, model_files)


def _check_files(root, listed, actual, model_files=None, *, identity=False) -> int:
    """内容快照已有摘要，磁盘文件按需计算。Compare snapshots or hash files on demand."""
    required = actual.keys() if model_files is None else model_files
    extra = "added" if identity else "unlisted" if model_files is None else "unlisted model file"
    problems = [f"missing {rel}" for rel in sorted(listed.keys() - actual.keys())]
    problems.extend(f"{extra} {rel}" for rel in sorted(required - listed.keys()))
    # 基座清单已不完整时，无需读取大权重。Stop before hashing large incomplete models.
    for rel in sorted(listed.keys() & actual):
        if problems and model_files is not None:
            break
        digest = actual[rel] if identity else sha256_file(actual[rel])
        if digest != listed[rel]:
            problems.append(f"changed {rel}")
    _check(not problems, f"{root}: " + "; ".join(problems))
    return len(listed)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """One JSON object per line. Keys keep their order, so object states stay as the upstream
    wrote them and a prompt rendered from a record can match the upstream's byte for byte."""
    return sum(1 for _ in iter_write_jsonl(path, rows, allow_nan=True))


def iter_write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, allow_nan=False):
    """逐行保存，评测可以同步统计。Write once and forward each row for scoring."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        encode = json.JSONEncoder(ensure_ascii=False, allow_nan=allow_nan).encode
        for row in rows:
            fh.write(encode(row) + "\n")
            yield row


def validate_limit(limit: int | None, name: str = "limit") -> None:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError(f"{name} must be a positive integer")


def read_jsonl(path: Path, limit: int | None = None) -> Iterator[dict[str, Any]]:
    validate_limit(limit)
    yield from (json.loads(line) for _, line in _lines(path, limit))


def _lines(path: Path, limit: int | None = None, *, skip_blank: bool = True):
    """保留物理行号，SST5 的空行仍应报错。Keep line numbers and reject blanks in SST5."""
    with open(path, encoding="utf-8") as fh:
        lines = enumerate(islice(fh, limit), 1)
        yield from (item for item in lines if not skip_blank or item[1].strip())


def _metadata(spec, tier, source, judgment, converter):
    """本地导入和注册数据集共用版本字段顺序。Keep version fields ordered for both importers."""
    info = dict(tier=tier, source=source, **spec.model_dump(include={"license", "terms"}))
    return dict(info, judgment=judgment, converter=converter)


def _entry(name: str) -> property:
    """目录和清单相对版本根目录定位。Resolve each entry from the version root."""

    def get(self) -> Path:
        return self.root / name

    return property(get)


@dataclass(frozen=True)
class DatasetVersion:
    root: Path

    @property
    def name(self) -> str:
        return self.root.parent.name

    @property
    def version(self) -> str:
        return self.root.name

    raw_dir = _entry("raw")
    derived_dir = _entry("derived")
    manifests_dir = _entry("manifests")
    meta_path = _entry(META_FILE)

    def split_path(self, role: str) -> Path:
        _require(role in ROLES, f"unknown split role {role!r}; roles: {', '.join(ROLES)}")
        folder = self.derived_dir / "eval_only" if role in EVAL_ONLY_ROLES else self.derived_dir
        return folder / f"{role}.jsonl"

    def _relative_paths(self, paths: Mapping[str, Path]) -> dict[str, str]:
        """清单统一采用 POSIX 相对路径。Manifest paths always use POSIX separators."""
        return {role: path.relative_to(self.root).as_posix() for role, path in paths.items()}

    def meta(self) -> dict[str, Any]:
        return _read_yaml(self.meta_path)

    def has_split(self, role: str) -> bool:
        return self.split_path(role).is_file()

    def iter_rows(self, role: str, limit: int | None = None) -> Iterator[dict[str, Any]]:
        """按行读取同一封存划分。Stream a sealed split in file order."""
        path = self.split_path(role)
        if not path.is_file():
            raise FileNotFoundError(f"{self.name}@{self.version} has no {role} split")
        return read_jsonl(path, limit)

    def load(self, role: str, limit: int | None = None) -> list[dict[str, Any]]:
        return list(self.iter_rows(role, limit))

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
            try:
                self._publish(stage.root)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                # 跨盘时先复制到目标盘的隐藏目录。Copy across devices before publication.
                with tempfile.TemporaryDirectory(prefix=".publish-", dir=destination) as local:
                    copy = shutil.copytree(stage.root, Path(local) / self.version, symlinks=True)
                    self._publish(copy)

    def _publish(self, directory: Path) -> None:
        # 无论是否跨盘，都验证即将发布的目录。Verify the exact directory being published.
        DatasetVersion(directory).verify()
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
        files = self._relative_paths({role: self.split_path(role) for role in roles})
        splits = {}
        for role, name in files.items():
            count = write_jsonl(self.root / name, roles[role])
            splits[role] = {"file": name, "rows": count, "from": origins[role]}
        self.manifests_dir.mkdir()
        purposes = {name: {"files": group} for name, group in purpose_files(files).items()}
        for name, content in {**manifests, **purposes}.items():
            _require(Path(name).name == name, f"expected a manifest file name, got {name!r}")
            text = content if isinstance(content, str) else json.dumps(content, indent=2) + "\n"
            (self.manifests_dir / name).write_text(text, encoding="utf-8")
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta = dict(name=self.name, version=self.version, status="ready", created=created)
        meta.update({"metiscraft_version": __version__, **metadata})
        _write_yaml(self.meta_path, dict(meta, splits=splits, eval_frozen=True))

    def verify(self) -> int:
        _check(self.meta_path.is_file(), f"{self.root}: missing {META_FILE}")
        count = verify_sha256sums(self.root)
        status = self.meta().get("status")
        _check(status == "ready", f"{self.root}: status is {status!r}, not 'ready'")
        return count


def list_versions(data_root: Path, name: str) -> list[DatasetVersion]:
    # 隐藏目录和内部目录不属于已发布版本。Skip hidden and internal directories.
    files = sorted((Path(data_root) / name).glob(f"[!._]*/{META_FILE}"))
    return [DatasetVersion(path.parent) for path in files if path.is_file()]


def resolve_version(data_root: Path, name: str, version: str | None = None) -> DatasetVersion:
    if version:
        dv = DatasetVersion(Path(data_root) / name / version)
        if not dv.meta_path.is_file():
            raise FileNotFoundError(f"{name}@{version} is not prepared under {data_root}")
        return dv
    if not (versions := list_versions(data_root, name)):
        message = f"{name} is not prepared under {data_root}; run metiscraft data prepare {name}"
        raise FileNotFoundError(message)
    if len(versions) > 1:
        names = ", ".join(v.version for v in versions)
        raise ValueError(f"{name} has several versions ({names}); set data.version")
    return versions[0]
