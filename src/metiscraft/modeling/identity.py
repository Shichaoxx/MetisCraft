"""Content identities for verified local base weights and tokenizer files.

The checksum manifest is verified afresh, not accepted as a fingerprint of the files.
An identity contains relative names and byte hashes, so moving a model directory does
not change it. Documentation and download bookkeeping are not part of the identity;
all files listed in SHA256SUMS are nevertheless checked. SOURCE.json is included even
when older acquisition tools wrote it after making SHA256SUMS.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from metiscraft.data import store
from metiscraft.data.store import IntegrityError, _check

SCHEMA = "metiscraft-base/1"
_SOURCE = "SOURCE.json"
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".h5", ".msgpack")


# 禁止盘符、反斜杠和控制符，不允许空路径段或目录跳转。
# Reject drive prefixes, backslashes, controls and ambiguous POSIX segments.
_UNSAFE_PATH = re.compile(r"^[A-Za-z]:|[\\\x00-\x1f\x7f]|(?:^|/)\.{0,2}(?:/|$)")
_VOCAB = ("tokenizer.json", "tekken.json", "vocab*", "*.model", "*.tiktoken", "tokenizer*.vocab")
_MODEL_SUFFIXES = _WEIGHT_SUFFIXES + (".json", ".model", ".tiktoken", ".jinja", ".j2", ".py")
_CONFIG = ("config", "generation_config", "chat_template")
_PREFIXES = _CONFIG + ("tokenizer", "vocab", "merges", "special_tokens", "added_tokens")


def _relative_name(value: Any) -> str:
    if not isinstance(value, str) or _UNSAFE_PATH.search(value):
        raise IntegrityError(f"unsafe relative file path: {value!r}")
    return value


def _is_model_file(relative: str) -> bool:
    if relative.startswith(".cache/huggingface/download/"):
        return False
    *dirs, name = relative.split("/")
    return name.startswith(_PREFIXES) or name.endswith(_MODEL_SUFFIXES) or "chat_templates" in dirs


def _require_components(files: dict[str, str]) -> None:
    for required in (_SOURCE, "config.json"):
        _check(required in files, f"base identity is missing {required}")
    weights = any(name.endswith(_WEIGHT_SUFFIXES) for name in files)
    _check(weights, "base identity is missing model weights")
    vocab = any(p.match(pattern) for p in map(PurePosixPath, files) for pattern in _VOCAB)
    _check(vocab, "base identity is missing tokenizer vocabulary or model")


def _inventory(root: Path) -> dict[str, Path]:
    # 解析真实路径会掩盖上级链接。Check ancestors before resolving any links.
    if link := next((p for p in (root, *root.parents) if p.is_symlink()), None):
        raise IntegrityError(f"symlinks are not allowed in a base path: {link}")
    _check(root.is_dir(), f"{root}: base must be an existing local directory")
    paths = store.list_files(root, include_sums=True)
    return {_relative_name(p.relative_to(root).as_posix()): p for p in paths}


def _identity(files: dict[str, str]) -> dict[str, Any]:
    # 读取清单与核验已保存摘要时执行相同校验。Validate both captured and saved identities.
    _require_components(files)
    payload = {"schema": SCHEMA, "files": dict(sorted(files.items()))}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**payload, "sha256": hashlib.sha256(canonical).hexdigest()}


def _check_indices(files: dict[str, Path]) -> None:
    for name, path in files.items():
        if not name.endswith((".safetensors.index.json", ".bin.index.json")):
            continue
        index = json.loads(path.read_text(encoding="utf-8"))
        shards = index.get("weight_map", {}) if isinstance(index, dict) else {}
        _check(isinstance(shards, dict) and bool(shards), f"{name}: expected a nonempty weight_map")
        for shard in map(_relative_name, shards.values()):
            if not shard.endswith(_WEIGHT_SUFFIXES) or shard not in files:
                raise IntegrityError(f"{name}: missing or invalid weight shard {shard!r}")


def capture_identity(path: str | Path) -> dict[str, Any]:
    """Verify local files against SHA256SUMS and return their portable content identity.

    Every actual weight, JSON configuration, tokenizer and chat-template file must be
    listed. All listed files must exist and match, including ancillary files. A newly
    added model file therefore cannot hide behind an otherwise unchanged manifest.
    This verifies local integrity, not the trustworthiness of the original publisher.
    """
    root = Path(path).expanduser().absolute()
    try:
        actual = _inventory(root)
        _check(_SOURCE in actual, f"{root}: missing {_SOURCE}")
        source = actual[_SOURCE].read_bytes()
        _check(isinstance(json.loads(source), dict), f"{_SOURCE} must contain a JSON object")
        listed = store.read_sha256sums(root, check_name=_relative_name)
        selected = set(filter(_is_model_file, actual))
        store.verify_files(root, listed, actual, model_files=selected - {_SOURCE})
        # 旧版清单可能没有来源记录。Legacy manifests may omit the source record.
        sha = hashlib.sha256(source).hexdigest()
        _check(listed.setdefault(_SOURCE, sha) == sha, f"{_SOURCE} changed during identity capture")
        identity = _identity({name: listed[name] for name in selected})
        _check_indices(actual)
        return identity
    except (OSError, UnicodeError, ValueError) as error:
        raise IntegrityError(f"{root}: cannot verify base files: {error}") from error


def verify_identity(path: str | Path, expected: dict[str, Any]) -> None:
    """Require a valid recorded identity and an identical, freshly verified local base.

    Legacy-artifact opt-in belongs to the artifact loader. Missing or malformed identity
    metadata is never promoted to a verified identity by this function.
    """
    if not isinstance(expected, dict) or set(expected) != {"schema", "files", "sha256"}:
        raise IntegrityError("missing or malformed base identity")
    schema, files = expected["schema"], expected["files"]
    _check(schema == SCHEMA, f"unsupported base identity schema: {schema!r}")
    if not isinstance(files, dict) or not files:
        raise IntegrityError("base identity files must be a nonempty mapping")
    for name, digest in files.items():
        _relative_name(name)
        if not isinstance(digest, str) or _HEX.fullmatch(digest) is None:
            raise IntegrityError(f"invalid recorded SHA256 for {name}")
    digest = _identity(files)["sha256"]
    _check(expected["sha256"] == digest, "base identity summary does not match its recorded files")
    current = capture_identity(path)["files"]
    store._check_files("base identity mismatch", files, current, identity=True)
