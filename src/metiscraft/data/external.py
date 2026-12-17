"""Build a dataset by running a public project's own data builders at a pinned commit.

Some projects publish deterministic builders and the hashes of what they produce rather
than the data itself. For a registry entry with ``git`` and ``params.build``:

1. the project is checked out at the pinned commit under
   ``<data_root>/_downloads/metiscraft/git/``, verified by the commit id, and copied to a
   scratch tree, so the builders never write into the checkout;
2. each of ``params.build.steps`` runs unmodified in this Python environment with the
   Hugging Face Hub switched off. A wrapper (this module, run as
   ``python -I -m metiscraft.data.external <inputs.json> <script> [args...]``) answers the
   builders' ``datasets.load_dataset`` calls from prepared MetisCraft versions pinned at
   the same revisions and their ``AutoTokenizer.from_pretrained`` calls from verified
   weight directories, and refuses anything ``params.build.inputs`` does not declare. A
   tokenizer input may name the ``class`` the project's own transformers loaded it as,
   when ours resolves another one;
3. the outputs are accepted only when every hash published in ``params.build.verify``
   matches;
4. the built files matching the entry's ``files`` patterns are copied into ``raw/`` under
   their repository paths.
"""

from __future__ import annotations

import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import tempfile
from contextlib import suppress
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

from metiscraft.config import _read_json, _require
from metiscraft.data.fetch import FetchResult, copy_relative, download_root
from metiscraft.data.registry import DatasetEntry, get_entry
from metiscraft.data.store import read_sha256sums, sha256_file
from metiscraft.scaffold import new_directory

OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".h5", ".msgpack")
RECORDED_PACKAGES = ("datasets", "transformers", "tokenizers", "jinja2", "pyarrow")


class BuildError(RuntimeError):
    """An external build failed, or its outputs differ from the published hashes."""


_check = partial(_require, error=BuildError)


def git_source(entry: DatasetEntry) -> tuple[str, str]:
    """Clone URL and commit of ``git: <owner>/<repo>@<commit>`` (GitHub) or ``<url>@<commit>``."""
    where, _, commit = (entry.git or "").rpartition("@")
    if not where or len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError(f"{entry.name}: git must be <repo>@<full 40-character commit id>")
    return (where if "://" in where else f"https://github.com/{where}.git"), commit


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def checkout(entry: DatasetEntry, cache: Path) -> Path:
    """The pinned commit, checked out once under ``cache`` and never written to afterwards."""
    url, commit = git_source(entry)
    owner, repo = url.rstrip("/").removesuffix(".git").split("/")[-2:]
    dest = Path(cache) / f"{owner}__{repo}@{commit}"
    if not dest.exists():
        with new_directory(dest) as tmp:
            _git(tmp, "init", "-q")
            # 首次失败后尝试 HTTP/1.1。Retry once over HTTP/1.1.
            for options in ([], ["-c", "http.version=HTTP/1.1"]):
                try:
                    _git(tmp, *options, "fetch", "-q", "--depth", "1", url, commit)
                    break
                except subprocess.CalledProcessError as exc:
                    failure = exc.stderr.strip()
            else:
                raise BuildError(f"cannot fetch {url} at {commit}: {failure}")
            _git(tmp, "checkout", "-q", "--detach", "FETCH_HEAD")
    clean = _git(dest, "rev-parse", "HEAD") == commit and not _git(dest, "status", "--porcelain")
    _check(clean, f"{dest} is not a clean checkout of {commit}")
    return dest


def _copy_tokenizer(root: Path, dest: Path) -> None:
    """Copy a weight directory except the weights, checking each file against SHA256SUMS."""
    for rel, digest in read_sha256sums(root).items():
        if not rel.endswith(WEIGHT_SUFFIXES):
            # 校验构建器实际读取的副本，短拷贝同样报错。Verify the copy the builder will read.
            copy_relative(root, dest, rel)
            _check(sha256_file(dest / rel) == digest, f"{root / rel} does not match its SHA256SUMS")


def serve_inputs(
    entry: DatasetEntry, data_root: Path, models_root: Path | None, work: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The wrapper's configuration, and what to record about each declared input."""
    from metiscraft.data.prepare import prepare_dataset

    inputs = entry.params["build"].get("inputs", {})
    record: dict[str, Any] = {"datasets": {}, "tokenizers": {}}
    config: dict[str, Any] = {kind: {} for kind in record}
    config["cache_dir"] = str(work / "datasets-cache")
    for repo, name in inputs.get("datasets", {}).items():
        dep = get_entry(name)
        _check(dep.repo == repo, f"{entry.name}: input {repo} maps to {name}, which is {dep.repo}")
        version, revision = prepare_dataset(name, data_root), dep.revision
        config["datasets"][repo] = {"revision": revision, "path": str(version.raw_dir)}
        record["datasets"][repo] = dict(dataset=name, version=version.version, revision=revision)
    for repo, spec in inputs.get("tokenizers", {}).items():
        _check(models_root is not None, f"{entry.name}: tokenizer inputs need paths.models_root")
        spec = {"weights": spec} if isinstance(spec, str) else spec
        root = Path(models_root) / (rel := spec["weights"])
        source = _read_json(root / "SOURCE.json")
        actual = source.get("repo")
        _check(actual == repo, f"{entry.name}: {rel} holds {actual}, not {repo}")
        dest = work / "tokenizers" / repo.replace("/", "__")
        _copy_tokenizer(root, dest)
        identity = {"revision": source["revision"]}
        if "class" in spec:
            identity["class"] = spec["class"]
        config["tokenizers"][repo] = {"path": str(dest), **identity}
        record["tokenizers"][repo] = {"weights": rel, **identity}
    return config, record


def run_steps(steps: list[list[str]], tree: Path, config_path: Path, log_path: Path) -> None:
    env = {**os.environ, **OFFLINE}
    with open(log_path, "a", encoding="utf-8") as log:
        for step in steps:
            print("$", *step, file=log, flush=True)
            command = [sys.executable, "-I", "-m", __name__, str(config_path), *step]
            done = subprocess.run(command, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT)
            if done.returncode:
                tail = log_path.read_text(encoding="utf-8").splitlines()[-20:]
                error = f"step `{' '.join(step)}` exited with {done.returncode}:"
                raise BuildError("\n".join([error, *tail]))


def verify_outputs(source: Path, tree: Path, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare built files with the hashes the project published at the pinned commit.

    Each spec names a JSON ``manifest`` in the checkout and the ``key`` (dotted) of a table
    of hashes; the table maps paths under ``root``, or names listed in ``files``. A spec with
    ``required: false`` holds hashes the project records but does not claim to reproduce
    (say, intermediate files of its original build): they are compared and reported, and a
    difference does not fail the build.
    """
    rows = []
    for spec in specs:
        origin = {"manifest": spec["manifest"], "required": spec.get("required", True)}
        table = _read_json(source / origin["manifest"])
        for key in spec["key"].split("."):
            table = table[key]
        # 目录和显式文件映射都按发布名查摘要。Look up both layouts by published name.
        root = spec.get("root")
        pairs = ((k, f"{root}/{k}") for k in table) if "root" in spec else spec["files"].items()
        expected = {path: table[key] for key, path in pairs}
        for path, digest in expected.items():
            built = sha256_file(target) if (target := tree / path).is_file() else None
            rows.append({"file": path, "published": digest, "built": built, **origin})
    checked = [r for r in rows if r["required"]]
    _check(bool(checked), "params.build.verify lists no required published hashes")
    if wrong := [r["file"] for r in checked if r["built"] != r["published"]]:
        error = f"{len(wrong)} of {len(checked)} built files differ from the published hashes"
        raise BuildError(f"{error}: {', '.join(wrong)}")
    return rows


def keep_outputs(tree: Path, raw_dir: Path, patterns: list[str]) -> list[str]:
    """Copy the built files matching ``patterns`` into ``raw_dir`` under their repository paths."""
    kept = set()
    for pattern in patterns:
        matched = {p.relative_to(tree) for p in tree.glob(pattern) if p.is_file()}
        _check(bool(matched), f"the build produced nothing matching {pattern}")
        kept.update(matched)
    return sorted(copy_relative(tree, raw_dir, rel) for rel in kept)


def environment() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in RECORDED_PACKAGES:
        with suppress(metadata.PackageNotFoundError):
            found[name] = metadata.version(name)
    return found


def build(
    entry: DatasetEntry, data_root: Path, models_root: Path | None, work: Path
) -> dict[str, Any]:
    """Build in ``work`` (outputs stay in ``work/tree``) and verify; returns what to record."""
    spec = entry.params["build"]
    source = checkout(entry, download_root(data_root) / "git")
    work = Path(work)
    tree = shutil.copytree(source, work / "tree", ignore=shutil.ignore_patterns(".git"))
    config, inputs = serve_inputs(entry, data_root, models_root, work)
    config_path, log_path = work / "inputs.json", work / "build.log"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    steps = [list(map(str, step)) for step in spec["steps"]]
    run_steps(steps, tree, config_path, log_path)
    result = dict(steps=list(map(" ".join, steps)), inputs=inputs, environment=environment())
    result["verified"] = verify_outputs(source, tree, spec["verify"])
    result["log"] = log_path.read_text(encoding="utf-8")
    return result


def fetch_build(entry: DatasetEntry, data_root: Path, raw_dir: Path):
    """The fetcher for built entries: build beside the staging version, keep ``files``."""
    from metiscraft.config import resolve_paths

    with tempfile.TemporaryDirectory(prefix=".build-", dir=Path(raw_dir).parent.parent) as tmp:
        work = Path(tmp)
        result = build(entry, data_root, resolve_paths().models_root, work)
        files = keep_outputs(work / "tree", raw_dir, entry.files)
    verified, log = result["verified"], result.pop("log")
    # 多个文件可归属同一清单。Count required files before deduplicating manifests.
    manifests = [row["manifest"] for row in verified if row["required"]]
    result["verified"] = {"files": len(manifests), "manifests": sorted(set(manifests))}
    if reference := [row for row in verified if not row["required"]]:
        different = [r["file"] for r in reference if r["built"] != r["published"]]
        result["verified"]["reference"] = {"files": len(reference), "differ": different}
    evidence = {"build_verification.json": {"files": verified}, "build.log": log}
    return FetchResult(files, source={"build": result}, manifests=evidence)


def _serve(config: dict[str, Any]) -> None:
    """Answer the builders' Hub loads from the declared local copies, and refuse the rest."""

    def local(kind: str, name: Any, revision: str | None) -> dict[str, Any]:
        if (spec := config[kind].get(str(name))) is None:
            raise RuntimeError(f"{name} is not declared in params.build.inputs.{kind}")
        if revision not in (None, spec["revision"]):
            raise RuntimeError(f"{name}: asked for {revision}, registry pins {spec['revision']}")
        return spec

    with suppress(ImportError):
        import datasets

        load_dataset = partial(datasets.load_dataset, cache_dir=config["cache_dir"])

        def served_load_dataset(path, name=None, *args, revision=None, **kwargs):
            return load_dataset(local("datasets", path, revision)["path"], name, *args, **kwargs)

        datasets.load_dataset = served_load_dataset
    with suppress(ImportError):
        import transformers

        from_pretrained = transformers.AutoTokenizer.from_pretrained

        def served_from_pretrained(name, *args, revision=None, local_files_only=None, **kwargs):
            spec = local("tokenizers", name, revision)
            named = spec.get("class")
            load = getattr(transformers, named).from_pretrained if named else from_pretrained
            return load(spec["path"], *args, **kwargs)

        transformers.AutoTokenizer.from_pretrained = served_from_pretrained


def _main(argv: list[str]) -> None:
    script = Path(argv[1]).resolve()
    _serve(_read_json(Path(argv[0])))
    sys.argv = [str(script), *argv[2:]]
    sys.path.insert(0, str(script.parent))  # as `python <script>` does, for sibling imports
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    _main(sys.argv[1:])
