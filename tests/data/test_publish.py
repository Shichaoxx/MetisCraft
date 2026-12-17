"""数据版本发布与中断恢复。Dataset publication and interrupted writes."""

import errno
import json
import shutil
from pathlib import Path

import pytest

from metiscraft.data.store import DatasetVersion, IntegrityError, list_versions, resolve_version


def publish(target, staging_parent, value):
    with target.staging(staging_parent) as stage:
        (stage.raw_dir / "input").write_text(value)
        stage.write_splits(
            {"train": [{"source": value}], "test": [{"source": "held out"}]},
            {"train": "input", "test": "holdout"},
            {"extra.log": "built\n", "report.json": {"train": 1}},
            tier="local",
        )


@pytest.fixture
def target(tmp_path):
    return DatasetVersion(tmp_path / "data" / "tickets" / "v1")


def test_staged_metadata_and_manifests(target):
    publish(target, None, "training")
    assert target.verify() == 8
    assert target.meta()["name"] == "tickets"
    assert target.meta()["version"] == "v1"
    assert target.meta()["splits"]["test"] == {
        "from": "holdout",
        "rows": 1,
        "file": "derived/eval_only/test.jsonl",
    }
    assert (target.manifests_dir / "extra.log").read_text() == "built\n"
    assert json.loads((target.manifests_dir / "report.json").read_text()) == {"train": 1}
    for name, role in (("algorithm_input", "train"), ("eval_only", "test")):
        manifest = json.loads((target.manifests_dir / f"{name}.json").read_text())
        assert manifest["files"] == [target.meta()["splits"][role]["file"]]


@pytest.fixture
def cross_device(tmp_path, monkeypatch):
    # 同盘模拟跨盘改名失败，避免依赖具体挂载。Emulate a cross-device rename.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    rename = Path.rename

    def move(path, destination):
        if path.is_relative_to(scratch):
            raise OSError(errno.EXDEV, "cross-device rename")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", move)
    return scratch


@pytest.mark.parametrize("failure", ["interrupted", "corrupt"])
def test_cross_device_copy_failure_can_retry(target, cross_device, monkeypatch, failure):
    copy = shutil.copytree

    def failed_copy(src, dst, *args, **kwargs):
        result = copy(src, dst, *args, **kwargs)
        if src.name == target.version:
            assert not target.root.exists()
            assert list_versions(target.root.parent.parent, "tickets") == []
            if failure == "interrupted":
                raise InterruptedError("cancelled")
            (dst / "raw/input").write_text("damaged")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copytree", failed_copy)
        error = InterruptedError if failure == "interrupted" else IntegrityError
        with pytest.raises(error):
            publish(target, cross_device, "original")
    assert not list(target.root.parent.iterdir())
    assert not list(cross_device.iterdir())
    publish(target, cross_device, "original")
    version = resolve_version(target.root.parent.parent, "tickets")
    assert version.verify() > 0 and version.load("train") == [{"source": "original"}]


def test_racing_publish_preserves_first_complete_version(target):
    with pytest.raises(FileExistsError), target.staging() as slow:
        slow.write_splits({"train": [{"source": "late"}]}, {"train": "input"}, {})
        publish(target, None, "winner")
    assert target.verify() > 0
    assert target.load("train") == [{"source": "winner"}]
    assert list(target.root.parent.iterdir()) == [target.root]


def test_no_fallback_on_other_rename_failures(target, monkeypatch):
    def fail(*args):
        raise PermissionError(errno.EACCES, "read-only destination")

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(PermissionError):
        publish(target, None, "test")
    assert not list(target.root.parent.iterdir())


def test_manifest_cannot_write_outside_staging(target, tmp_path):
    victim = tmp_path / "untouched"
    victim.write_text("keep")
    with pytest.raises(ValueError, match="manifest file name"), target.staging() as stage:
        stage.write_splits({}, {}, {str(victim): "overwritten"})
    assert victim.read_text() == "keep"
    assert not target.root.exists()


def test_invalid_files_do_not_publish(target):
    with pytest.raises(IntegrityError, match="symlink"), target.staging() as stage:
        stage.write_splits({"train": []}, {"train": "input"}, {})
        (stage.raw_dir / "link").symlink_to(stage.meta_path)
    assert not target.root.exists()


def test_duplicate_checksums_are_rejected(target):
    publish(target, None, "test")
    sums = target.root / "SHA256SUMS"
    sums.write_text(sums.read_text() * 2)
    with pytest.raises(IntegrityError, match="duplicate entry"):
        target.verify()


def test_iter_rows_supports_lazy_limits_and_matches_load(target):
    publish(target, None, "first")
    assert list(target.iter_rows("train")) == target.load("train")
    rows = target.iter_rows("train")
    with target.split_path("train").open("a") as stream:
        stream.write("invalid\n")
    assert next(rows) == {"source": "first"}
    with pytest.raises(json.JSONDecodeError):
        next(rows)
    assert list(target.iter_rows("train", limit=1)) == [{"source": "first"}]
    with pytest.raises(FileNotFoundError, match="tickets@v1 has no dev split"):
        target.iter_rows("dev")


def test_inventory_refuses_special_files(tmp_path):
    import os

    from metiscraft.data.store import list_files

    if not hasattr(os, "mkfifo"):
        pytest.skip("named pipes are unavailable")
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(IntegrityError, match="regular files"):
        list_files(tmp_path)


def test_version_listing_skips_internal_and_unfinished_directories(target):
    root = target.root.parent
    for version in ("z", ".pending", "_private", "v2", "v10", "a"):
        directory = root / version
        directory.mkdir(parents=True)
        (directory / "dataset.yaml").write_text("status: ready\n")
    (root / "incomplete").mkdir()
    (root / "invalid" / "dataset.yaml").mkdir(parents=True)
    versions = list_versions(root.parent, root.name)
    assert [v.version for v in versions] == ["a", "v10", "v2", "z"]
