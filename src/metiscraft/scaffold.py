"""一次性发布新目录与示例工程。Stage new directories and export packaged examples."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import resources
from os.path import lexists
from pathlib import Path
from tempfile import TemporaryDirectory

from metiscraft import _require


@contextmanager
def new_directory(destination: Path):
    """所有文件写完后才发布目录。Publish the directory only after every write succeeds."""
    _require(not lexists(destination), destination, FileExistsError)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        yield Path(tmp)
        _require(not lexists(destination), destination, FileExistsError)
        Path(tmp).rename(destination)


def init_project(directory: Path, template: str = "quickstart") -> Path:
    """Copy a bundled template into a new directory; never overwrite existing work."""
    _require(template == "quickstart", f"unknown template {template!r}; available: quickstart")
    source = resources.files("metiscraft").joinpath("templates").joinpath(template)
    destination = Path(directory)

    with new_directory(destination) as stage:
        # 示例均为顶层文件，跳过运行生成的缓存目录。Skip caches in the flat template.
        for item in source.iterdir():
            if item.is_file():
                (stage / item.name).write_bytes(item.read_bytes())
    return destination
