"""Load the data registry shipped with the package (``registry.yaml``)."""

from __future__ import annotations

from functools import cache
from importlib import resources
from typing import Any, Literal

from pydantic import Field

from metiscraft.config import _read_yaml, _require, _Strict
from metiscraft.data.store import ROLES, SplitRole

SPLIT_KEYS = ("train", "val", *ROLES[1:])


class DatasetEntry(_Strict):
    name: str
    tier: Literal["must", "optional", "eval_only"]
    hf: str | None = None
    git: str | None = None
    config: str | None = None
    files: list[str] = Field(default_factory=list)
    extra_sources: dict[str, str] = Field(default_factory=dict)
    judgment: str | list[str]
    converter: str | None = None
    license: str
    terms: list[str] = Field(default_factory=list)
    splits: dict[Literal[SplitRole, "val"], str] = Field(default_factory=dict)
    lineage: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    carve_fraction: float = 0.05
    deduplicate_calibration: bool = False

    @property
    def repo(self) -> str:
        if not self.hf:
            raise ValueError(f"{self.name} has no Hugging Face source")
        return self.hf.partition("@")[0]

    @property
    def revision(self) -> str:
        _, separator, revision = (self.hf or self.git or "").partition("@")
        _require(bool(separator), f"{self.name} has no pinned revision")
        return revision

    @property
    def default_version(self) -> str:
        return f"rev-{self.revision[:8]}" + ("-calib-v2" if self.deduplicate_calibration else "")

    @property
    def judgments(self) -> list[str]:
        return [self.judgment] if isinstance(self.judgment, str) else list(self.judgment)


@cache
def load_registry() -> dict[str, DatasetEntry]:
    raw = _read_yaml(resources.files("metiscraft.data").joinpath("registry.yaml"))["datasets"]
    return {name: DatasetEntry(name=name, **body) for name, body in raw.items()}


def get_entry(name: str) -> DatasetEntry:
    registry = load_registry()
    if name not in registry:
        raise KeyError(f"unknown dataset {name!r}; known: {', '.join(sorted(registry))}")
    return registry[name]
