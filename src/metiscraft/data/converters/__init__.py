"""Dataset converters: upstream split -> internal records (design §4.5).

A converter yields record dicts for one upstream split. It never decides roles
(train / calib / dev / test); that is the pipeline's job, driven by the registry.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from metiscraft.data.contract import Record
from metiscraft.data.registry import DatasetEntry
from metiscraft.registry import Registry

_Labels = dict[str, list[str]]


@dataclass
class ConverterContext:
    entry: DatasetEntry
    raw_dir: Path
    max_rows: int | None = None
    stats: Counter = field(default_factory=Counter)
    _labels: _Labels = field(default_factory=dict, init=False, repr=False, compare=False)


class Converter:
    name: str = ""
    version: str = "1"

    def __init_subclass__(cls, *, builtin: str | None = None, **kwargs: Any) -> None:
        # 仅显式命名的内置转换器自动注册。Only named built-ins register automatically.
        super().__init_subclass__(**kwargs)
        if builtin is not None:
            cls.name, cls.version = builtin, "2"
            register(cls)

    def iter_split(self, ctx: ConverterContext, split: str) -> Iterator[dict[str, Any]]:
        # 所有内置转换器共用封存格式。Keep serialization identical across built-in converters.
        for record in self.iter_records(ctx, split):
            yield record.model_dump(mode="json", exclude_none=True)

    def iter_records(self, ctx: ConverterContext, split: str) -> Iterator[Record]:
        raise NotImplementedError


CONVERTERS: Registry[type[Converter]] = Registry("converter")


def register(cls: type[Converter]) -> type[Converter]:
    return CONVERTERS.register(cls.name)(cls)


def get_converter(name: str) -> Converter:
    from metiscraft.data.converters import classification, jev_sets, scenario, tev1  # noqa: F401

    return CONVERTERS.get(name)()
