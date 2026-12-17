"""Tev1 decision records -> internal records.

Tev1 writes one lettered single-choice task per row: ``state``, ``question``, ``options``
(``label``, ``key``, ``description``), the gold letter ``answer`` and its ``answer_key``.
Options keep Tev1's order, so its prompt can be rendered again byte for byte. Rows of
kind ``score`` (SST-5) become score questions with the levels in their canonical order;
the others, BoolQ included (Tev1 shows it as two lettered options), become choice
questions. Upstream split names are build paths such as ``new-v1/train``, read from
``raw/data/<build>/records/<split>.jsonl``.
"""

from __future__ import annotations

import string
from collections.abc import Iterator
from typing import Any

from metiscraft.data.contract import Option, Question, Record, Supervision, content_hash
from metiscraft.data.converters import Converter, ConverterContext
from metiscraft.data.converters import register as register
from metiscraft.data.converters.common import provenance, sourced_record
from metiscraft.data.store import read_jsonl


class Tev1Records(Converter, builtin="tev1"):
    def iter_records(self, ctx: ConverterContext, split: str) -> Iterator[Record]:
        build, _, part = split.rpartition("/")
        path = ctx.raw_dir / "data" / build / "records" / f"{part}.jsonl"
        for row in read_jsonl(path, ctx.max_rows):
            ctx.stats[f"{split} {row['source']}"] += 1
            yield self.record(ctx, split, row)

    def record(self, ctx: ConverterContext, split: str, row: dict[str, Any]) -> Record:
        raw = row["options"]
        letters = [o["label"] for o in raw]
        if letters != list(string.ascii_uppercase[: len(letters)]):
            raise ValueError(f"{row['id']}: options are not lettered A, B, ... in order")
        keys, index = [o["key"] for o in raw], letters.index(row["answer"])
        if keys[index] != row["answer_key"]:
            raise ValueError(f"{row['id']}: answer {row['answer']} is not {row['answer_key']}")
        options = [Option(id=o["key"], text=o["description"]) for o in raw]
        # 等级位置等于字母顺序；单选保留原始键。Scores use positions, choices use source keys.
        if row["kind"] == "score":
            question, label = Question(type="score", levels=options), index
        else:
            question, label = Question(type="choice", options=options), row["answer_key"]
        extra = dict(tev1_source=row["source"], tev1_kind=row["kind"])
        extra.update(answer_letter=row["answer"], token_count=row.get("token_count"))
        state = row["state"]
        origin = provenance(ctx, self, split, row["id"], content_hash(state), extra=extra)
        supervision = Supervision(has_hard_label=True, kind=question.type, labels=label)
        return sourced_record(ctx, row, state, question, supervision, origin)
