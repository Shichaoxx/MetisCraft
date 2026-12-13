"""Converters for Jev-style typed-decision datasets (field mapping: research/datasets.md §4)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from pydantic import ValidationError

from metiscraft.data.contract import Option, Question, Supervision, content_hash
from metiscraft.data.converters import Converter, ConverterContext, register
from metiscraft.data.converters.common import parquet_rows, provenance, sourced_record
from metiscraft.data.jev import request_to_records


@register
class JevRequests(Converter):
    """LocalLLaMA typed-decisions: one row = one official request with several questions."""

    name = "jev_requests"
    version = "2"

    def iter_split(self, ctx: ConverterContext, split: str) -> Iterator[dict[str, Any]]:
        for row in parquet_rows(ctx, split):
            request = {"state": json.loads(row["state"]), "questions": json.loads(row["questions"])}
            gold = json.loads(row["gold"]) if row.get("gold") else None
            base = provenance(
                ctx,
                self,
                split,
                row["id"],
                "",
                label_form="soft_teacher_mean3",
                teacher={"id": "undisclosed", "license": "unknown"},
                extra={"workflow": row.get("workflow")},
            )
            records = request_to_records(
                request,
                task_id=f"{ctx.entry.name}/{row.get('workflow', 'all')}",
                request_id=f"{ctx.entry.name}:{row['id']}",
                gold=gold,
                provenance=base,
            )
            for record in records:
                yield record.model_dump(mode="json", exclude_none=True)


def _flat_question(kind: str, options: list[str], target: list[float], parse_described: bool):
    """软标签不生成硬标签，跳过不支持的题目。Keep soft-only labels and skip unsupported rows."""
    if kind == "noul":
        return Question(type="noul"), None, [target[-1]]
    if kind == "score":
        levels = [Option(id=str(i), text=o) for i, o in enumerate(options)]
        return Question(type="score", levels=levels), None, target
    if kind != "choice":
        return None
    if parse_described:
        opts = [Option(id=n, text=d or None) for n, _, d in (o.partition(": ") for o in options)]
        if len({o.id for o in opts}) != len(opts):
            opts = [Option(id=str(i), text=o) for i, o in enumerate(options)]
    else:
        if len(set(options)) != len(options):
            return None
        opts = [Option(id=o) for o in options]
    return Question(type="choice", options=opts), None, target


class _FlatRows(Converter):
    """Shared logic for datasets with one question per row."""

    version = "2"

    parse_described = False

    extra_fields: tuple[str, ...] = ()

    def iter_split(self, ctx: ConverterContext, split: str) -> Iterator[dict[str, Any]]:
        key = "train_filter" if split == ctx.entry.splits.get("train") else "eval_filter"
        rules = ctx.entry.params.get(key) or {}
        for i, row in enumerate(parquet_rows(ctx, split)):
            if any(row.get(field) not in allowed for field, allowed in rules.items()):
                ctx.stats[f"{split}:filtered"] += 1
                continue
            target = [float(x) for x in row["target"]]
            try:
                built = _flat_question(
                    row["kind"], list(row["options"] or []), target, self.parse_described
                )
            except ValidationError:
                built = None
            if built is None:
                ctx.stats[f"{split}:unsupported"] += 1
                continue
            question, _, soft = built
            state = json.loads(row["state_json"]) if self.parse_described else row["state"]
            extra = {key: row.get(key) for key in ("source", *self.extra_fields)}
            index = row.get("original_line_number", row.get("source_index", i))
            origin = provenance(
                ctx, self, split, index, content_hash(state), label_form="soft", extra=extra
            )
            supervision = Supervision(has_hard_label=False, kind=question.type, soft=soft)
            record = sourced_record(
                ctx, row, state, question, supervision, origin, split_key=row["group_id"]
            )
            yield record.model_dump(mode="json", exclude_none=True)


@register
class OpenJev(_FlatRows):
    """Open-Jev: options are "name: description" strings; noul targets are [p_no, p_yes]."""

    name = "open_jev"
    parse_described = True


@register
class TasksourceJev(_FlatRows):
    """tasksource-jev 提供裸选项名和单值概率。Bare names and a single noul probability."""

    name = "tasksource_jev"
    extra_fields = ("variant", "license", "license_use", "example_id")
