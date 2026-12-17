"""Converters for Jev-style typed-decision datasets (field mapping: research/datasets.md §4)."""

from __future__ import annotations

import json
from collections.abc import Iterator

from pydantic import ValidationError

from metiscraft.data.contract import Option, Question, Record, Supervision, content_hash
from metiscraft.data.converters import Converter, ConverterContext, common
from metiscraft.data.converters import register as register
from metiscraft.data.jev import request_to_records


class JevRequests(Converter, builtin="jev_requests"):
    """LocalLLaMA typed-decisions: one row = one official request with several questions."""

    def iter_records(self, ctx: ConverterContext, split: str) -> Iterator[Record]:
        teacher = {"id": "undisclosed", "license": "unknown"}
        details = dict(label_form="soft_teacher_mean3", teacher=teacher)
        for row in common.parquet_rows(ctx, split):
            request = {key: json.loads(row[key]) for key in ("state", "questions")}
            extra = {"workflow": row.get("workflow")}
            gold = json.loads(row["gold"]) if row.get("gold") else None
            origin = common.provenance(ctx, self, split, row["id"], "", extra=extra, **details)
            task = f"{ctx.entry.name}/{row.get('workflow', 'all')}"
            ids = dict(task_id=task, request_id=f"{ctx.entry.name}:{row['id']}")
            yield from request_to_records(request, **ids, gold=gold, provenance=origin)


def _flat_question(kind: str, options: list[str], target: list[float], parse_described: bool):
    """软标签不生成硬标签，跳过不支持的题目。Keep soft-only labels and skip unsupported rows."""
    if kind == "noul":
        return Question(type="noul"), None, [target[-1]]
    if kind == "score":
        return Question(type="score", levels=common.numbered_options(options)), None, target
    if kind != "choice":
        return None
    if parse_described:
        opts = [Option(id=n, text=d or None) for n, _, d in (o.partition(": ") for o in options)]
        if len({o.id for o in opts}) != len(opts):
            opts = common.numbered_options(options)
    elif len(set(options)) != len(options):
        return None
    else:
        opts = [Option(id=o) for o in options]
    return Question(type="choice", options=opts), None, target


class _FlatRows(Converter):
    """Shared logic for datasets with one question per row."""

    parse_described = False

    extra_fields: tuple[str, ...] = ()

    def iter_records(self, ctx: ConverterContext, split: str) -> Iterator[Record]:
        key = "train_filter" if split == ctx.entry.splits.get("train") else "eval_filter"
        rules = ctx.entry.params.get(key) or {}
        for i, row in enumerate(common.parquet_rows(ctx, split)):
            if any(row.get(field) not in allowed for field, allowed in rules.items()):
                ctx.stats[f"{split}:filtered"] += 1
                continue
            target, options = list(map(float, row["target"])), row["options"] or []
            try:
                built = _flat_question(row["kind"], options, target, self.parse_described)
            except ValidationError:
                built = None
            if built is None:
                ctx.stats[f"{split}:unsupported"] += 1
                continue
            q, _, soft = built
            state = json.loads(row["state_json"]) if self.parse_described else row["state"]
            extra = {key: row.get(key) for key in ("source", *self.extra_fields)}
            index = row.get("original_line_number", row.get("source_index", i))
            sha = content_hash(state)
            origin = common.provenance(ctx, self, split, index, sha, label_form="soft", extra=extra)
            sup = Supervision(has_hard_label=False, kind=q.type, soft=soft)
            yield common.sourced_record(ctx, row, state, q, sup, origin, split_key=row["group_id"])


class OpenJev(_FlatRows, builtin="open_jev"):
    """Open-Jev: options are "name: description" strings; noul targets are [p_no, p_yes]."""

    parse_described = True


class TasksourceJev(_FlatRows, builtin="tasksource_jev"):
    """tasksource-jev 提供裸选项名和单值概率。Bare names and a single noul probability."""

    extra_fields = ("variant", "license", "license_use", "example_id")
