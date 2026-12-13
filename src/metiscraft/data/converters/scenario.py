"""Vertical scenarios: turn a labelled dataset into business questions via a mapping table.

params:
  text_field, label_field: the source text and its class label
  questions: {name: {type, instructions, criteria, map | true_for}}
    choice: ``map`` sends each answer to the source labels it covers; every source label
            must land on exactly one answer, so a typo in the table is an error, not a gap.
    score:  ``map`` sends each level index ("0", "1", ...) to source labels, same rule.
    noul:   ``true_for`` lists the source labels whose answer is yes.

Each source row becomes one Jev request (all questions about the same text), so its
records share a group and always land in the same split.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from metiscraft.data.converters import Converter, ConverterContext, register
from metiscraft.data.converters.common import parquet_rows, provenance, split_labels
from metiscraft.data.jev import parse_questions, records_from_questions


def _table(
    qname: str, mapping: dict[str, list[str]], names: list[str], allowed: set[str]
) -> dict[str, str]:
    table: dict[str, str] = {}
    for answer, sources in mapping.items():
        if str(answer) not in allowed:
            raise ValueError(f"{qname}: answer {answer!r} is not one of its criteria")
        for source in sources:
            if source in table:
                raise ValueError(f"{qname}: source label {source!r} is mapped twice")
            table[source] = str(answer)
    missing = [n for n in names if n not in table]
    if missing:
        raise ValueError(f"{qname}: source labels without an answer: {missing}")
    return table


@register
class LabelMapping(Converter):
    name = "label_mapping"
    version = "2"

    def _plan(self, ctx: ConverterContext):
        p = ctx.entry.params
        names = split_labels(ctx, p["label_field"])
        questions: dict[str, dict[str, Any]] = {}
        rules: dict[str, dict[str, Any]] = {}
        for qname, spec in p["questions"].items():
            kind = spec["type"]
            jev: dict[str, Any] = {"type": kind, "instructions": spec["instructions"]}
            if kind in {"choice", "score"}:
                criteria = (dict if kind == "choice" else list)(spec["criteria"])
                jev["criteria"] = criteria
                answers = set(criteria) if kind == "choice" else set(map(str, range(len(criteria))))
                rules[qname] = _table(qname, spec["map"], names, answers)
            elif kind == "noul":
                true_for = set(spec.get("true_for", []))
                unknown = true_for - set(names)
                if unknown:
                    raise ValueError(
                        f"{qname}: true_for names unknown source labels {sorted(unknown)}"
                    )
                rules[qname] = {name: name in true_for for name in names}
            else:
                raise ValueError(f"{qname}: unsupported question type {kind!r}")
            questions[qname] = jev
        return names, parse_questions(questions), rules

    def iter_split(self, ctx: ConverterContext, split: str) -> Iterator[dict[str, Any]]:
        names, questions, rules = self._plan(ctx)
        task, p = ctx.entry.name, ctx.entry.params
        for i, row in enumerate(parquet_rows(ctx, split)):
            source = names[row[p["label_field"]]]
            gold = {name: {"label": rule[source]} for name, rule in rules.items()}
            base = provenance(ctx, self, split, i, "", extra={"source_label": source})
            for record in records_from_questions(
                row[p["text_field"]], *questions, task, f"{task}:{split}:{i}", gold, base
            ):
                yield record.model_dump(mode="json", exclude_none=True)
