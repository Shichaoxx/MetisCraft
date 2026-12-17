"""Jev typed-decision format <-> internal records (design §4.4).

Official request (OpenAPI 0.2.0)::

    {"model": "...", "state": <string | object | array>,
     "questions": {"<name>": {"type": ..., "instructions": ..., "criteria": ...}}}

- choice: ``criteria`` is an object mapping option names to descriptions (1-255 entries);
- score:  ``criteria`` is an array of level descriptions; the position is the score (1-10);
- noul:   ``criteria`` is optional, ``{"true": ..., "false": ...}``;
- box:    image localisation, not read in v0.1.

One request becomes one record per question; all records of a request share a group, so
they always land in the same split. ``model`` is not required when reading datasets.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from metiscraft import _require
from metiscraft.data import contract
from metiscraft.data.contract import Option, Question, Record, Supervision, as_text

SUPPORTED_TYPES = ("noul", "choice", "score")


class JevFormatError(ValueError):
    """A request or gold answer does not follow the Jev typed-decision format."""


_check = partial(_require, error=JevFormatError)


def question_from_jev(name: str, spec: dict[str, Any]) -> Question:
    kind, criteria = spec.get("type"), spec.get("criteria")
    prefix = f"question {name!r}:"
    _check(kind in SUPPORTED_TYPES, f"{prefix} type {kind!r} is not supported")
    if kind == "noul":
        if criteria is not None:
            _check(isinstance(criteria, dict), f"{prefix} noul criteria must be an object")
            criteria = {str(k).lower(): as_text(v) for k, v in criteria.items()}
        return Question(type=kind, criteria=criteria)
    choice = kind == "choice"
    expected = "an object mapping option names to descriptions" if choice else "a non-empty array"
    valid = isinstance(criteria, dict if choice else list) and bool(criteria)
    _check(valid, f"{prefix} {kind} criteria must be {expected}")
    # 等级使用位置作编号，单选保留上游选项名。Use positions for scores and names for choices.
    items = criteria.items() if choice else enumerate(criteria)
    options = [Option(id=str(k), text=None if v in (None, "") else as_text(v)) for k, v in items]
    return Question(type=kind, options=options) if choice else Question(type=kind, levels=options)


def parse_request(request: dict[str, Any]) -> tuple[Any, dict[str, Question], dict[str, str]]:
    _check("state" in request, "a request needs a state")
    return request["state"], *parse_questions(request.get("questions"))


def parse_questions(questions: Any) -> tuple[dict[str, Question], dict[str, str]]:
    if not isinstance(questions, dict) or not questions:
        raise JevFormatError("a request needs a non-empty questions object")
    parsed, instructions = {}, {}
    for name, spec in questions.items():
        _check(isinstance(spec, dict), f"question {name!r} must be an object")
        parsed[name] = question_from_jev(name, spec)
        instructions[name] = as_text(spec.get("instructions", ""))
    return parsed, instructions


def supervision_from_gold(question: Question, gold: dict[str, Any]) -> Supervision:
    """Preserve explicit hard gold; probabilities alone never invent hard truth."""
    kind, probs = question.type, gold.get("probabilities")
    has_label, label = "label" in gold, gold.get("label")
    if kind == "noul":
        p = gold.get("probability_true", gold.get("probability"))
        if p is None and isinstance(probs, dict):
            p = probs.get("true")
        _check(has_label or p is not None, "noul gold needs a label or probability_true")
        if has_label and not isinstance(label, bool):
            text = label.strip().lower() if isinstance(label, str) else None
            _check(text in ("true", "false"), "noul gold label must be a boolean or true/false")
            label = text == "true"
        soft = None if p is None else [float(p)]
    else:
        answers = question.options or question.levels or []
        soft = [float(probs.get(o.id, 0.0)) for o in answers] if isinstance(probs, dict) else None
        _check(has_label or soft is not None, f"{kind} gold needs a label or probabilities")
        if kind == "choice":
            label = None if label is None else str(label)
        elif has_label:
            error = "score gold label must be an integer level index"
            _check(isinstance(label, (int, str)) and not isinstance(label, bool), error)
            try:
                label = int(label)
            except ValueError as exc:
                raise JevFormatError(error) from exc
    return Supervision(has_hard_label=has_label, kind=kind, labels=label, soft=soft)


def request_to_records(
    request: dict[str, Any],
    *,
    task_id: str,
    request_id: str,
    gold: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> list[Record]:
    return records_from_questions(*parse_request(request), task_id, request_id, gold, provenance)


def records_from_questions(
    state, questions, instructions, task_id, request_id, gold, provenance
) -> list[Record]:
    """允许同一划分的样本复用已解析的题目。Reuse parsed questions within a split."""
    input_hash = contract.content_hash(state) if provenance is not None else None
    records = []
    for name, question in sorted(questions.items()):
        sup = supervision_from_gold(question, gold[name]) if gold and name in gold else None
        prov: dict[str, Any] | None = None
        if provenance is not None:
            extra = {**provenance.get("extra", {}), "question_name": name}
            prov = {**provenance, "input_hash": input_hash, "extra": extra}
        fields: dict[str, Any] = dict(id=f"{request_id}:{name}", task_id=task_id, question=question)
        fields["input"] = contract.Input._from_state(instructions[name], state)
        fields["group"] = contract.Group(id=request_id, split_key=request_id)
        records.append(Record.model_validate(dict(fields, supervision=sup, provenance=prov)))
    return records


def question_to_jev(question: Question, instructions: str) -> dict[str, Any]:
    spec: dict[str, Any] = {"type": question.type}
    if instructions:
        spec["instructions"] = instructions
    if question.type == "choice":
        spec["criteria"] = {o.id: o.text or "" for o in question.options or []}
    elif question.type == "score":
        spec["criteria"] = [lv.text or "" for lv in question.levels or []]
    elif question.criteria:
        spec["criteria"] = dict(question.criteria)
    return spec
