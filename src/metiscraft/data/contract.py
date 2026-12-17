"""The internal record contract: one JSONL row per question (design §4.3).

Labels by judgment type:
  noul         -> bool
  choice       -> option id, or None when ``allow_null`` and the answer is "none of these"
  score        -> level index, starting at 0
  multi_label  -> list of positive candidate ids
``soft`` holds probabilities aligned with the targets (see ``Record.target_size``).
"""

from __future__ import annotations

import hashlib
import math
import unicodedata
from json import dumps
from typing import Any, Literal, get_args

from pydantic import Field, ValidationInfo, model_validator

from metiscraft.config import _require, _Strict

JudgmentType = Literal["noul", "choice", "score", "multi_label"]
JUDGMENT_TYPES: tuple[str, ...] = get_args(JudgmentType)
MAX_CHOICE_OPTIONS = 255
MAX_SCORE_LEVELS = 10
NULL_OPTION_ID = "__null__"
HASH_VERSION = "nfkc-lower-ws-sha256-v1"


class Option(_Strict):
    id: str
    text: str | None = None


def _unique_ids(items: list[Option], what: str) -> set[str]:
    ids = {item.id for item in items}
    _require(len(ids) == len(items), f"{what} ids must be unique")
    return ids


class Question(_Strict):
    type: JudgmentType
    options: list[Option] | None = None
    levels: list[Option] | None = None
    criteria: dict[str, str] | None = None
    allow_null: bool = False

    @model_validator(mode="after")
    def _check(self) -> Question:
        kind = self.type
        _require(kind == "choice" or self.options is None, f"a {kind} question takes no options")
        if kind == "choice":
            options, limit = self.options or [], MAX_CHOICE_OPTIONS
            _require(bool(options), "a choice question needs options")
            _require(len(options) <= limit, f"a choice question takes at most {limit} options")
            if NULL_OPTION_ID in _unique_ids(options, "option"):
                raise ValueError(f"option id {NULL_OPTION_ID!r} is reserved for the null answer")
        _require(kind == "score" or self.levels is None, f"a {kind} question takes no levels")
        if kind == "score":
            levels, limit = self.levels or [], MAX_SCORE_LEVELS
            _require(1 <= len(levels) <= limit, f"a score question needs 1-{limit} levels")
            _unique_ids(levels, "level")
        if self.criteria is not None and kind != "noul":
            raise ValueError("criteria are only for noul; choice and score carry options or levels")
        _require(not self.allow_null or kind == "choice", "allow_null is only for choice")
        return self


class Input(_Strict):
    query: str
    context: dict[str, Any] | None = None

    @classmethod
    def _from_state(cls, query: str, state: Any) -> Input:
        """统一保留原始状态的结构。Keep the original state structure across converters."""
        return cls(query=query, context={"state": state})


class Group(_Strict):
    id: str
    split_key: str | None = None


class Supervision(_Strict):
    kind: JudgmentType
    labels: bool | int | str | list[str] | None = None
    soft: list[float] | None = None
    # 保留旧记录的空标志，新记录可明确标注。Explicit flags survive exclude_none serialization.
    has_hard_label: bool | None = Field(default=None, strict=True)


class Provenance(_Strict):
    dataset: str
    source: str | None = None
    config: str | None = None
    split: str | None = None
    index: int | str | None = None
    converter: str
    converter_version: str
    input_hash: str
    label_form: str = "hard"
    teacher: dict[str, Any] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def _options(record: Record):
    """监督与提示词共用原始候选顺序。Share the source option order across targets and prompts."""
    q = record.question
    return q.options or q.levels or record.candidates or ()


class Record(_Strict):
    id: str
    task_id: str
    input: Input
    question: Question
    candidates: list[Option] | None = None
    group: Group | None = None
    supervision: Supervision | None = None
    provenance: Provenance | None = None

    def hard_label_status(self) -> bool | None:
        sup, q = self.supervision, self.question
        if sup is None:
            return False
        return hard_label_status(
            q.type, sup.labels, sup.soft, allow_null=q.allow_null, declared=sup.has_hard_label
        )

    def target_size(self) -> int:
        return 1 if self.question.type == "noul" else len(_options(self)) + self.question.allow_null

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> Record:
        q, sup = self.question, self.supervision
        multi = q.type == "multi_label"
        _require(multi or self.candidates is None, "candidates are only for multi_label questions")
        if multi:
            _require(bool(self.candidates), "a multi_label question needs candidates")
            candidate_ids = _unique_ids(self.candidates or [], "candidate")
        if sup is None:
            return self
        _require(sup.kind == q.type, "supervision.kind must equal question.type")
        soft, labels = sup.soft, sup.labels
        if soft is not None:
            n, expected = len(soft), self.target_size()
            _require(n == expected, f"soft has {n} entries, expected {expected}")
            _require(all(0.0 <= p <= 1.0 for p in soft), "soft probabilities must lie in [0, 1]")
            if q.type in {"choice", "score"} and abs(math.fsum(soft) - 1.0) > 1e-6:
                raise ValueError("choice/score soft probabilities must sum to 1 (tolerance 1e-6)")

        # 仅新导入时区分显式空选项与未提供的标签，保留历史记录的歧义。
        # Infer explicit nulls only when importing fresh rows, preserving legacy ambiguity.
        if info.context == "local_import" and sup.has_hard_label is None:
            hard_null = q.allow_null and "labels" in sup.model_fields_set
            sup.has_hard_label = labels is not None or hard_null
        if sup.has_hard_label is False:
            if soft is None or labels is not None:
                raise ValueError("has_hard_label=false requires soft and no hard label")
        elif labels is None:
            soft_only = soft is not None and sup.has_hard_label is None
            _require(q.allow_null or soft_only, "supervision needs labels or soft")
        elif q.type == "noul":
            _require(isinstance(labels, bool), "noul labels must be true or false")
        elif q.type == "choice":
            # 首次匹配即可，避免再次分配集合。Stop at the first match without a second set.
            if not isinstance(labels, str) or labels not in (o.id for o in q.options or []):
                raise ValueError(f"choice label {labels!r} is not an option id")
        elif q.type == "score":
            if isinstance(labels, bool) or not isinstance(labels, int):
                raise ValueError("score labels must be a level index")
            _require(0 <= labels < self.target_size(), f"score label {labels} is out of range")
        elif multi:
            if not isinstance(labels, list) or any(not isinstance(x, str) for x in labels):
                raise ValueError("multi_label labels must be a list of candidate ids")
            if unknown := set(labels) - candidate_ids:
                raise ValueError(f"multi_label labels are not candidates: {sorted(unknown)}")
        return self


def hard_label_status(
    kind: str,
    labels: Any,
    soft: list[float] | None,
    *,
    allow_null: bool = False,
    declared: bool | None = None,
) -> bool | None:
    """Whether hard gold is known; None is an irrecoverably ambiguous legacy null.

    Old writers omitted None values. A null-capable choice with soft supervision
    therefore cannot tell an explicit hard null from absent hard supervision.
    """
    if declared is not None:
        return declared
    if labels is None and kind == "choice" and allow_null:
        return True if soft is None else None
    return labels is not None  # False 和 [] 也是标签。False and [] are valid labels.


def as_text(value: Any) -> str:
    """请求与哈希共用确定的 JSON 键顺序。Use the same key order in requests and hashes."""
    return value if isinstance(value, str) else dumps(value, ensure_ascii=False, sort_keys=True)


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def content_hash(*parts: Any) -> str:
    """Hash of the judged input, used for deduplication (design §4.6)."""
    text = "\x1f".join(normalize_text(as_text(part)) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_record(row: dict[str, Any]) -> Record:
    return Record.model_validate(row)
