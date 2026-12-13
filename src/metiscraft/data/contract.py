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
import json
import math
import unicodedata
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

JudgmentType = Literal["noul", "choice", "score", "multi_label"]
JUDGMENT_TYPES: tuple[str, ...] = get_args(JudgmentType)
MAX_CHOICE_OPTIONS = 255
MAX_SCORE_LEVELS = 10
NULL_OPTION_ID = "__null__"
HASH_VERSION = "nfkc-lower-ws-sha256-v1"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Option(_Strict):
    id: str
    text: str | None = None


def _unique_ids(items: list[Option], what: str) -> set[str]:
    ids = {item.id for item in items}
    if len(ids) != len(items):
        raise ValueError(f"{what} ids must be unique")
    return ids


class Question(_Strict):
    type: JudgmentType
    options: list[Option] | None = None
    levels: list[Option] | None = None
    criteria: dict[str, str] | None = None
    allow_null: bool = False

    @model_validator(mode="after")
    def _check(self) -> Question:
        if self.type == "choice":
            if not self.options:
                raise ValueError("a choice question needs options")
            if len(self.options) > MAX_CHOICE_OPTIONS:
                raise ValueError(f"a choice question takes at most {MAX_CHOICE_OPTIONS} options")
            if NULL_OPTION_ID in _unique_ids(self.options, "option"):
                raise ValueError(f"option id {NULL_OPTION_ID!r} is reserved for the null answer")
        elif self.options is not None:
            raise ValueError(f"a {self.type} question takes no options")
        if self.type == "score":
            if not self.levels or len(self.levels) > MAX_SCORE_LEVELS:
                raise ValueError(f"a score question needs 1-{MAX_SCORE_LEVELS} levels")
            _unique_ids(self.levels, "level")
        elif self.levels is not None:
            raise ValueError(f"a {self.type} question takes no levels")
        if self.criteria is not None and self.type != "noul":
            raise ValueError("criteria are only for noul; choice and score carry options or levels")
        if self.allow_null and self.type != "choice":
            raise ValueError("allow_null is only for choice")
        return self


class Input(_Strict):
    query: str
    context: dict[str, Any] | None = None


class Group(_Strict):
    id: str
    split_key: str | None = None


class Supervision(_Strict):
    kind: JudgmentType
    labels: bool | int | str | list[str] | None = None
    soft: list[float] | None = None
    # None preserves legacy records; explicit flags survive exclude_none serialization.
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
        q = self.question
        # 校验后只有一种答案列表，空选项仅对单选生效。Only choice may add a null target.
        if q.type == "noul":
            return 1
        return len(q.options or q.levels or self.candidates or []) + int(q.allow_null)

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> Record:
        q = self.question
        candidate_ids: set[str] = set()
        if q.type == "multi_label":
            if not self.candidates:
                raise ValueError("a multi_label question needs candidates")
            candidate_ids = _unique_ids(self.candidates, "candidate")
        elif self.candidates is not None:
            raise ValueError("candidates are only for multi_label questions")
        sup = self.supervision
        if sup is None:
            return self
        if sup.kind != q.type:
            raise ValueError("supervision.kind must equal question.type")
        if sup.soft is not None:
            expected = self.target_size()
            if len(sup.soft) != expected:
                raise ValueError(f"soft has {len(sup.soft)} entries, expected {expected}")
            if any(not 0.0 <= p <= 1.0 for p in sup.soft):
                raise ValueError("soft probabilities must lie in [0, 1]")
            if q.type in {"choice", "score"} and not math.isclose(
                math.fsum(sup.soft), 1.0, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError("choice/score soft probabilities must sum to 1 (tolerance 1e-6)")

        labels = sup.labels
        # 仅新导入时区分显式空选项与未提供的标签，保留历史记录的歧义。
        # Infer explicit nulls only when importing fresh rows, preserving legacy ambiguity.
        if info.context == "local_import" and sup.has_hard_label is None:
            hard_null = q.allow_null and "labels" in sup.model_fields_set
            sup.has_hard_label = labels is not None or hard_null
        if sup.has_hard_label is False:
            if sup.soft is None or labels is not None:
                raise ValueError("has_hard_label=false requires soft and no hard label")
        elif labels is None:
            if not q.allow_null and (sup.soft is None or sup.has_hard_label is True):
                raise ValueError("supervision needs labels or soft")
        elif q.type == "noul":
            if not isinstance(labels, bool):
                raise ValueError("noul labels must be true or false")
        elif q.type == "choice":
            if not isinstance(labels, str) or labels not in {o.id for o in q.options or []}:
                raise ValueError(f"choice label {labels!r} is not an option id")
        elif q.type == "score":
            if isinstance(labels, bool) or not isinstance(labels, int):
                raise ValueError("score labels must be a level index")
            if not 0 <= labels < len(q.levels or []):
                raise ValueError(f"score label {labels} is out of range")
        else:
            if not isinstance(labels, list) or any(not isinstance(x, str) for x in labels):
                raise ValueError("multi_label labels must be a list of candidate ids")
            unknown = set(labels) - candidate_ids
            if unknown:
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
    if labels is not None:
        return True  # False and [] are valid labels, not missing values.
    if kind == "choice" and allow_null:
        return True if soft is None else None
    return False


def as_text(value: Any) -> str:
    """请求与哈希共用确定的 JSON 键顺序。Use the same key order in requests and hashes."""
    return (
        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    )


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def content_hash(*parts: Any) -> str:
    """Hash of the judged input, used for deduplication (design §4.6)."""
    text = "\x1f".join(normalize_text(as_text(part)) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_record(row: dict[str, Any]) -> Record:
    return Record.model_validate(row)
