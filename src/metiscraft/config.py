"""Recipe configuration: strict pydantic models, YAML loading, dotted overrides, paths.

A recipe is one YAML file with the sections below. Unknown keys are errors, so a
typo cannot silently fall back to a default. Defaults that affect results live
here, in one place, and every resolved recipe is written into its run directory.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from metiscraft import _require as _require

PositiveInt = Annotated[int, Field(gt=0, strict=True)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
UnitFloat = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(_Strict):
    data_root: Path | None = None
    models_root: Path | None = None
    runs_root: Path | None = None


class DataConfig(_Strict):
    dataset: str
    version: str | None = None
    train_split: str = "train"
    calib_split: str = "calib"
    dev_split: str = "dev"
    test_split: str = "test"
    max_train: PositiveInt | None = None
    max_eval: PositiveInt | None = None


class FinetuneConfig(_Strict):
    kind: Literal["lora", "full", "frozen"] = "lora"
    r: PositiveInt = 16
    alpha: PositiveInt = 32
    dropout: UnitFloat = 0.0
    targets: str | list[str] = "all-linear"


class ModelConfig(_Strict):
    base: str
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    max_length: PositiveInt = 1024
    finetune: FinetuneConfig = Field(default_factory=FinetuneConfig)
    gradient_checkpointing: bool = False


class HeadConfig(_Strict):
    hidden: PositiveInt = 256
    dropout: UnitFloat = 0.0


class PromptConfig(_Strict):
    style: Literal["plain", "chat_json", "jevforge", "kev"] = "plain"
    system: str | None = None  # chat_json: the system message, if any


class ReadoutConfig(_Strict):
    kind: Literal["answer_token", "candidate_scalar", "pointer"]
    layout: Literal["list", "pairs"] = "list"
    head: HeadConfig = Field(default_factory=HeadConfig)
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    shuffle_train: bool = True
    infer_permutations: Literal[1] = 1

    @model_validator(mode="after")
    def _prompt_fits(self) -> ReadoutConfig:
        style, kind = self.prompt.style, self.kind
        if style == "jevforge":
            message = "prompt.style=jevforge needs kind=candidate_scalar and layout=pairs"
            _require((kind, self.layout) == ("candidate_scalar", "pairs"), message)
        if style in ("kev", "chat_json"):
            expected = "pointer" if style == "kev" else "answer_token"
            _require(kind == expected, f"prompt.style={style} needs kind={expected}")
        if kind == "pointer" and (style, self.layout) != ("kev", "list"):
            raise ValueError("kind=pointer needs prompt.style=kev and layout=list")
        return self


class ObjectiveConfig(_Strict):
    # completion: next-token cross-entropy over the whole vocabulary on the answer code and
    # the end-of-sequence token, as supervised fine-tuning does (answer-token readout only)
    kind: Literal["auto", "bce", "cross_entropy", "ordinal_soft", "completion"] = "auto"
    brier_weight: NonNegativeFloat = 0.0
    pos_weight: Literal["none", "auto"] | PositiveFloat = "none"
    ordinal_sigma: PositiveFloat = 1.0


class TrainConfig(_Strict):
    epochs: PositiveFloat = 1.0
    max_steps: PositiveInt | None = None
    batch_size: PositiveInt = 8
    grad_accum: PositiveInt = 1
    lr: NonNegativeFloat = 2e-4
    head_lr: NonNegativeFloat = 1e-3
    weight_decay: NonNegativeFloat = 0.0
    scheduler: Literal["linear", "cosine"] = "linear"
    warmup_ratio: UnitFloat = 0.0
    max_grad_norm: PositiveFloat = 1.0
    seed: int = Field(default=42, ge=0, lt=2**32, strict=True)
    bf16: bool = True
    logging_steps: PositiveInt = 10


class CalibrateConfig(_Strict):
    method: Literal["temperature", "none"] = "temperature"
    split: str = "calib"


class EvalConfig(_Strict):
    splits: list[str] = Field(default_factory=lambda: ["dev"])
    baselines: list[str] = Field(default_factory=lambda: ["prior"])


class ServeConfig(_Strict):
    # Request question names map to the same task IDs used during calibration.
    task_map: dict[str, str] = Field(default_factory=dict)


class Recipe(_Strict):
    task: str
    data: DataConfig
    model: ModelConfig
    readout: ReadoutConfig
    objective: ObjectiveConfig = Field(default_factory=ObjectiveConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    calibrate: CalibrateConfig = Field(default_factory=CalibrateConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    serve: ServeConfig = Field(default_factory=ServeConfig)
    paths: Paths = Field(default_factory=Paths)

    @model_validator(mode="after")
    def _objective_fits(self) -> Recipe:
        if self.objective.kind == "completion" and self.readout.kind != "answer_token":
            raise ValueError("objective.kind=completion needs readout.kind=answer_token")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def _resolved(self) -> Recipe:
        """预检与执行保留原配方，共用解析副本。Resolve the same copy for checks and runs."""
        return self.model_copy(update={"paths": resolve_paths(self.paths)})


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_yaml(path: Path, data: Any) -> None:
    """清单和配置保留字段顺序与原文。Preserve key order and Unicode in YAML snapshots."""
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), "utf-8")


def _read_json(path: Path) -> Any:
    """配置、数据与模型清单统一按 UTF-8 解析。Read all JSON manifests as UTF-8."""
    return json.loads(path.read_text("utf-8"))


def _read_yaml(path):
    """文件系统和包内资源共用解码方式。Decode files and package resources alike."""
    return yaml.safe_load(path.read_text("utf-8"))


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    _require(data is None or isinstance(data, dict), f"{path}: expected a mapping at the top level")
    return data or {}


def apply_overrides(data: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply ``a.b=c`` overrides; values are parsed as YAML (``3``, ``true``, ``[1, 2]``)."""
    result = json.loads(json.dumps(data, default=str))
    for item in overrides:
        key, sep, raw = item.partition("=")
        _require(bool(sep and key), f"override {item!r} is not of the form a.b=value")
        node = result
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
            _require(isinstance(node, dict), f"override {item!r}: {part!r} is not a section")
        node[leaf] = yaml.safe_load(raw) if raw else ""
    return result


def load_recipe(path: str | os.PathLike[str], overrides: Iterable[str] = ()) -> Recipe:
    return Recipe.model_validate(apply_overrides(load_yaml(path), overrides))


PATH_ENV = {field: f"METISCRAFT_{field.upper()}" for field in Paths.model_fields}
USER_PATHS_FILE = Path("~/.config/metiscraft/paths.yaml")


def resolve_paths(explicit: Paths | None = None, user_file: Path | None = None) -> Paths:
    """Fill unset paths from ``METISCRAFT_*`` variables, then from the user paths file."""
    raw = (explicit or Paths()).model_dump()
    file_path = (user_file or USER_PATHS_FILE).expanduser()
    from_file = load_yaml(file_path) if file_path.is_file() else {}
    for field, env_name in PATH_ENV.items():
        value = raw[field] or os.environ.get(env_name) or from_file.get(field)
        raw[field] = Path(value).expanduser().absolute() if value else None
    return Paths.model_validate(raw)


def require_path(paths: Paths, field: str) -> Path:
    if (value := getattr(paths, field)) is None:
        hint = f"give it in the recipe, set {PATH_ENV[field]}, or add it to {USER_PATHS_FILE}"
        raise ValueError(f"paths.{field} is not set; {hint}")
    return Path(value)
