"""Load a sealed artifact and answer records or official Jev requests.

Per-type temperatures from the run's calibration are applied here, which is the reason
v0.1 serves through its own Predictor rather than exporting to inference engines.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from metiscraft.calibrate import calibration_for
from metiscraft.config import Paths, ReadoutConfig, resolve_paths
from metiscraft.data.contract import Record
from metiscraft.data.jev import request_to_records
from metiscraft.data.store import IntegrityError
from metiscraft.evaluate.infer import batches, predict
from metiscraft.judgments import decide, prior_shift, probabilities
from metiscraft.modeling.backbone import DTYPES, load_tokenizer, resolve_base
from metiscraft.modeling.identity import verify_identity
from metiscraft.modeling.model import DecisionModel
from metiscraft.trace import load_calibration, read_artifact_meta
from metiscraft.train.collate import Collator

SEMANTICS = {
    "noul": "bernoulli: probability that the answer is yes / the statement is true",
    "choice": "categorical over options; sums to 1",
    "score": "categorical over ordered levels; sums to 1",
    "multi_label": "independent bernoulli per candidate; does not sum to 1",
}
LOGGER = logging.getLogger(__name__)


class Predictor:
    def __init__(
        self, model: DecisionModel, tokenizer, meta: dict[str, Any], calibration, device
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.meta = meta
        self.calibration = calibration
        self.device = device
        self.offsets = prior_shift(meta.get("train"))
        self.collator = Collator(tokenizer, model.readout, meta["model"]["max_length"], train=False)
        self.task_map = dict(meta.get("serve", {}).get("task_map") or {})
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in self.task_map.items()):
            raise ValueError("task_map keys and values must be strings")
        declared = meta.get("task_ids")
        self.explicit_routes_required = not declared
        # 校准组会省略小任务，不能代替任务清单。Calibration may omit small tasks.
        self.task_ids = set(declared or self.task_map.values())
        if not self.task_ids.issuperset(self.task_map.values()):
            raise ValueError("task_map must map question names to known artifact task_ids")

    @property
    def name(self) -> str:
        return f"metiscraft/{self.meta['task']}"

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        *,
        calibration_dir: str | Path | None = None,
        base_path: str | Path | None = None,
        paths: Paths | None = None,
        device: torch.device | None = None,
        task_map: dict[str, str] | None = None,
        allow_legacy_artifact: bool = False,
    ) -> Predictor:
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM

        artifact = Path(artifact_dir)
        meta = read_artifact_meta(artifact)
        if base_path is None:
            base_path = meta.get("base", {}).get("path")
            if not base_path or not Path(base_path).exists():
                base_path = resolve_base(meta["model"]["base"], resolve_paths(paths))
        base_path = Path(base_path).expanduser().absolute()
        identity = meta.get("base", {}).get("identity")
        if identity is None:
            if meta.get("format") != "metiscraft-artifact/1" or not allow_legacy_artifact:
                raise IntegrityError(
                    "Artifact has no verified base identity. Historical format /1 artifacts "
                    "require explicit allow_legacy_artifact=True (CLI: --allow-legacy-artifact)."
                )
            warnings.warn(
                "Historical base identity is unverified; current files cannot prove the "
                "bytes used in the original training run.",
                UserWarning,
                stacklevel=2,
            )
            meta["base_verification"] = "legacy_unverified"
        else:
            verify_identity(base_path, identity)
            meta["base_verification"] = "verified"
        if task_map is not None:
            meta["serve"] = {"task_map": task_map}
        dtype = DTYPES[meta["model"]["dtype"]]
        tokenizer = load_tokenizer(base_path)
        full = (artifact / "model").is_dir()
        backbone = AutoModelForCausalLM.from_pretrained(
            artifact / "model" if full else base_path, dtype=dtype
        )
        # 一次前向直接决策，无需生成时的 KV 缓存。Single-pass inference needs no generation cache.
        if hasattr(backbone.config, "use_cache"):
            backbone.config.use_cache = False
        if not full and (artifact / "adapter").is_dir():
            from peft import PeftModel

            backbone = PeftModel.from_pretrained(backbone, artifact / "adapter")
        readout = ReadoutConfig(**meta["readout"])
        model = DecisionModel(backbone, readout, backbone.config.hidden_size)
        if model.head is not None:
            model.head.load_state_dict(load_file(str(artifact / "head.safetensors")))
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        sibling = artifact.parent / "calibration"
        if calibration_dir is None and sibling.is_dir():
            calibration_dir = sibling
        calibration = load_calibration(Path(calibration_dir), artifact) if calibration_dir else None
        return cls(model, tokenizer, meta, calibration, device)

    def _scores(self, records, batch_size, **options):
        """评测与服务共用相同的组批和偏置。Share batching and offsets with evaluation."""
        return predict(
            self.model,
            records,
            self.collator,
            batch_size=batch_size,
            device=self.device,
            offsets=self.offsets,
            **options,
        )

    def _calibrated(self, records, batch_size=8, usage=None):
        raw = self._scores(records, batch_size, usage=usage, supervised=False)
        for row, pred in zip(records, raw, strict=True):
            kind = pred["kind"]
            selection = calibration_for(self.calibration, pred["task_id"], kind)
            probs = probabilities(kind, pred["scores"], selection["temperature"])
            calibration = (
                None if self.calibration is None else {"method": "temperature", **selection}
            )
            yield row, pred, probs, calibration

    def iter_records(
        self, records: Iterable[Record | dict[str, Any]], batch_size: int = 8
    ) -> Iterator[dict[str, Any]]:
        """按批消费生成器，输出顺序与输入一致。Stream results in input order."""
        for batch in batches(records, batch_size):
            for row, pred, probs, calibration in self._calibrated(batch, batch_size):
                kind, ids = pred["kind"], pred["choice_ids"]
                top = max(probs[0], 1 - probs[0]) if kind == "noul" else max(probs)
                yield {
                    "id": row.id if isinstance(row, Record) else pred["id"],
                    "task_id": pred["task_id"],
                    "kind": kind,
                    "choice_ids": ids,
                    "raw_scores": pred["scores"],
                    "probabilities": probs,
                    "probability_semantics": SEMANTICS[kind],
                    "calibration": calibration,
                    "base_verification": self.meta.get("base_verification", "in_memory"),
                    "decision": decide(kind, probs, ids),
                    "abstained": False,
                    "uncertainty": 1.0 - top,
                }

    def predict_records(
        self, records: Iterable[Record | dict[str, Any]], batch_size: int = 8
    ) -> list[dict[str, Any]]:
        return list(self.iter_records(records, batch_size))

    def answer_request(self, request: dict[str, Any], *, batch_size: int = 8) -> dict[str, Any]:
        """Answer an official ``/v1/systemone`` request in the official response shape."""
        records = request_to_records(request, task_id=self.meta["task"], request_id="request")
        default = None
        if not self.explicit_routes_required and len(self.task_ids) == 1:
            default = next(iter(self.task_ids))
        names = [r.id.partition(":")[2] for r in records]
        for name, record in zip(names, records, strict=True):
            task_id = self.task_map.get(name, default)
            if task_id is None:
                raise ValueError(
                    f"Question {name!r} needs an explicit task_map for this multi-task artifact"
                )
            record.task_id = task_id
        usage = {"input_tokens": 0, "output_tokens": 0}
        answers: dict[str, Any] = {}
        # 直接生成协议响应，省去批量接口的中间字典。Skip batch output materialization for HTTP.
        results = self._calibrated(records, batch_size, usage)
        for name, (record, pred, probs, calibration) in zip(names, results, strict=True):
            LOGGER.info("question=%s task_id=%s calibration=%s", name, record.task_id, calibration)
            kind, ids = pred["kind"], pred["choice_ids"]
            if kind == "noul":
                answers[name] = {"type": kind, "noul": probs[0]}
                continue
            answer = {
                "type": kind,
                "confidence": max(probs),
                "probabilities": dict(zip(ids, probs, strict=True)),
            }
            if kind == "choice":
                answer["choice"] = ids[probs.index(answer["confidence"])]
            else:
                answer["score"] = sum(i * p for i, p in enumerate(probs))
                answer["legend"] = {lv.id: lv.text or "" for lv in record.question.levels or []}
            answers[name] = answer
        return {"model": self.name, "answers": answers, "usage": usage}
