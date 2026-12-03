"""在 Banking77 已固定的数据划分上运行对照。Run baselines on the sealed Banking77 splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from baseline_models import bert_identity, fit_model
from finetune_bert import fit_bert_classifier

from metiscraft.calibrate import fit_calibration, temperature_for
from metiscraft.config import load_recipe
from metiscraft.data.contract import Record
from metiscraft.data.store import DatasetVersion, read_jsonl, resolve_version, sha256_file
from metiscraft.data.usage import validate_usage
from metiscraft.evaluate.metrics import evaluate
from metiscraft.judgments import probabilities
from metiscraft.modeling.prompts import choices_of
from metiscraft.trace import git_info

RECIPE_DIR = Path(__file__).resolve().parent
DATA_VERSION = "rev-18469841-calib-v2"
DATA_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
SPLIT_SIZES = {"train": 8988, "calib": 471, "dev": 537, "test": 3080}
CLASS_COUNT = 77


class Example(NamedTuple):
    id: str
    text: str
    label: int


def load_examples(dataset: DatasetVersion) -> tuple[list[str], dict[str, list[Example]]]:
    class_ids: list[str] = []
    splits: dict[str, list[Example]] = {}
    for role, expected_size in SPLIT_SIZES.items():
        examples = []
        for row in read_jsonl(dataset.split_path(role)):
            rec = Record.model_validate(row)
            options = [opt.id for opt in choices_of(rec)]
            if not class_ids:
                class_ids = options
            if len(options) != CLASS_COUNT or options != class_ids:
                raise ValueError(f"{rec.id}: expected the same {CLASS_COUNT} ordered option IDs")
            text = (rec.input.context or {}).get("state")
            if (
                rec.task_id != "banking77"
                or rec.question.type != "choice"
                or rec.question.allow_null
                or rec.supervision is None
                or rec.hard_label_status() is not True
                or rec.supervision.soft is not None
                or not isinstance(text, str)
            ):
                raise ValueError(f"{rec.id}: expected a Banking77 message with a hard intent label")
            examples.append(Example(rec.id, text, class_ids.index(rec.supervision.labels)))
        if len(examples) != expected_size:
            raise ValueError(f"{role}: expected {expected_size} messages, found {len(examples)}")
        splits[role] = examples
    return class_ids, splits


def score_rows(examples: list[Example], logits: np.ndarray, class_ids: list[str]) -> list[dict]:
    if logits.shape != (len(examples), len(class_ids)) or not np.isfinite(logits).all():
        raise ValueError("expected one finite logit per message and ordered option")
    return [
        {
            "id": item.id,
            "task_id": "banking77",
            "kind": "choice",
            "scores": scores.tolist(),
            "choice_ids": class_ids,
            "labels": class_ids[item.label],
            "target": [float(index == item.label) for index in range(len(class_ids))],
            "has_hard_label": True,
        }
        for item, scores in zip(examples, logits, strict=True)
    ]


def run(method: str, data_root: Path, model_path: Path | None, device: str, seed: int) -> dict:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    start = perf_counter()
    dataset = resolve_version(data_root, "banking77", DATA_VERSION)
    dataset.verify()
    meta = dataset.meta()
    if meta["source"].get("revision") != DATA_REVISION or meta["max_rows"] is not None:
        raise ValueError(f"expected the full Banking77 dataset at {DATA_REVISION}")
    validate_usage(load_recipe(RECIPE_DIR / "qwen3-0.6b-base_answer-token.yaml"), dataset)
    class_ids, splits = load_examples(dataset)
    dedup = json.loads((dataset.manifests_dir / "dedup_report.json").read_text(encoding="utf-8"))
    software = {
        "git": git_info()[0],
        "python": platform.python_version(),
        **{
            pkg: version(pkg)
            for pkg in ("metiscraft", "numpy", "scikit-learn", "torch", "transformers")
        },
        "scripts_sha256": {
            name: sha256_file(RECIPE_DIR / name)
            for name in ("run_baselines.py", "baseline_models.py", "finetune_bert.py")
        },
    }
    train = splits["train"]
    texts = [item.text for item in train]
    labels = [item.label for item in train]
    fit_start = perf_counter()
    if method == "bert-finetune":
        identity = bert_identity(model_path)
        predict, details = fit_bert_classifier(
            texts, labels, len(class_ids), model_path=model_path, device=device, seed=seed
        )
        details["model_identity"] = identity
    else:
        predict, details = fit_model(
            method, texts, labels, len(class_ids), model_path=model_path, device=device, seed=seed
        )
    fit_seconds = perf_counter() - fit_start

    def scores(role: str) -> list[dict]:
        examples = splits[role]
        return score_rows(examples, predict([item.text for item in examples]), class_ids)

    calibration = fit_calibration(scores("calib"))
    temperature = temperature_for(calibration, "banking77", "choice")
    metrics = {}
    predictions = {}
    confusions: Counter[tuple[str, str]] = Counter()
    for role in ("dev", "test"):
        rows = scores(role)
        metrics[role] = {
            "model": evaluate(rows),
            "model + temperature": evaluate(rows, calibration),
        }
        predictions[role] = []
        for row in rows:
            probs = probabilities("choice", row["scores"], temperature)
            index = int(np.argmax(probs))
            predicted = class_ids[index]
            predictions[role].append(
                {
                    "id": row["id"],
                    "gold": row["labels"],
                    "prediction": predicted,
                    "confidence": probs[index],
                }
            )
            if role == "dev" and predicted != row["labels"]:
                confusions[(row["labels"], predicted)] += 1
    return {
        "method": method,
        "seed": seed,
        "device": device,
        "device_name": torch.cuda.get_device_name(device)
        if device == "cuda"
        else platform.machine(),
        "model": details,
        "started_utc": started,
        "seconds": {"fit": fit_seconds, "total": perf_counter() - start},
        "software": software,
        "dataset": {
            "name": dataset.name,
            "version": dataset.version,
            "revision": DATA_REVISION,
            "calibration_deduplication": dedup["calibration"],
            "choice_ids": class_ids,
            "splits": {
                role: {
                    "rows": len(items),
                    "file": dataset.split_path(role).relative_to(dataset.root).as_posix(),
                    "sha256": sha256_file(dataset.split_path(role)),
                    "ordered_ids_sha256": hashlib.sha256(
                        "".join(f"{item.id}\n" for item in items).encode()
                    ).hexdigest(),
                }
                for role, items in splits.items()
            },
        },
        "calibration": calibration,
        "metrics": metrics,
        "predictions": predictions,
        "dev_confusions": [
            {"gold": gold, "predicted": predicted, "count": count}
            for (gold, predicted), count in confusions.most_common(10)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("tfidf", "bert", "bert-finetune"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Metrics JSON file")
    parser.add_argument("--model-path", type=Path, help="Local pretrained BERT snapshot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.method != "tfidf" and args.model_path is None:
        parser.error("--model-path is required for BERT")
    if args.method == "tfidf" and (args.model_path is not None or args.device != "cpu"):
        parser.error("tfidf uses CPU and has no pretrained model")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    dataset_path = (args.data_root / "banking77" / DATA_VERSION).resolve()
    if args.output.resolve().is_relative_to(dataset_path):
        parser.error("output must be outside the sealed dataset")
    result = run(args.method, args.data_root, args.model_path, args.device, args.seed)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
