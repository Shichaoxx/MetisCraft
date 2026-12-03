"""Compare JevLike models on matched versions of each held-out message."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from metiscraft.data.store import read_jsonl, resolve_version, sha256_file
from metiscraft.evaluate.metrics import evaluate
from metiscraft.trace import artifact_sha, load_calibration, read_artifact_meta
from recipes.banking77_jevlike.prepare import DATASET, VARIANTS, VERSION


def compare(records: list[dict], predictions: list[dict], calibration: dict | None = None) -> dict:
    by_id = {p["id"]: p for p in predictions}
    if len(by_id) != len(predictions) or by_id.keys() != {r["id"] for r in records}:
        raise ValueError("predictions must cover each test ID exactly once")
    groups: dict[str, dict[str, tuple[dict, str]]] = defaultdict(dict)
    by_variant: dict[str, list[dict]] = {name: [] for name in VARIANTS}
    for row in records:
        variant = row["id"].rsplit("/", 1)[1]
        prediction = by_id[row["id"]]
        options = [o["id"] for o in row["question"]["options"]]
        scores = prediction["scores"]
        if (
            prediction["kind"] != "choice"
            or prediction["task_id"] != row["task_id"]
            or prediction["labels"] != row["supervision"]["labels"]
            or prediction["choice_ids"] != options
            or np.shape(scores) != (len(options),)
            or not np.isfinite(scores).all()
        ):
            raise ValueError(f"{row['id']}: prediction must match the ordered, labeled choices")
        group = groups[row["group"]["id"]]
        if variant in group:
            raise ValueError(f"{row['id']}: duplicate variant in the same group")
        group[variant] = (prediction, options[int(np.argmax(scores))])
        by_variant[variant].append(prediction)
    if not groups or any(g.keys() != set(VARIANTS) for g in groups.values()):
        raise ValueError("every message must have all paired variants")

    variants = {}
    for name, preds in by_variant.items():
        raw = evaluate(preds)["choice"]
        calibrated = evaluate(preds, calibration)["choice"] if calibration is not None else None
        variants[name] = {
            "correct": sum(g[name][1] == g[name][0]["labels"] for g in groups.values()),
            "tied_best_score": sum(p["scores"].count(max(p["scores"])) > 1 for p in preds),
            "accuracy": raw["accuracy"],
            "nll": raw["nll"],
            "ece": raw["ece"],
            **(
                {"calibrated_nll": calibrated["nll"], "calibrated_ece": calibrated["ece"]}
                if calibrated is not None
                else {}
            ),
        }
    paired = {}
    for name in VARIANTS[1:]:
        kept = recovered = changed = 0
        same_option_deltas: list[float] = []
        for group in groups.values():
            original, before = group["original"]
            transformed, after = group[name]
            both = before == original["labels"] and after == transformed["labels"]
            kept += both
            recovered += before != original["labels"] and after == transformed["labels"]
            changed += before != after
            if name in {"reordered", "new_distractors", "expanded"}:
                original_scores = dict(zip(original["choice_ids"], original["scores"], strict=True))
                for key, score in zip(
                    transformed["choice_ids"], transformed["scores"], strict=True
                ):
                    if key in original_scores:
                        same_option_deltas.append(abs(score - original_scores[key]))
        paired[name] = {
            "both_correct": kept,
            "original_only_correct": variants["original"]["correct"] - kept,
            "variant_only_correct": recovered,
            "both_wrong": len(groups) - variants["original"]["correct"] - recovered,
            "decision_changed": changed,
        }
        if same_option_deltas:
            paired[name]["shared_logit_abs_delta_p95"] = float(
                np.percentile(same_option_deltas, 95)
            )
            paired[name]["shared_logit_abs_delta_max"] = float(max(same_option_deltas))
    return {
        "messages": len(groups),
        "all_variants_correct": sum(
            all(answer == row["labels"] for row, answer in g.values()) for g in groups.values()
        ),
        "variants": variants,
        "paired_with_original": paired,
    }


def key_path(value: str) -> tuple[str, Path]:
    name, sep, path = value.partition("=")
    if not (name and sep and path):
        raise argparse.ArgumentTypeError("use NAME=PATH")
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run", type=key_path, action="append", default=[])
    parser.add_argument("--predictions", type=key_path, action="append", default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sources = args.run + args.predictions
    if not sources or len(sources) != len({name for name, _ in sources}):
        parser.error("supply at least one uniquely named run or predictions file")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    ds = resolve_version(args.data_root, DATASET, VERSION)
    ds.verify()
    if args.output.resolve().is_relative_to(ds.root.resolve()):
        parser.error("output must be outside the sealed dataset")
    records = ds.load("test")
    models = {}
    for name, path in sources:
        calibration = None
        pred_file = path
        provenance = {}
        if (name, path) in args.run:
            artifact = path / "artifact"
            meta = read_artifact_meta(artifact)
            if (meta["dataset"]["name"], meta["dataset"]["version"]) != (DATASET, VERSION):
                raise ValueError(f"{path}: artifact was fitted on a different dataset")
            provenance = {
                "run": path.name,
                "artifact_sha256": artifact_sha(artifact),
                "recipe_sha256": meta["recipe_sha256"],
                "base_identity_sha256": meta["base"]["identity"]["sha256"],
                "train_updates": meta["train"]["steps"],
            }
            if (path / "calibration").is_dir():
                calibration = load_calibration(path / "calibration", artifact)
                provenance["temperatures"] = calibration["temperatures"]
            pred_file = path / "eval" / "test.predictions.jsonl"
        summary = compare(records, list(read_jsonl(pred_file)), calibration)
        models[name] = {"predictions_sha256": sha256_file(pred_file), **provenance, **summary}
    result = {
        "dataset": f"{ds.name}@{ds.version}",
        "split_sha256": {role: sha256_file(ds.split_path(role)) for role in ds.meta()["splits"]},
        "models": models,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
