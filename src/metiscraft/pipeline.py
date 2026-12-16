"""One recipe, one run: train -> seal artifact -> calibrate -> evaluate -> report.

Launch with ``metiscraft train`` on one device, or ``torchrun --nproc-per-node N -m
metiscraft train ...`` for DDP; only rank 0 writes the artifact, calibration and report.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml

from metiscraft import __version__, trace
from metiscraft.calibrate import fit_calibration
from metiscraft.config import Recipe, canonical_sha256, require_path, resolve_paths
from metiscraft.data.contract import Record
from metiscraft.data.store import DatasetVersion, resolve_version, sha256_file, write_jsonl
from metiscraft.data.usage import validated_inputs
from metiscraft.evaluate.infer import predict, record_fields
from metiscraft.evaluate.metrics import evaluate, evaluate_prior, prior_probabilities
from metiscraft.evaluate.report import render_report
from metiscraft.judgments import prior_shift, target_vector
from metiscraft.modeling.backbone import load_backbone
from metiscraft.modeling.model import DecisionModel
from metiscraft.trace import env_info, git_info, write_json
from metiscraft.train.collate import Collator
from metiscraft.train.distributed import init_process_group, process_group_scope
from metiscraft.train.loop import train_loop


def init_distributed() -> tuple[int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    cuda = torch.cuda.is_available()
    if world > 1 and not dist.is_initialized():
        init_process_group("nccl" if cuda else "gloo")
    device = torch.device("cpu")
    if cuda:
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    return dist.get_rank() if world > 1 else 0, world, device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(recipe: Recipe, paths) -> tuple[DecisionModel, Any, dict[str, Any]]:
    backbone, tokenizer, base = load_backbone(recipe.model, paths)
    return DecisionModel(backbone, recipe.readout, backbone.config.hidden_size), tokenizer, base


def run_recipe(recipe: Recipe, *, model_factory=build_model) -> Path:
    raw_recipe = recipe
    recipe = recipe.model_copy(update={"paths": resolve_paths(recipe.paths)})
    dv, runs_root = validated_inputs(recipe)
    with process_group_scope():
        rank, world, device = init_distributed()
        if rank == 0:
            # 摘要、配置文件和产物复用同一份快照。Hash and save the same recipe snapshots.
            raw, config = raw_recipe.to_dict(), recipe.to_dict()
            raw_sha, resolved_sha = canonical_sha256(raw), canonical_sha256(config)
            run = trace.new_run_dir(runs_root, recipe.task, raw_sha)
            for stem, cfg, sha in (("config", config, resolved_sha), ("config.raw", raw, raw_sha)):
                text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
                (run / f"{stem}.yaml").write_text(text, encoding="utf-8")
                (run / f"{stem}.sha256").write_text(sha + "\n", encoding="utf-8")
            git, diff = git_info()
            write_json(run / "git.json", git)
            if diff:
                (run / "git.diff").write_text(diff, encoding="utf-8")
            write_json(run / "env.json", env_info())
            data_meta = dv.meta()
            dataset = {"name": dv.name, "version": dv.version}
            hashes = {p.name: sha256_file(p) for p in sorted(dv.manifests_dir.glob("*.json"))}
            write_json(run / "data.json", {**dataset, "root": str(dv.root), "manifests": hashes})
        if world > 1:
            shared = [str(run) if rank == 0 else None]
            dist.broadcast_object_list(shared, src=0)
            run = Path(shared[0])

        seed_everything(recipe.train.seed)
        model, tokenizer, base = model_factory(recipe, recipe.paths)
        model.to(device)
        if rank == 0:
            write_json(run / "model.json", base)

        train_rows = dv.load(recipe.data.train_split, recipe.data.max_train)
        summary: dict[str, Any] = {"steps": 0}
        if train_rows and any(p.requires_grad for p in model.parameters()):
            objective = recipe.objective
            collator = Collator(
                tokenizer,
                recipe.readout,
                recipe.model.max_length,
                train=True,
                seed=recipe.train.seed,
                ordinal_sigma=objective.ordinal_sigma if objective.kind == "ordinal_soft" else None,
                completion=objective.kind == "completion",
            )
            options = dict(device=device, log_path=run / "train_log.jsonl")
            if world > 1:
                options["net"] = torch.nn.parallel.DistributedDataParallel(
                    model, device_ids=[device.index] if device.type == "cuda" else None
                )
            summary = train_loop(model, train_rows, collator, recipe.train, objective, **options)

        if rank == 0:
            terms = list(data_meta.get("terms") or [])
            model_config = config["model"]
            meta = {
                "metiscraft_version": __version__,
                "task": recipe.task,
                "task_ids": sorted({r["task_id"] for r in train_rows}) or [recipe.task],
                "serve": config["serve"],
                "readout": config["readout"],
                "finetune": model_config["finetune"],
                "model": {k: model_config[k] for k in ("base", "dtype", "max_length")},
                "base": base,
                "dataset": {**dataset, "license": data_meta.get("license"), "terms": terms},
                "recipe_sha256": raw_sha,
                "resolved_config_sha256": resolved_sha,
                "train": summary,
                "commercial_use": trace.commercial_use(terms),
            }
            artifact = trace.save_artifact(model, run / "artifact", meta)
            evaluate_run(recipe, dv, model, tokenizer, run, artifact, device, train_rows)
        if world > 1:
            dist.barrier()
        return run


def _metrics(preds, calibration, priors=None):
    methods = {"model": evaluate(preds)}
    if calibration is not None:
        methods["model + temperature"] = evaluate(preds, calibration)
    if priors is not None:
        methods["prior"] = evaluate_prior(preds, priors)
    return methods


def evaluate_run(
    recipe: Recipe,
    dv: DatasetVersion,
    model: DecisionModel,
    tokenizer,
    run: Path,
    artifact: Path,
    device: torch.device,
    train_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    meta = trace.read_artifact_meta(artifact)
    collator = Collator(tokenizer, recipe.readout, recipe.model.max_length)
    train, limit = recipe.train, recipe.data.max_eval
    options = dict(
        batch_size=train.batch_size, bf16=train.bf16, offsets=prior_shift(meta.get("train"))
    )

    def scores_for(split):
        return predict(model, dv.iter_rows(split, limit), collator, device=device, **options)

    calibration = None
    split = recipe.calibrate.split
    if recipe.calibrate.method == "temperature" and dv.has_split(split):
        calibration = fit_calibration(scores_for(split))
        trace.save_calibration(calibration, run / "calibration", artifact, split)
    priors = None
    if "prior" in recipe.eval.baselines:
        rows = train_rows or (dv.iter_rows(split, limit) if dv.has_split(split) else ())
        priors = prior_probabilities(
            {**record_fields(r), "target": target_vector(r)}
            for r in map(Record.model_validate, rows)
        )

    results: dict[str, Any] = {}
    for eval_split in recipe.eval.splits:
        if dv.has_split(eval_split) and (preds := scores_for(eval_split)):
            write_jsonl(run / "eval" / f"{eval_split}.predictions.jsonl", preds)
            results[eval_split] = _metrics(preds, calibration, priors)
    write_json(run / "eval" / "metrics.json", results)
    header = {
        "task": recipe.task,
        "run": run.name,
        "dataset": f"{dv.name}@{dv.version}",
        "base": recipe.model.base,
        "readout": f"{recipe.readout.kind} ({recipe.readout.layout})",
        "finetune": recipe.model.finetune.kind,
        "recipe_sha256": meta["recipe_sha256"],
        "resolved_config_sha256": meta.get("resolved_config_sha256") or recipe.sha256(),
        "calibration": (calibration or {}).get("temperatures"),
    }
    git = run / "git.json"
    if git.is_file():
        info = json.loads(git.read_text())
        header["git"] = f"{info.get('commit')} ({'dirty' if info.get('dirty') else 'clean'})"
    (run / "report.md").write_text(render_report(header, results), encoding="utf-8")
    return results


def evaluate_artifact(
    artifact: Path,
    dataset: str,
    *,
    version: str | None = None,
    splits: Sequence[str] = ("dev",),
    calibration_dir: Path | None = None,
    max_eval: int | None = None,
    batch_size: int = 8,
    allow_legacy_artifact: bool = False,
    base_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a sealed artifact on any prepared dataset; temperatures come from its run."""
    from metiscraft.serve.predictor import Predictor

    predictor = Predictor.load(
        artifact,
        calibration_dir=calibration_dir,
        allow_legacy_artifact=allow_legacy_artifact,
        base_path=base_path,
    )
    dv = resolve_version(require_path(resolve_paths(), "data_root"), dataset, version)
    dv.verify()
    return {
        split: _metrics(
            predictor._scores(dv.iter_rows(split, max_eval), batch_size), predictor.calibration
        )
        for split in splits
    }
