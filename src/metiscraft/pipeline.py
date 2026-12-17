"""One recipe, one run: train -> seal artifact -> calibrate -> evaluate -> report.

Launch with ``metiscraft train`` on one device, or ``torchrun --nproc-per-node N -m
metiscraft train ...`` for DDP; only rank 0 writes the artifact, calibration and report.
"""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from metiscraft import DEFAULT_BATCH_SIZE, __version__, trace
from metiscraft.calibrate import fit_calibration
from metiscraft.data.contract import Record
from metiscraft.data.store import DatasetVersion, iter_write_jsonl, resolve_version
from metiscraft.data.usage import validated_inputs
from metiscraft.evaluate.infer import iter_predictions, record_fields
from metiscraft.evaluate.metrics import evaluate_methods, prior_probabilities
from metiscraft.evaluate.report import render_report
from metiscraft.judgments import prior_shift, target_vector
from metiscraft.modeling.backbone import load_backbone
from metiscraft.modeling.model import DecisionModel
from metiscraft.scaffold import new_directory
from metiscraft.trace import env_info, git_info, sha256_file, write_json
from metiscraft.train.collate import Collator
from metiscraft.train.distributed import init_process_group, process_group_scope
from metiscraft.train.loop import train_loop

from .config import Recipe, _read_json, _write_yaml, canonical_sha256, require_path, resolve_paths


def init_distributed() -> tuple[int, int, torch.device]:
    world, cuda = int(os.environ.get("WORLD_SIZE", "1")), torch.cuda.is_available()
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


def _start_run(runs_root: Path, raw_recipe: Recipe, recipe: Recipe, dv: DatasetVersion):
    """在创建模型之前固定配方与来源。Capture the recipe and provenance before model setup."""
    raw, config = raw_recipe.to_dict(), recipe.to_dict()
    raw_sha, resolved_sha = canonical_sha256(raw), canonical_sha256(config)
    run = trace.new_run_dir(runs_root, recipe.task, raw_sha)
    for stem, cfg, sha in (("config", config, resolved_sha), ("config.raw", raw, raw_sha)):
        _write_yaml(run / f"{stem}.yaml", cfg)
        (run / f"{stem}.sha256").write_text(sha + "\n", encoding="utf-8")
    git, diff = git_info()
    write_json(run / "git.json", git)
    if diff:
        (run / "git.diff").write_text(diff, encoding="utf-8")
    write_json(run / "env.json", env_info())
    hashes = {p.name: sha256_file(p) for p in sorted(dv.manifests_dir.glob("*.json"))}
    # 本机路径只进入运行日志。Keep machine-specific paths out of the artifact.
    info, ident = dv.meta(), dict(name=dv.name, version=dv.version)
    write_json(run / "data.json", dict(ident, root=str(dv.root), manifests=hashes))
    dataset = dict(ident, license=info.get("license"), terms=list(info.get("terms") or []))

    # 运行记录和封存产物使用相同的配方摘要。Reuse both configuration digests in the artifact.
    source: dict[str, Any] = dict(dataset=dataset, recipe_sha256=raw_sha)
    source["resolved_config_sha256"] = resolved_sha
    return run, config, source


def run_recipe(recipe: Recipe, *, model_factory=build_model) -> Path:
    raw_recipe, recipe = recipe, recipe._resolved()
    dv, runs_root = validated_inputs(recipe)
    with process_group_scope():
        rank, world, device = init_distributed()
        data, train, objective = recipe.data, recipe.train, recipe.objective
        if rank == 0:
            run, config, source = _start_run(runs_root, raw_recipe, recipe, dv)
        if world > 1:
            shared: list[Any] = [str(run) if rank == 0 else None]
            dist.broadcast_object_list(shared, src=0)
            run = Path(shared[0])

        seed_everything(train.seed)
        model, tokenizer, base = model_factory(recipe, recipe.paths)
        model.to(device)
        if rank == 0:
            write_json(run / "model.json", base)

        train_rows = dv.load(data.train_split, data.max_train)
        summary: dict[str, Any] = {"steps": 0}
        if train_rows and any(p.requires_grad for p in model.parameters()):
            # 训练专用的编码选项与评测隔离。Keep training-only encoding options local.
            encoding: dict[str, Any] = dict(train=True, seed=train.seed)
            encoding["completion"] = objective.kind == "completion"
            if objective.kind == "ordinal_soft":
                encoding["ordinal_sigma"] = objective.ordinal_sigma
            collator = Collator(tokenizer, recipe.readout, recipe.model.max_length, **encoding)
            options: dict[str, Any] = dict(device=device, log_path=run / "train_log.jsonl")
            if world > 1:
                ids = [device.index] if device.type == "cuda" else None
                options["net"] = torch.nn.parallel.DistributedDataParallel(model, device_ids=ids)
            summary = train_loop(model, train_rows, collator, train, objective, **options)

        if rank == 0:
            tasks = sorted({r["task_id"] for r in train_rows}) or [recipe.task]
            cfg, terms = config["model"], source["dataset"]["terms"]
            meta: dict[str, Any] = dict(metiscraft_version=__version__, task=recipe.task)
            meta.update(task_ids=tasks, serve=config["serve"], readout=config["readout"])
            portable = {k: cfg[k] for k in ("base", "dtype", "max_length")}
            meta.update(finetune=cfg["finetune"], model=portable, base=base, **source)
            meta.update(train=summary, commercial_use=trace.commercial_use(terms))
            artifact = trace.save_artifact(model, run / "artifact", meta)
            evaluate_run(recipe, dv, model, tokenizer, run, artifact, device, train_rows)
        if world > 1:
            dist.barrier()
        return run


def _evaluate_splits(splits, scores_for, calibration, output_dir, priors=None):
    results, models = {}, {"model": None}
    if calibration is not None:
        models["model + temperature"] = calibration
    with new_directory(output_dir) if output_dir else nullcontext() as stage:
        for split in dict.fromkeys(splits):
            rows = scores_for(split)
            if stage:
                rows = iter_write_jsonl(stage / f"{split}.predictions.jsonl", rows)
            results[split] = evaluate_methods(rows, models, priors)
        if stage:
            write_json(stage / "metrics.json", results)
    return results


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
    options: dict[str, Any] = dict(batch_size=train.batch_size, bf16=train.bf16, device=device)
    options["offsets"] = prior_shift(meta.get("train"))

    def scores_for(split):
        return iter_predictions(model, dv.iter_rows(split, limit), collator, **options)

    split, calibration = recipe.calibrate.split, None
    if recipe.calibrate.method == "temperature" and dv.has_split(split):
        calibration = fit_calibration(scores_for(split))
        trace.save_calibration(calibration, run / "calibration", artifact, split)
    priors = None
    if "prior" in recipe.eval.baselines:
        rows = train_rows or (dv.iter_rows(split, limit) if dv.has_split(split) else ())
        records = map(Record.model_validate, rows)
        targets = (dict(record_fields(r), target=target_vector(r)) for r in records)
        priors = prior_probabilities(targets)

    results = _evaluate_splits(recipe.eval.splits, scores_for, calibration, run / "eval", priors)
    header: dict[str, Any] = dict(task=recipe.task, run=run.name, dataset=f"{dv.name}@{dv.version}")
    header.update(base=recipe.model.base, finetune=recipe.model.finetune.kind)
    header["readout"] = f"{recipe.readout.kind} ({recipe.readout.layout})"
    header["recipe_sha256"] = meta["recipe_sha256"]
    header["resolved_config_sha256"] = meta.get("resolved_config_sha256") or recipe.sha256()
    header["calibration"] = (calibration or {}).get("temperatures")
    if (git := run / "git.json").is_file():
        info = _read_json(git)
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
    batch_size: int = DEFAULT_BATCH_SIZE,
    output_dir: Path | None = None,
    allow_legacy_artifact: bool = False,
    base_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a sealed artifact on any prepared dataset; temperatures come from its run."""
    from metiscraft.serve.predictor import Predictor

    paths: dict[str, Any] = dict(calibration_dir=calibration_dir, base_path=base_path)
    predictor = Predictor.load(artifact, allow_legacy_artifact=allow_legacy_artifact, **paths)
    dv = resolve_version(require_path(resolve_paths(), "data_root"), dataset, version)
    dv.verify()
    if output_dir is not None:
        output_dir = Path(output_dir)
        # 写入封存目录会使下一次校验失败。Keep exports outside sealed inputs.
        for parent in output_dir.resolve().parents:
            if (parent / "SHA256SUMS").is_file():
                raise ValueError(f"output_dir must be outside sealed directory {parent}")

    def scores_for(split):
        return predictor._scores(dv.iter_rows(split, max_eval), batch_size)

    return _evaluate_splits(splits, scores_for, predictor.calibration, output_dir)
