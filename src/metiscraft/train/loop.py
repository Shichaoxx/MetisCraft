"""A small, explicit training loop (design §7).

The loss of one optimizer step is the sum of per-question losses divided by the number
of questions in the whole step, across gradient-accumulation micro-batches and ranks.
Each micro-batch therefore back-propagates ``loss_sum * world_size / n_global``; DDP
averages gradients over ranks, which turns that into the global mean.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from contextlib import nullcontext
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler

from metiscraft.config import ObjectiveConfig, TrainConfig, _require
from metiscraft.data.contract import Record
from metiscraft.judgments import batch_loss, completion_loss, target_vector
from metiscraft.train.collate import Collator, _forward, to_device


def dist_info() -> tuple[int, int]:
    active = dist.is_available() and dist.is_initialized()
    return (dist.get_rank(), dist.get_world_size()) if active else (0, 1)


def param_groups(model: torch.nn.Module, cfg: TrainConfig) -> list[dict[str, Any]]:
    head = getattr(model, "head", None)
    head_params = [p for p in head.parameters() if p.requires_grad] if head is not None else []
    excluded = set(head_params)
    backbone = [p for p in model.parameters() if p.requires_grad and p not in excluded]
    rates = ((backbone, cfg.lr), (head_params, cfg.head_lr))
    groups = [{"params": params, "lr": lr} for params, lr in rates if params]
    _require(bool(groups), "nothing to train: no parameter requires grad")
    return groups


def pos_weight_for(
    rows: Sequence[dict[str, Any]], objective: ObjectiveConfig
) -> torch.Tensor | None:
    weight = objective.pos_weight
    if weight != "auto":
        return None if weight == "none" else torch.tensor(float(weight))
    pos = neg = 0
    for row in rows:
        if row["question"]["type"] == "multi_label":
            targets = target_vector(Record.model_validate(row))
            positive = sum(targets)
            pos, neg = pos + positive, neg + len(targets) - positive
    return torch.tensor(min(max(neg / pos, 1.0), 100.0)) if pos else None


def accumulate(
    net: torch.nn.Module,
    micro: Sequence[dict[str, Any]],
    objective: ObjectiveConfig,
    *,
    device: torch.device,
    world: int = 1,
    use_bf16: bool = False,
    pos_weight: torch.Tensor | None = None,
) -> tuple[float, int]:
    """Forward and backward for one optimizer step; gradients equal those of the global mean."""
    n_global = n_local = sum(len(b["kinds"]) for b in micro)
    if world > 1:
        count = torch.tensor(n_local, device=device)
        dist.all_reduce(count)
        n_global = int(count)
    loss_sum_total = torch.zeros((), device=device, dtype=torch.float64)
    criterion = partial(batch_loss, brier_weight=objective.brier_weight, pos_weight=pos_weight)
    for index, batch in enumerate(micro, 1):
        batch = to_device(batch, device)
        with nullcontext() if world == 1 or index == len(micro) else net.no_sync():
            scores = _forward(net, batch, use_bf16)
            if objective.kind == "completion":
                loss_sum, _ = completion_loss(scores, batch["answer_ids"])
            else:
                loss_sum, _ = criterion(scores, batch["mask"], batch["targets"], batch["kinds"])
            (loss_sum * world / n_global).backward()
        loss_sum_total += loss_sum.detach()
    return float(loss_sum_total), n_local


def train_loop(
    model: torch.nn.Module,
    rows: Sequence[dict[str, Any]],
    collator: Collator,
    cfg: TrainConfig,
    objective: ObjectiveConfig,
    *,
    device: torch.device,
    net: torch.nn.Module | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Train ``model`` in place; ``net`` is the DDP wrapper when running distributed."""
    rank, world = dist_info()
    net = net or model
    if world > 1:
        sampler = DistributedSampler(rows, world, rank, shuffle=True, seed=cfg.seed)
    else:
        sampler = RandomSampler(rows, generator=torch.Generator().manual_seed(cfg.seed))
    loader = DataLoader(rows, batch_size=cfg.batch_size, sampler=sampler, collate_fn=collator)
    length = len(loader)
    if not length:
        raise ValueError("training requires at least one micro-batch")
    # 每轮尾批单独更新，最后一轮可只用一部分。Flush each epoch, including a fractional tail.
    steps_per_epoch = 1 + (length - 1) // cfg.grad_accum
    full, tail = (0, 0) if cfg.max_steps else divmod(math.ceil(length * cfg.epochs), length)
    total = cfg.max_steps or full * steps_per_epoch + math.ceil(tail / cfg.grad_accum)

    from transformers import get_scheduler

    groups = param_groups(model, cfg)
    params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    scheduler = get_scheduler(cfg.scheduler, optimizer, int(cfg.warmup_ratio * total), total)
    # 整轮复用设备与精度设置。Keep device and precision settings fixed for this run.
    options: dict[str, Any] = dict(device=device, world=world)
    options["use_bf16"] = cfg.bf16 and device.type == "cuda"
    if (pos_weight := pos_weight_for(rows, objective)) is not None:
        options["pos_weight"] = pos_weight.to(device)
    model.train()
    start = time.monotonic()
    consumed = presentations = 0
    log_context = open(log_path, "a", encoding="utf-8") if log_path and rank == 0 else nullcontext()
    with log_context as log:
        for step in range(1, total + 1):
            epoch, offset = divmod(step - 1, steps_per_epoch)
            if offset == 0:
                if isinstance(sampler, DistributedSampler):
                    sampler.set_epoch(epoch)
                # 严格限长，避免在轮末额外推进采样器。Never advance a sampler past the epoch.
                batches = islice(loader, tail if tail and epoch == full else length)
            micro = list(islice(batches, min(cfg.grad_accum, length)))
            consumed += len(micro)
            loss_sum_total, n_local = accumulate(net, micro, objective, **options)
            presentations += n_local * world
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            last = dict(step=step, epoch=epoch, loss=loss_sum_total / max(n_local, 1))
            last.update(grad_norm=float(grad_norm), lr=scheduler.get_last_lr()[0])
            last["elapsed_s"] = round(time.monotonic() - start, 2)
            if log is not None and (step % cfg.logging_steps == 0 or step == total):
                print(json.dumps(last, allow_nan=False), file=log, flush=True)
    summary = dict(steps=total, epochs_seen=epoch + 1, micro_batches=consumed)
    weight = None if pos_weight is None else float(pos_weight)
    return dict(summary, sample_presentations=presentations, last=last, pos_weight=weight)
