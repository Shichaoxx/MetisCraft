"""Run a DecisionModel over records and keep raw scores with aligned targets.

``offsets`` (from :func:`metiscraft.judgments.prior_shift`) are subtracted per judgment type,
so the stored scores sit on the data's own prior scale even when training reweighted classes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import islice
from typing import Any

import torch

from metiscraft.data.contract import Record
from metiscraft.judgments import target_vector
from metiscraft.modeling.prompts import choices_of
from metiscraft.train.collate import Collator, to_device


def batches(rows, batch_size: int):
    """按需读取一批，兼容一次性输入。Read a bounded batch from any iterable."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    # CLI 或调用者已经切好的一批直接复用。Reuse pre-batched lists from callers.
    if isinstance(rows, list) and 0 < len(rows) <= batch_size:
        yield rows
        return
    source = iter(rows)
    while batch := list(islice(source, batch_size)):
        yield batch


def record_fields(record: Record) -> dict[str, Any]:
    """先验与模型按同一候选顺序对齐。Use the same option order for prior and model."""
    return {
        "id": record.id,
        "task_id": record.task_id,
        "kind": record.question.type,
        "choice_ids": [c.id for c in choices_of(record)],
    }


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    rows: Iterable[dict[str, Any] | Record],
    collator: Collator,
    *,
    batch_size: int,
    device: torch.device,
    bf16: bool = True,
    usage: dict[str, int] | None = None,
    supervised: bool = True,
    offsets: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    was_training = model.training
    if was_training:
        model.eval()
    use_bf16 = bf16 and device.type == "cuda"
    out: list[dict[str, Any]] = []
    try:
        for group in batches(rows, batch_size):
            chunk = [r if isinstance(r, Record) else Record.model_validate(r) for r in group]
            batch = collator(chunk, targets=False)
            if usage is not None:
                # 在 CPU 统计非填充位置，含每条候选序列。Count all unpadded pair rows on CPU.
                usage["input_tokens"] += int(batch["attention_mask"].sum())
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                scores = model(to_device(batch, device))
            scores = scores.float().cpu()
            # 一批只跨一次张量与 Python 的边界。Convert scores to lists once per batch.
            if offsets:
                shifts = [offsets.get(rec.question.type, 0.0) for rec in chunk]
                scores = scores - scores.new_tensor(shifts)[:, None]
            for rec, values in zip(chunk, scores.tolist(), strict=True):
                entry = record_fields(rec)
                entry["scores"] = values[: rec.target_size()]
                if supervised and rec.supervision is not None:
                    entry["target"] = target_vector(rec)
                    entry["labels"] = rec.supervision.labels
                    entry["has_hard_label"] = rec.hard_label_status()
                    if rec.supervision.soft is not None:
                        entry["soft"] = list(rec.supervision.soft)
                out.append(entry)
    finally:
        if was_training:
            model.train()
    return out
