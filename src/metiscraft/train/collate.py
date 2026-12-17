"""Batch records into tensors for DecisionModel.

All sequences are left-padded and ``position_ids`` are derived from the attention mask,
so padding never shifts positions. Batches may mix judgment types.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import torch

from metiscraft.config import ReadoutConfig
from metiscraft.data.contract import Record
from metiscraft.judgments import answer_index, target_vector
from metiscraft.modeling.prompts import Encoded, PromptBuilder


def left_pad(seqs: Sequence[list[int]], pad_id: int):
    width = max(map(len, seqs))
    offsets = [width - len(seq) for seq in seqs]
    rows = [[pad_id] * n + seq if n else seq for n, seq in zip(offsets, seqs, strict=True)]
    ids = torch.tensor(rows, dtype=torch.long)
    positions = torch.arange(width) - torch.tensor(offsets)[:, None]
    return ids, (positions >= 0).long(), positions.clamp_min(0), offsets


def _mask(widths: list[int]) -> torch.Tensor:
    return torch.arange(max(widths)) < torch.tensor(widths)[:, None]


def _columns(rows, dtype=None) -> torch.Tensor:
    """组批和校准共用右填充。Right-pad candidates and calibration data alike."""
    width = max(map(len, rows))
    # 变长列表一次转换，校准张量和数组保留原设备。Batch lists once, keeping tensors on device.
    if dtype is not None and not all(isinstance(row, list) for row in rows):
        tensors = [torch.as_tensor(row, dtype=dtype) for row in rows]
        return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
    padded = [row if len(row) == width else row + [0] * (width - len(row)) for row in rows]
    return torch.tensor(padded, dtype=dtype)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    # 同一流内依次复制和前向，避免每个张量单独同步。Queue CUDA copies before the forward pass.
    cuda = torch.device(device).type == "cuda"
    items = batch.items()
    return {k: v.to(device, non_blocking=cuda) if torch.is_tensor(v) else v for k, v in items}


def _records(rows):
    """组批及推理都保留已验证的记录。Keep validated records for collation and inference."""
    return [r if isinstance(r, Record) else Record.model_validate(r) for r in rows]


def _forward(model, batch, use_bf16):
    """仅前向计算使用混合精度，损失和预测共用 fp32。Keep losses and scores in fp32."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        scores = model(batch)
    return scores.float()


class Collator:
    def __init__(
        self,
        tokenizer,
        readout: ReadoutConfig,
        max_length: int,
        *,
        train: bool = False,
        seed: int = 0,
        ordinal_sigma: float | None = None,
        completion: bool = False,
    ) -> None:
        # 补全时输入追加答案码，EOS 仅作目标。Reserve the code, not EOS, in the input.
        self.builder = PromptBuilder(tokenizer, max_length - int(completion), readout.prompt)
        self.readout, self.train = readout, train
        self.rng = random.Random(seed)
        self.ordinal_sigma, self.completion = ordinal_sigma, completion
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = self.eos_id if (pad := tokenizer.pad_token_id) is None else pad

    def encode(self, record: Record) -> Encoded:
        r, builder = self.readout, self.builder
        if r.kind == "answer_token":
            return builder.answer_token(record)
        if r.layout == "pairs":
            return builder.candidate_pairs(record)
        order = None
        if self.train and r.shuffle_train and (size := record.target_size()) > 1:
            order = list(range(size))
            self.rng.shuffle(order)
        return (builder.kev if r.kind == "pointer" else builder.candidate_list)(record, order)

    def __call__(self, rows: Sequence[dict[str, Any] | Record], *, targets=True) -> dict[str, Any]:
        records = _records(rows)
        encoded = list(map(self.encode, records))
        mask = _mask([r.target_size() for r in records])
        kinds = [e.kind for e in encoded]
        batch: dict[str, Any] = dict(mask=mask, kinds=kinds, ids=[r.id for r in records])
        # 读出布局由组批器统一选定，题型可以不同。Mixed kinds share one encoded layout.
        layout = encoded[0]
        if layout.pairs:
            # 组批在 CPU 上完成，非零坐标与逐题展开的候选顺序相同。
            # The CPU mask's row-major coordinates match the flattened candidate order.
            seqs = [pair for e in encoded for pair in e.pairs]
            batch["pair_row"], batch["pair_col"] = mask.nonzero(as_tuple=True)
        elif self.completion:
            # 直接取追加的答案码，避免再对齐一次。Reuse the exact code appended to each prompt.
            pairs = zip(records, encoded, strict=True)
            seqs = [e.input_ids + [e.codes[answer_index(r)]] for r, e in pairs]
            batch["answer_ids"] = torch.tensor([[seq[-1], self.eos_id] for seq in seqs])
        else:
            seqs = [e.input_ids for e in encoded]
        ids, am, pos, offsets = left_pad(seqs, self.pad_id)
        batch.update(input_ids=ids, attention_mask=am, position_ids=pos)
        if layout.codes:
            batch["codes"] = _columns([e.codes for e in encoded])
            batch["noul_rows"] = torch.tensor([kind == "noul" for kind in kinds])
        elif layout.positions:
            shifted = zip(encoded, offsets, strict=True)
            batch["positions"] = _columns([[p + off for p in e.positions] for e, off in shifted])
        if targets and all(r.supervision is not None for r in records):
            batch["targets"] = _columns([target_vector(r, self.ordinal_sigma) for r in records])
        return batch
