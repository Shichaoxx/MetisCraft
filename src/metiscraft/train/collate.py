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


def _columns(rows: list[list]) -> torch.Tensor:
    """候选按原顺序右补零，真假位由 mask 标记。Right-pad candidate columns, preserving order."""
    width = max(map(len, rows))
    return torch.tensor([row + [0] * (width - len(row)) for row in rows])


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    # 同一流内依次复制和前向，避免每个张量单独同步。Queue CUDA copies before the forward pass.
    async_copy = torch.device(device).type == "cuda"
    return {
        k: v.to(device, non_blocking=async_copy) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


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
        self.readout = readout
        self.train = train
        self.rng = random.Random(seed)
        self.ordinal_sigma = ordinal_sigma
        self.completion = completion
        self.eos_id = tokenizer.eos_token_id
        pad = tokenizer.pad_token_id
        self.pad_id = pad if pad is not None else tokenizer.eos_token_id

    def encode(self, record: Record) -> Encoded:
        r = self.readout
        if r.kind == "answer_token":
            return self.builder.answer_token(record)
        if r.layout == "pairs":
            return self.builder.candidate_pairs(record)
        order = None
        if self.train and r.shuffle_train and (size := record.target_size()) > 1:
            order = list(range(size))
            self.rng.shuffle(order)
        build = self.builder.kev if r.kind == "pointer" else self.builder.candidate_list
        return build(record, order)

    def __call__(self, rows: Sequence[dict[str, Any] | Record], *, targets=True) -> dict[str, Any]:
        records = [r if isinstance(r, Record) else Record.model_validate(r) for r in rows]
        encoded = [self.encode(r) for r in records]
        sizes = [r.target_size() for r in records]
        mask = torch.arange(max(sizes)) < torch.tensor(sizes)[:, None]
        batch: dict[str, Any] = {
            "mask": mask,
            "kinds": [e.kind for e in encoded],
            "ids": [r.id for r in records],
        }
        if self.readout.kind == "candidate_scalar" and self.readout.layout == "pairs":
            # 组批在 CPU 上完成，非零坐标与逐题展开的候选顺序相同。
            # The CPU mask's row-major coordinates match the flattened candidate order.
            seqs = [pair for e in encoded for pair in e.pairs]
            batch["pair_row"], batch["pair_col"] = mask.nonzero(as_tuple=True)
        else:
            seqs = [e.input_ids for e in encoded]
            if self.completion:
                answers = [e.codes[answer_index(r)] for r, e in zip(records, encoded, strict=True)]
                seqs = [s + [a] for s, a in zip(seqs, answers, strict=True)]
                batch["answer_ids"] = torch.tensor([[a, self.eos_id] for a in answers])
        ids, am, pos, offsets = left_pad(seqs, self.pad_id)
        batch.update(input_ids=ids, attention_mask=am, position_ids=pos)
        if self.readout.kind == "answer_token":
            batch["codes"] = _columns([e.codes for e in encoded])
            batch["noul_rows"] = torch.tensor([e.kind == "noul" for e in encoded])
        elif "pair_row" not in batch:
            batch["positions"] = _columns(
                [[p + off for p in e.positions] for e, off in zip(encoded, offsets, strict=True)]
            )
        if targets and all(r.supervision is not None for r in records):
            batch["targets"] = _columns([target_vector(r, self.ordinal_sigma) for r in records])
        return batch
