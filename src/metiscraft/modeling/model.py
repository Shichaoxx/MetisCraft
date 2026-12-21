"""DecisionModel: a backbone plus one readout (design §6).

Shapes: B batch, T sequence, d hidden, V vocabulary, K targets, R pair sequences.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from metiscraft.config import ReadoutConfig


class ScalarHead(nn.Module):
    """h_k [.., d] -> s_k [..]; kept in fp32 and saved separately from the adapter."""

    def __init__(self, hidden_size: int, width: int, dropout: float = 0.0) -> None:
        super().__init__()
        # 保持初始化顺序和旧权重键名。Keep initialization order and checkpoint keys.
        hidden, output = nn.Linear(hidden_size, width), nn.Linear(width, 1)
        self.net = nn.Sequential(hidden, nn.GELU(), nn.Dropout(dropout), output)
        nn.init.normal_(output.weight, std=0.02)
        nn.init.zeros_(output.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h.float()).squeeze(-1)


class PointerHead(nn.Module):
    """分别投影决策与选项，然后做缩放点积。Project decision and options for scaled dot products."""

    def __init__(self, hidden_size: int, width: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.q, self.k = nn.Linear(hidden_size, width), nn.Linear(hidden_size, width)
        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(width)

    def forward(self, decision: torch.Tensor, choices: torch.Tensor) -> torch.Tensor:
        query = self.q(self.dropout(decision.float())).unsqueeze(1)
        keys = self.k(self.dropout(choices.float()))
        return (query * keys).sum(dim=-1) * self.scale


def _plain_linear(head, device):
    """仅对同设备、无定制逻辑的线性头直接读取权重。Select unmodified local linear weights."""
    # GPU 的批量点积与完整投影可能舍入到不同的 BF16 分数。
    # GPU batched dot products can round differently from the full BF16 projection.
    if device.type != "cpu":
        return False
    if type(head) is not nn.Linear or head.bias is not None:
        return False
    if head._forward_hooks or head._forward_pre_hooks or "forward" in vars(head):
        return False
    w = head.weight
    local = w.device == device and w.is_floating_point() and w.is_contiguous()
    return local and not hasattr(head, "_hf_hook")


class DecisionModel(nn.Module):
    def __init__(self, backbone: nn.Module, readout: ReadoutConfig, hidden_size: int) -> None:
        super().__init__()
        self.backbone, self.readout = backbone, readout
        self.head: ScalarHead | PointerHead | None = None
        if readout.kind != "answer_token":
            head = PointerHead if readout.kind == "pointer" else ScalarHead
            self.head = head(hidden_size, readout.head.hidden, readout.head.dropout)
            # 跳过未使用的独立词表头，保留与主干共享的权重。
            # Skip the unused untied LM head and keep weights shared with the decoder.
            output = set(backbone.get_output_embeddings().parameters())
            for param in output.difference(backbone.get_decoder().parameters()):
                param.requires_grad_(False)

    def hidden(self, input_ids, attention_mask, position_ids) -> torch.Tensor:
        decoder = self.backbone.get_decoder()
        out = decoder(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        return out.last_hidden_state  # [B, T, d], after the final norm

    def forward(self, batch: dict) -> torch.Tensor:
        """Raw scores [B, K]; padded columns are meaningless and masked by the caller.

        For completion training (``answer_ids`` in the batch, answer code appended to the
        input) it returns instead the full-vocabulary logits [B, 2, V] at the last prompt
        position and at the code, which predict the code and the end-of-sequence token.
        """
        h = self.hidden(batch["input_ids"], batch["attention_mask"], batch["position_ids"])
        kind = self.readout.kind
        if kind == "answer_token":
            head = self.backbone.get_output_embeddings()
            if "answer_ids" in batch:
                return head(h[:, -2:]).float()  # [B, 2, V]
            codes = batch["codes"]
            # 标准线性头仅投影候选行，保留训练、量化及定制头的原始计算。
            # Project selected rows only for plain linear inference without adapters or hooks.
            inference = not (torch.is_grad_enabled() or self.training)
            if inference and _plain_linear(head, h.device) and codes.numel() <= 1024:
                weights = nn.functional.embedding(codes, head.weight)
                z = torch.bmm(weights, h[:, -1, :, None]).squeeze(-1).float()
            else:
                z = head(h[:, -1]).float().gather(1, codes)
            if z.size(1) > 1 and ("kinds" not in batch or "noul" in batch["kinds"]):
                z[:, 0] = torch.where(batch["noul_rows"], z[:, 0] - z[:, 1], z[:, 0])
            return z[:, : batch["mask"].size(1)]
        if self.readout.layout == "pairs" and "pair_row" in batch:
            s = self.head(h[:, -1])  # [R]
            # 手工组批也可传列表索引。Accept list indices from custom collators as well.
            scores = s.new_zeros(batch["mask"].shape)
            scores[batch["pair_row"], batch["pair_col"]] = s
            return scores
        # 只沿隐层宽度展开索引。Expand across hidden features, never across samples.
        idx = batch["positions"].unsqueeze(-1).expand(-1, -1, h.size(-1))
        candidates = h.gather(1, idx)
        return self.head(h[:, -1], candidates) if kind == "pointer" else self.head(candidates)
