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
        self.net = nn.Sequential(
            nn.Linear(hidden_size, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )
        nn.init.normal_(self.net[3].weight, std=0.02)
        nn.init.zeros_(self.net[3].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h.float()).squeeze(-1)


class PointerHead(nn.Module):
    """分别投影决策与选项，然后做缩放点积。Project decision and options for scaled dot products."""

    def __init__(self, hidden_size: int, width: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.q = nn.Linear(hidden_size, width)
        self.k = nn.Linear(hidden_size, width)
        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(width)

    def forward(self, decision: torch.Tensor, choices: torch.Tensor) -> torch.Tensor:
        query = self.q(self.dropout(decision.float())).unsqueeze(1)
        keys = self.k(self.dropout(choices.float()))
        return (query * keys).sum(dim=-1) * self.scale


class DecisionModel(nn.Module):
    def __init__(self, backbone: nn.Module, readout: ReadoutConfig, hidden_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.readout = readout
        head_args = (hidden_size, readout.head.hidden, readout.head.dropout)
        self.head: ScalarHead | PointerHead | None
        if readout.kind == "pointer":
            self.head = PointerHead(*head_args)
        elif readout.kind == "candidate_scalar":
            self.head = ScalarHead(*head_args)
        else:
            self.head = None
        if self.head is not None:
            # 跳过未使用的独立词表头，保留与主干共享的权重。
            # Skip the unused untied LM head and keep weights shared with the decoder.
            decoder_params = {id(p) for p in backbone.get_decoder().parameters()}
            for param in backbone.get_output_embeddings().parameters():
                if id(param) not in decoder_params:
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
        if self.readout.kind == "answer_token":
            if "answer_ids" in batch:
                return self.backbone.get_output_embeddings()(h[:, -2:]).float()  # [B, 2, V]
            head = self.backbone.get_output_embeddings()
            codes = batch["codes"]
            # 标准线性头仅投影候选行，保留训练、量化及定制头的原始计算。
            # Project selected rows only for plain linear inference without adapters or hooks.
            if (
                not torch.is_grad_enabled()
                and not self.training
                and type(head) is nn.Linear
                and head.bias is None
                and not head._forward_hooks
                and not head._forward_pre_hooks
                and head.weight.device == h.device
                and head.weight.is_floating_point()
                and head.weight.is_contiguous()
                and not hasattr(head, "_hf_hook")
                and codes.numel() <= 1024
            ):
                weights = head.weight.index_select(0, codes.flatten()).view(*codes.shape, -1)
                z = torch.bmm(weights, h[:, -1, :, None]).squeeze(-1).float()
            else:
                z = head(h[:, -1]).float().gather(1, codes)
            if z.size(1) > 1:
                z[:, 0] = torch.where(batch["noul_rows"], z[:, 0] - z[:, 1], z[:, 0])
            return z[:, : batch["mask"].size(1)]
        if self.readout.layout == "pairs" and "pair_row" in batch:
            s = self.head(h[:, -1])  # [R]
            scores = s.new_zeros(batch["mask"].shape)
            scores[batch["pair_row"], batch["pair_col"]] = s
            return scores
        idx = batch["positions"].unsqueeze(-1).expand(-1, -1, h.size(-1))  # [B, K, d]
        candidates = h.gather(1, idx)
        if self.readout.kind == "pointer":
            return self.head(h[:, -1], candidates)
        return self.head(candidates)  # [B, K]
