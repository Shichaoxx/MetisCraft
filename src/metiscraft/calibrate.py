"""Temperature scaling per (task, judgment type), fitted on the calib split only (design §8)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import torch

from metiscraft.judgments import batch_loss

MIN_T, MAX_T = 0.05, 20.0


def _stack(preds: Sequence[dict[str, Any]]):
    # 同宽批次一次转换，不等宽时按行补零。Use dense conversion or pad ragged rows.
    lengths = [len(p["scores"]) for p in preds]
    if lengths != [len(p["target"]) for p in preds]:
        raise ValueError("calibration scores and targets must have the same shape")
    width = max(lengths)
    mask = torch.arange(width) < torch.tensor(lengths)[:, None]

    def stack(key):
        rows = [p[key] for p in preds]
        if all(isinstance(row, (list, tuple)) and len(row) == width for row in rows):
            return torch.tensor(rows, dtype=torch.float64)
        tensors = [torch.as_tensor(row, dtype=torch.float64) for row in rows]
        return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)

    return stack("scores"), mask, stack("target")


def mean_nll(kind: str, preds: Sequence[dict[str, Any]], temperature: float = 1.0) -> float:
    scores, mask, targets = _stack(preds)
    loss, n = batch_loss(scores / temperature, mask, targets, [kind] * len(preds))
    return float(loss) / n


def fit_temperature(kind: str, preds: Sequence[dict[str, Any]]) -> float:
    scores, mask, targets = _stack(preds)
    kinds = [kind] * len(preds)
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss, n = batch_loss(scores / log_t.exp(), mask, targets, kinds)
        loss = loss / n
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp().clamp(MIN_T, MAX_T))


def fit_calibration(preds: Sequence[dict[str, Any]], min_rows: int = 20) -> dict[str, Any]:
    """Temperatures keyed ``"<task_id>|<kind>"``, plus a per-kind fallback ``"*|<kind>"``."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in preds:
        if p.get("target") is None:
            continue
        groups[(p["task_id"], p["kind"])].append(p)
        by_kind[p["kind"]].append(p)
    counts = {f"*|{kind}": len(rows) for kind, rows in by_kind.items()}
    temperatures = {f"*|{kind}": fit_temperature(kind, rows) for kind, rows in by_kind.items()}
    for (task, kind), rows in groups.items():
        if len(rows) < min_rows:
            continue
        # 单任务样本与全局组完全相同，复用拟合结果。Reuse identical single-task fits.
        key, fallback = f"{task}|{kind}", f"*|{kind}"
        counts[key] = len(rows)
        same = len(rows) == len(by_kind[kind])
        temperatures[key] = temperatures[fallback] if same else fit_temperature(kind, rows)
    return {"method": "temperature", "temperatures": temperatures, "rows": counts}


def temperature_for(calibration: dict[str, Any] | None, task_id: str, kind: str) -> float:
    return calibration_for(calibration, task_id, kind)["temperature"]


def calibration_for(calibration: dict[str, Any] | None, task_id: str, kind: str) -> dict[str, Any]:
    """Resolve a temperature once, including the reason for any fallback."""
    if not calibration:
        return {"temperature": 1.0, "group": None, "fallback_reason": "uncalibrated"}
    temps = calibration["temperatures"]
    for group, reason in (
        (f"{task_id}|{kind}", None),
        (f"*|{kind}", "task_temperature_unavailable"),
    ):
        if group in temps:
            return {"temperature": temps[group], "group": group, "fallback_reason": reason}
    return {"temperature": 1.0, "group": None, "fallback_reason": "kind_temperature_unavailable"}
