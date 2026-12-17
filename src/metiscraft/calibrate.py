"""Temperature scaling per (task, judgment type), fitted on the calib split only (design §8)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import torch

from metiscraft.judgments import batch_loss
from metiscraft.train.collate import _columns, _mask

MIN_T, MAX_T = 0.05, 20.0


def _stack(preds: Sequence[dict[str, Any]]):
    widths = [len(p["scores"]) for p in preds]
    if widths != [len(p["target"]) for p in preds]:
        raise ValueError("calibration scores and targets must have the same shape")
    scores, targets = [p["scores"] for p in preds], [p["target"] for p in preds]
    return _columns(scores, torch.float64), _mask(widths), _columns(targets, torch.float64)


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


def fit_calibration(preds: Iterable[dict[str, Any]], min_rows: int = 20) -> dict[str, Any]:
    """Temperatures keyed ``"<task_id>|<kind>"``, plus a per-kind fallback ``"*|<kind>"``."""
    groups, by_kind = defaultdict(list), defaultdict(list)
    for p in preds:
        if p.get("target") is not None:
            groups[p["task_id"], p["kind"]].append(p)
            by_kind[p["kind"]].append(p)
    counts = {f"*|{kind}": len(rows) for kind, rows in by_kind.items()}
    temps = {f"*|{kind}": fit_temperature(kind, rows) for kind, rows in by_kind.items()}
    for (task, kind), rows in groups.items():
        if (n := len(rows)) >= min_rows:
            # 单任务样本与全局组完全相同，复用拟合结果。Reuse identical single-task fits.
            key, fallback = f"{task}|{kind}", f"*|{kind}"
            counts[key] = n
            temps[key] = temps[fallback] if n == len(by_kind[kind]) else fit_temperature(kind, rows)
    return {"method": "temperature", "temperatures": temps, "rows": counts}


def temperature_for(calibration: dict[str, Any] | None, task_id: str, kind: str) -> float:
    return calibration_for(calibration, task_id, kind)["temperature"]


def calibration_for(calibration: dict[str, Any] | None, task_id: str, kind: str) -> dict[str, Any]:
    """Resolve a temperature once, including the reason for any fallback."""
    temps = calibration["temperatures"] if calibration else {}
    task, fallback = f"{task_id}|{kind}", f"*|{kind}"
    group = task if task in temps else fallback
    if group in temps:
        reason = None if group == task else "task_temperature_unavailable"
        return dict(temperature=temps[group], group=group, fallback_reason=reason)
    reason = "kind_temperature_unavailable" if calibration else "uncalibrated"
    return dict(temperature=1.0, group=None, fallback_reason=reason)
