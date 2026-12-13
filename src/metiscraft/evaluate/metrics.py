"""Metrics per judgment type (design §5, §8). One place defines every metric."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from metiscraft.calibrate import temperature_for
from metiscraft.data.contract import hard_label_status
from metiscraft.judgments import SOFTMAX_TYPES, probabilities
from metiscraft.modeling.prompts import NULL_OPTION

ECE_BINS = 15
ECE_NOTE = (
    "ECE uses 15 equal-width bins; confidence is the top-1 probability for choice and score, "
    "and the positive-class probability for noul and for each multi_label candidate."
)
EPS = 1e-12


def ece(confidence: np.ndarray, outcome: np.ndarray, bins: int = ECE_BINS) -> float | None:
    confidence = np.asarray(confidence, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    if confidence.size == 0:
        return None
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        sel = index == b
        if sel.any():
            total += abs(outcome[sel].mean() - confidence[sel].mean()) * sel.sum()
    return float(total / confidence.size)


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    labels = labels.astype(bool)
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return None
    # 并列项共用首尾名次的均值。Tied scores share the mean of their one-based ranks.
    _, groups, counts = np.unique(scores, return_inverse=True, return_counts=True, equal_nan=False)
    mean_ranks = counts.cumsum() - (counts - 1) / 2
    positive_rank_sum = mean_ranks[groups[labels]].sum()
    return float((positive_rank_sum - pos * (pos + 1) / 2) / (pos * neg))


def macro_f1(gold: Sequence[int], pred: Sequence[int]) -> float:
    """按金标和预测的并集计算宏 F1。Include every class observed on either side."""
    # 分母为两侧计数之和，避免逐类别重复扫描。Count both sides in one pass.
    _, bins, counts = np.unique([*gold, *pred], return_inverse=True, return_counts=True)
    labels, guesses = np.split(bins, 2)
    hits = np.bincount(labels[labels == guesses], minlength=len(counts))
    return float(np.mean(2 * hits / counts))


def _binary_f1(labels, guesses, axis=None):
    positives = labels.sum(axis) + guesses.sum(axis)
    return 2 * (labels & guesses).sum(axis) / np.maximum(positives, 1)


def _gold_index(pred: dict[str, Any]) -> int:
    if pred["kind"] == "score":
        return int(pred["labels"])
    return pred["choice_ids"].index(NULL_OPTION.id if pred["labels"] is None else pred["labels"])


def _losses(p, y, widths=None):
    """分类题按题累加，二元题按候选平均。Sum by question for categorical targets only."""
    losses = -y * np.log(p)
    errors = (p - y) ** 2
    if widths is None:
        losses -= (1 - y) * np.log(1 - p)
    else:
        ends = np.cumsum(widths)[:-1]
        losses = [row.sum() for row in np.split(losses, ends)]
        errors = [row.sum() for row in np.split(errors, ends)]
    return float(np.mean(losses)), float(np.mean(errors))


def _hard_metrics(kind, hard):
    preds, probs = zip(*hard, strict=True)
    shared = kind != "noul" and len({tuple(r["choice_ids"]) for r in preds}) == 1
    if kind in SOFTMAX_TYPES:
        gold = [_gold_index(r) for r in preds]
        top = [int(np.argmax(q)) for q in probs]
        correct = np.equal(gold, top)
        confidence = [q[i] for q, i in zip(probs, top, strict=True)]
        p_gold = np.clip([q[g] for q, g in zip(probs, gold, strict=True)], EPS, 1.0)
        brier = [
            sum((pi - float(i == g)) ** 2 for i, pi in enumerate(q))
            for q, g in zip(probs, gold, strict=True)
        ]
        out = {
            "accuracy": float(correct.mean()),
            "nll": float(-np.mean(np.log(p_gold))),
            "brier": float(np.mean(brier)),
            "ece": ece(confidence, correct),
        }
        if shared:
            out["macro_f1"] = macro_f1(gold, top)
        if kind == "score":
            expected = [sum(i * pi for i, pi in enumerate(q)) for q in probs]
            out["mae_expected"] = float(np.mean(np.abs(np.subtract(expected, gold))))
        return out

    # 是非题与多标签共用二元概率指标，多标签按实际候选展开。
    # Binary and multi-label metrics count only the actual Bernoulli events.
    if kind == "noul":
        p = np.clip([q[0] for q in probs], EPS, 1 - EPS)
        y = np.array([r["labels"] for r in preds], dtype=float)
        out = {"accuracy": float(np.mean((p >= 0.5) == y)), "auc": binary_auc(p, y)}
    else:
        targets, exact = [], []
        for row, q in hard:
            positives = set(row["labels"] or [])
            labels = [cid in positives for cid in row["choice_ids"]]
            targets.extend(labels)
            exact.append(all((pi >= 0.5) == yi for pi, yi in zip(q, labels, strict=True)))
        p = np.clip(np.concatenate(probs), EPS, 1 - EPS)
        y = np.asarray(targets, dtype=float)
        labels, guesses = y == 1, p >= 0.5
        out = {"exact_match": float(np.mean(exact)), "micro_f1": float(_binary_f1(labels, guesses))}
    out["nll"], out["brier"] = _losses(p, y)
    out["ece"] = ece(p, y)
    if shared:
        shape = (len(preds), -1)
        f1 = _binary_f1(labels.reshape(shape), guesses.reshape(shape), axis=0)
        out["macro_f1"] = float(np.mean(f1))
    return out


def metrics_for_kind(
    kind: str, preds: Sequence[dict[str, Any]], probs: Sequence[Sequence[float]]
) -> dict[str, Any]:
    """Report hard-gold and soft-target metrics on their own counted subsets.

    ``nll``/``brier`` and decision metrics use known hard labels only.
    ``nll_soft``/``brier_soft`` use every supplied soft target, including rows
    that also have hard gold. Unknown legacy nulls never become hard gold.
    """
    hard, soft, unknown = [], [], 0
    for row, probability in zip(preds, probs, strict=True):
        known = hard_label_status(
            kind,
            row.get("labels"),
            row.get("soft"),
            allow_null=NULL_OPTION.id in row.get("choice_ids", []),
            declared=row.get("has_hard_label"),
        )
        if known is True:
            hard.append((row, probability))
        unknown += known is None
        if row.get("soft") is not None:
            target = np.asarray(row["soft"], dtype=float)
            estimate = np.asarray(probability, dtype=float)
            if target.shape != estimate.shape:
                raise ValueError("soft targets and probabilities must have the same shape")
            soft.append((target, estimate))
    reasons: dict[str, str] = {}
    out: dict[str, Any] = {
        "n": len(preds),
        "n_hard": len(hard),
        "n_soft": len(soft),
        "n_hard_unknown": unknown,
    }
    if hard:
        out.update(_hard_metrics(kind, hard))
        if kind == "noul" and out["auc"] is None:
            reasons["auc"] = "hard_labels_have_only_one_class"
    else:
        if kind == "multi_label":
            names = ["exact_match", "micro_f1", "macro_f1"]
        else:
            names = ["accuracy", "auc" if kind == "noul" else "macro_f1"]
        names.extend(("nll", "brier", "ece"))
        if kind == "score":
            names.append("mae_expected")
        out.update(dict.fromkeys(names))
        reasons.update(dict.fromkeys(names, "no_known_hard_labels"))
    if soft:
        targets, estimates = zip(*soft, strict=True)
        p = np.clip(np.concatenate(estimates), EPS, 1 - EPS)
        widths = [len(t) for t in targets] if kind in SOFTMAX_TYPES else None
        out["nll_soft"], out["brier_soft"] = _losses(p, np.concatenate(targets), widths)
    else:
        out.update(nll_soft=None, brier_soft=None)
        reasons.update(nll_soft="no_soft_targets", brier_soft="no_soft_targets")
    if out["n_hard_unknown"]:
        reasons["hard_label_status"] = "legacy_null_with_soft_is_ambiguous"
    if reasons:
        out["undefined_reasons"] = reasons
    return out


def evaluate(
    preds: Sequence[dict[str, Any]], calibration: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Metrics per judgment type; probabilities use the calibration's temperatures if given."""

    def probability(row):
        kind = row["kind"]
        return probabilities(
            kind, row["scores"], temperature_for(calibration, row["task_id"], kind)
        )

    return _group_metrics(preds, probability)


def _group_metrics(preds, probability):
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in preds:
        if "labels" in p or p.get("soft") is not None:
            by_kind[p["kind"]].append(p)
    return {
        kind: metrics_for_kind(kind, rows, [probability(r) for r in rows])
        for kind, rows in sorted(by_kind.items())
    }


def _prior_key(row):
    return row["task_id"], row["kind"], tuple(row["choice_ids"])


def prior_probabilities(train_preds: Iterable[dict[str, Any]]) -> dict[tuple, list[float]]:
    """Mean training target per (task, kind, option set): the no-information baseline."""
    sums = defaultdict(float)
    counts: dict[tuple, int] = defaultdict(int)
    for p in train_preds:
        key = _prior_key(p)
        sums[key] += np.asarray(p["target"], dtype=float)
        counts[key] += 1
    return {k: (sums[k] / counts[k]).tolist() for k in sums}


def evaluate_prior(
    preds: Sequence[dict[str, Any]], priors: dict[tuple, list[float]]
) -> dict[str, Any]:
    def probability(row):
        key = _prior_key(row)
        if key in priors:
            return priors[key]
        _, kind, ids = key
        if kind == "noul":
            return [0.5]
        k = max(1, len(ids))
        return [0.5 if kind == "multi_label" else 1.0 / k] * k

    return _group_metrics(preds, probability)
