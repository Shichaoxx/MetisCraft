"""Metrics per judgment type (design §5, §8). One place defines every metric."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from metiscraft.calibrate import temperature_for
from metiscraft.data.contract import JUDGMENT_TYPES, NULL_OPTION_ID, hard_label_status
from metiscraft.judgments import SOFTMAX_TYPES, probabilities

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
    # 分箱后直接累加残差，每个样本只计一次。Accumulate signed residuals in one pass.
    residuals = np.bincount(index.ravel(), weights=(outcome - confidence).ravel())
    return float(np.abs(residuals).sum() / confidence.size)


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
    totals = Counter(gold) + Counter(pred)
    hits = Counter(g for g, p in zip(gold, pred, strict=True) if g == p)
    return float(np.mean([2 * hits[key] / count for key, count in totals.items()]))


def _binary_f1(labels, guesses, axis=None):
    positives = labels.sum(axis) + guesses.sum(axis)
    return 2 * (labels & guesses).sum(axis) / np.maximum(positives, 1)


def _hard_status(kind, row):
    null = NULL_OPTION_ID in row.get("choice_ids", ())
    declared = row.get("has_hard_label")
    return hard_label_status(
        kind, row.get("labels"), row.get("soft"), allow_null=null, declared=declared
    )


def _gold_index(kind, row):
    label, ids = row.get("labels"), row["choice_ids"]
    if kind == "score":
        if isinstance(label, np.integer):
            label = int(label)
        if type(label) is not int or not 0 <= label < len(ids):
            raise ValueError("expected a valid level index")
        return label
    return tuple(ids).index(NULL_OPTION_ID if label is None else label)


def _losses(p, y, questions=None):
    """分类按题、二元按事件取均值。Normalize by questions or Bernoulli events."""
    losses = -np.log(p) * y
    if questions is None:
        losses -= (1 - y) * np.log(1 - p)
        questions = p.size
    return float(losses.sum() / questions), float(np.square(p - y).sum() / questions)


def _hard_metrics(kind, hard):
    preds, probs = zip(*hard, strict=True)
    if kind != "noul":
        if any(len(r["choice_ids"]) != len(q) for r, q in hard):
            raise ValueError("choice_ids and probabilities must have the same shape")
        first = tuple(preds[0]["choice_ids"])
        shared = all(tuple(r["choice_ids"]) == first for r in preds)
        starts = np.cumsum([0, *map(len, probs[:-1])])
    if kind in SOFTMAX_TYPES:
        gold = [_gold_index(kind, r) for r in preds]
        top = [int(np.argmax(q)) for q in probs]
        correct = np.equal(gold, top)
        # 展平后直接在金标位置减一，无需逐题构造独热向量。
        # Subtract one at gold positions in a flat copy, including ragged rows.
        errors = np.concatenate(probs, dtype=float)
        confidence = errors[starts + top]
        p_gold = errors[starts + gold].clip(EPS, 1.0)
        errors[starts + gold] -= 1
        out = {
            "accuracy": float(correct.mean()),
            "nll": float(-np.mean(np.log(p_gold))),
            "brier": float(np.square(errors).sum() / len(preds)),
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
        targets = []
        for row in preds:
            positives = set(row["labels"] or [])
            targets.extend(cid in positives for cid in row["choice_ids"])
        p = np.clip(np.concatenate(probs), EPS, 1 - EPS)
        y, guesses = np.asarray(targets), p >= 0.5
        exact = np.logical_and.reduceat(y == guesses, starts)
        out = {"exact_match": float(exact.mean()), "micro_f1": float(_binary_f1(y, guesses))}
        if shared:
            shape = (len(preds), -1)
            out["macro_f1"] = float(_binary_f1(y.reshape(shape), guesses.reshape(shape), 0).mean())
    out["nll"], out["brier"] = _losses(p, y)
    out["ece"] = ece(p, y)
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
        known = _hard_status(kind, row)
        if known is True:
            hard.append((row, probability))
        unknown += known is None
        if row.get("soft") is not None:
            target, estimate = np.asarray(row["soft"], float), np.asarray(probability, float)
            if target.shape != estimate.shape:
                raise ValueError("soft targets and probabilities must have the same shape")
            soft.append((target, estimate))
    reasons: dict[str, str] = {}
    out = dict(n=len(preds), n_hard=len(hard), n_soft=len(soft), n_hard_unknown=unknown)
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
        n = len(soft) if kind in SOFTMAX_TYPES else None
        out["nll_soft"], out["brier_soft"] = _losses(p, np.concatenate(targets), n)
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
        t = temperature_for(calibration, row["task_id"], kind) if calibration else 1.0
        return probabilities(kind, row["scores"], t)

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
        size = 1 if kind == "noul" else max(1, len(ids))
        return [1 / size if kind in SOFTMAX_TYPES else 0.5] * size

    return _group_metrics(preds, probability)


def _decisions(kind, row):
    """按候选 ID 对齐，平局取原顺序首项。Resolve ties before canonicalizing IDs."""
    ids, scores, label = row.get("choice_ids", []), row["scores"], row.get("labels")
    if kind == "noul":
        if type(label) is not bool or len(scores) != 1:
            raise ValueError("noul needs a boolean label and one score")
        return ("false", "true"), {str(label).lower()}, {str(scores[0] >= 0).lower()}
    if not ids or len(ids) != len(scores) or len(set(ids)) != len(ids):
        raise ValueError("expected one score per unique candidate")
    # 等级顺序有含义，单选和多标签可重排。Only level order is semantic.
    key = tuple(ids if kind == "score" else sorted(ids))
    if kind == "multi_label":
        if not isinstance(label, list) or any(cid not in ids for cid in label):
            raise ValueError("expected a list of candidate labels")
        return key, set(label), {cid for cid, s in zip(ids, scores, strict=True) if s >= 0}
    return key, {ids[_gold_index(kind, row)]}, {ids[np.argmax(scores)]}


class _ClassCounts:
    def __init__(self):
        self.n = 0
        self.gold, self.pred, self.hits, self.errors = Counter(), Counter(), Counter(), Counter()

    def report(self, task, kind, ids):
        classes, scores, weighted = {}, [], 0.0
        for cid in ids:
            tp, g, p = self.hits[cid], self.gold[cid], self.pred[cid]
            precision, recall, f1 = tp / max(1, p), tp / max(1, g), 2 * tp / max(1, g + p)
            classes[cid] = dict(precision=precision, recall=recall, f1=f1, support=g, predicted=p)
            # 多标签按全部候选平均，分类只取出现过的类别。Use all multi-label columns.
            if kind == "multi_label" or g or p:
                scores.append(f1)
                weighted += g * f1
        summary = dict(task_id=task, kind=kind, n_hard=self.n, per_class=classes)
        if kind == "score":
            summary["choice_ids"] = list(ids)
        summary["macro_f1"] = sum(scores) / len(scores)
        summary["weighted_f1"] = weighted / max(1, self.gold.total())
        summary["confusions"] = [
            dict(gold=g, predicted=p, count=n) for (g, p), n in self.errors.most_common()
        ]
        return summary


def classification_report(preds: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """按任务、题型与候选集统计已知硬标签。Stream saved eval predictions by label space.

    Raw scores preserve the argmax and the sign under positive temperature scaling.
    Undefined precision, recall and F1 use zero. Multi-label errors have no unique pairing.
    """
    groups = defaultdict(_ClassCounts)
    n = 0
    for n, row in enumerate(preds, 1):
        if not isinstance(row, dict) or row.get("kind") not in JUDGMENT_TYPES:
            raise ValueError(f"row {n}: expected an eval prediction with a known kind")
        kind, task, scores = row["kind"], row.get("task_id"), row.get("scores")
        if not isinstance(task, str) or not isinstance(scores, (tuple, list)) or not scores:
            raise ValueError(f"row {n}: expected task_id and scores")
        if not all(type(s) in (float, int) and math.isfinite(s) for s in scores):
            raise ValueError(f"row {n}: expected finite scores")
        ids = row.get("choice_ids", ())
        if not isinstance(ids, (tuple, list)) or not all(isinstance(cid, str) for cid in ids):
            raise ValueError(f"row {n}: expected a list of candidate IDs")
        if row.get("has_hard_label") is not None and type(row["has_hard_label"]) is not bool:
            raise ValueError(f"row {n}: invalid hard-label flag")
        supervised = "labels" in row or row.get("has_hard_label")
        if not supervised or _hard_status(kind, row) is not True:
            continue
        ids, gold, pred = _decisions(kind, row)
        group = groups[task, kind, ids]
        group.n += 1
        group.gold.update(gold)
        group.pred.update(pred)
        group.hits.update(gold & pred)
        if kind != "multi_label" and gold != pred:
            group.errors.update(zip(gold, pred, strict=True))
    reports = [group.report(*key) for key, group in groups.items()]
    return dict(n=n, n_hard=sum(g.n for g in groups.values()), groups=reports)
