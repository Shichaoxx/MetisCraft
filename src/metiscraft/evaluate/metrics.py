"""Metrics per judgment type (design §5, §8). One place defines every metric."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from operator import mul
from typing import Any

import numpy as np

from metiscraft.calibrate import temperature_for
from metiscraft.config import _require
from metiscraft.data.contract import JUDGMENT_TYPES, NULL_OPTION_ID, hard_label_status
from metiscraft.judgments import SOFTMAX_TYPES, probabilities

ECE_BINS = 15
ECE_NOTE = (
    "ECE uses 15 equal-width bins; confidence is the top-1 probability for choice and score, "
    "and the positive-class probability for noul and for each multi_label candidate."
)
EPS = 1e-12


def ece(confidence: np.ndarray, outcome: np.ndarray, bins: int = ECE_BINS) -> float | None:
    p, y = np.asarray(confidence, dtype=float), np.asarray(outcome, dtype=float)
    return float(np.abs(_residuals(p, y, bins)).sum() / p.size) if p.size else None


def _residuals(confidence, outcome, bins):
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return np.bincount(index.ravel(), weights=(outcome - confidence).ravel(), minlength=bins)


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
    return _macro(Counter(g for g, p in zip(gold, pred, strict=True) if g == p), totals)


def _macro(hits, totals):
    return float(np.mean([2 * hits[key] / max(count, 1) for key, count in totals.items()]))


def _hard_status(kind, row):
    if (declared := row.get("has_hard_label")) is not None:
        return declared
    null = kind == "choice" and NULL_OPTION_ID in row.get("choice_ids", ())
    return hard_label_status(kind, row.get("labels"), row.get("soft"), allow_null=null)


def _gold(kind, row, ids):
    if kind == "multi_label":
        positives = set(row["labels"] or [])
        return [cid in positives for cid in ids]
    label = row.get("labels")
    if kind != "score":
        return ids.index(NULL_OPTION_ID if label is None else label)
    if (type(label) is int or isinstance(label, np.integer)) and 0 <= label < len(ids):
        return int(label)
    raise ValueError("expected a valid level index")


class _Loss:
    """每批清空暂存行，累计损失跨批保留。Buffer rows and retain totals across batches."""

    def __init__(self):
        self.rows = []
        self.n = self.events = 0
        self.nll = self.brier = 0.0

    def flush(self, categorical, pack=np.concatenate):
        # 二值题直接转换标量，变宽候选分别拼接。Pack scalars directly and flatten ragged rows.
        probs, targets = zip(*self.rows, strict=True)
        self.rows.clear()
        p = np.clip(pack(probs, dtype=float), EPS, 1 - EPS)
        y = pack(targets, dtype=float)
        self.n += len(probs)
        self.events += len(probs) if categorical else p.size
        self.nll -= float((y * np.log(p)).sum())
        if not categorical:
            self.nll -= float(((1 - y) * np.log(1 - p)).sum())
        self.brier += float(np.square(p - y).sum())
        return probs, p, y

    def means(self):
        return (self.nll / self.events, self.brier / self.events) if self.n else (None, None)


class _Stats:
    """逐批累计统计量，只有精确 AUC 需要保留排序数据。Only exact AUC needs all ranks."""

    def __init__(self):
        self.n = self.unknown = self.correct = 0
        self.hard, self.soft = _Loss(), _Loss()
        self.bins = np.zeros(ECE_BINS)
        self.hits, self.totals = Counter(), Counter()
        self.ids, self.mae = None, 0.0
        self.scores, self.labels = bytearray(), bytearray()

    def add(self, kind, row, q, target=None):
        """按需对齐一次硬标签，供同一行的所有方法复用。Share one aligned target per row."""
        self.n += 1
        if (soft := row.get("soft")) is not None:
            _require(len(soft) == len(q), "soft targets and probabilities must have the same shape")
            self.soft.rows.append((q, soft))
        known = True if target is not None else _hard_status(kind, row)
        if known is None:
            self.unknown += 1
        elif known is True and kind == "noul":
            self.hard.rows.append((q[0], row["labels"]))
        elif known is True:
            ids = tuple(row["choice_ids"])
            _require(len(ids) == len(q), "choice_ids and probabilities must have the same shape")
            self.ids = ids if self.ids is None or self.ids == ids else ()
            target = _gold(kind, row, ids) if target is None else target
            if kind == "multi_label":
                self.hard.rows.append((q, target))
            else:
                self._categorical(kind, q, target)
        # 独立于模型批量，保留有限行用于向量运算。Bound the NumPy buffer separately.
        if self.n % 128 == 0:
            self._flush(kind)
        return target

    def _categorical(self, kind, q, gold):
        # 平分时取首项，分类准确率复用 F1 命中数。Keep the first maximum and share F1 hits.
        errors = list(q)
        top = errors.index(confidence := max(errors))
        if gold == top:
            self.hits[gold] += 1
        self.bins[min(int(confidence * ECE_BINS), ECE_BINS - 1)] += (gold == top) - confidence
        self.totals[gold] += 1
        self.totals[top] += 1
        # 单选无需构造独热目标。Avoid dense one-hot targets for categorical labels.
        self.hard.n = self.hard.events = self.hard.n + 1
        self.hard.nll -= math.log(min(max(q[gold], EPS), 1.0))
        errors[gold] -= 1
        self.hard.brier += sum(map(mul, errors, errors))
        if kind == "score":
            self.mae += abs(sum(i * p for i, p in enumerate(q)) - gold)

    def _flush(self, kind):
        if self.soft.rows:
            self.soft.flush(kind in SOFTMAX_TYPES)
        if not self.hard.rows:
            return
        probs, p, y = self.hard.flush(False, np.asarray if kind == "noul" else np.concatenate)
        self.bins += _residuals(p, y, ECE_BINS)
        guesses = p >= 0.5
        if kind == "noul":
            # 直接追加连续的浮点与字节列。Append contiguous float64 and byte columns.
            self.scores.extend(p.view(np.uint8))
            self.labels.extend(y.astype(np.uint8))
            self.correct += int((guesses == y).sum())
            return
        starts = np.cumsum([0, *map(len, probs[:-1])])
        self.correct += int(np.logical_and.reduceat(y == guesses, starts).sum())
        # 候选不统一时仅保留微平均所需的总数。Pool ragged columns for micro F1.
        width = len(self.ids) if self.ids else 1
        for counter, values in ((self.totals, y + guesses), (self.hits, y * guesses)):
            counter.update(dict(enumerate(values.reshape(-1, width).sum(0))))

    def result(self, kind):
        self._flush(kind)
        n = self.hard.n
        out: dict = dict(n=self.n, n_hard=n, n_soft=self.soft.n, n_hard_unknown=self.unknown)
        out["nll"], out["brier"] = self.hard.means()
        out["ece"] = float(np.abs(self.bins).sum()) / self.hard.events if n else None
        match = "exact_match" if kind == "multi_label" else "accuracy"
        correct = self.correct if kind in ("multi_label", "noul") else self.hits.total()
        out[match] = correct / n if n else None
        if kind == "multi_label":
            out["micro_f1"] = 2 * self.hits.total() / max(1, self.totals.total()) if n else None
        if kind == "score":
            out["mae_expected"] = self.mae / n if n else None
        if kind == "noul":
            out["auc"] = binary_auc(np.frombuffer(self.scores, np.float64), np.asarray(self.labels))
        elif self.ids or not n:
            out["macro_f1"] = _macro(self.hits, self.totals) if n else None
        # 有硬标签时仅单类 AUC 可能为空。Only single-class AUC can be absent with hard labels.
        why = "hard_labels_have_only_one_class" if n else "no_known_hard_labels"
        reasons = {k: why for k, v in out.items() if v is None}
        out["nll_soft"], out["brier_soft"] = self.soft.means()
        if not self.soft.n:
            reasons.update(nll_soft="no_soft_targets", brier_soft="no_soft_targets")
        if self.unknown:
            reasons["hard_label_status"] = "legacy_null_with_soft_is_ambiguous"
        if reasons:
            out["undefined_reasons"] = reasons
        return out


def metrics_for_kind(
    kind: str, preds: Iterable[dict[str, Any]], probs: Iterable[Sequence[float]]
) -> dict[str, Any]:
    """硬标签与软标签分别计数。Score known hard labels and soft targets independently."""
    stats = _Stats()
    for row, q in zip(preds, probs, strict=True):
        stats.add(kind, row, q)
    return stats.result(kind)


def evaluate_methods(preds, models, priors=None):
    """同一遍预测对照模型、温度与先验。Compare all requested methods in one pass."""
    names = models if priors is None else (*models, "prior")
    methods = {name: defaultdict(_Stats) for name in names}
    for row in preds:
        if "labels" not in row and row.get("soft") is None:
            continue
        kind, target = row["kind"], None
        for name, calibration in models.items():
            t = temperature_for(calibration, row["task_id"], kind) if calibration else 1.0
            q = probabilities(kind, row["scores"], t)
            target = methods[name][kind].add(kind, row, q, target)
        if priors is not None:
            key = _prior_key(row)
            if (q := priors.get(key)) is None:
                size = 1 if kind == "noul" else max(1, len(key[2]))
                q = [1 / size if kind in SOFTMAX_TYPES else 0.5] * size
            methods["prior"][kind].add(kind, row, q, target)

    return {name: {k: group[k].result(k) for k in sorted(group)} for name, group in methods.items()}


def evaluate(
    preds: Iterable[dict[str, Any]], calibration: dict[str, Any] | None = None
) -> dict[str, Any]:
    return evaluate_methods(preds, {"model": calibration})["model"]


def _prior_key(row):
    return row["task_id"], row["kind"], tuple(row["choice_ids"])


def prior_probabilities(train_preds: Iterable[dict[str, Any]]) -> dict[tuple, list[float]]:
    """Mean training target per (task, kind, option set): the no-information baseline."""
    sums: dict[tuple, Any] = defaultdict(float)
    counts = Counter()
    for p in train_preds:
        sums[key := _prior_key(p)] += np.asarray(p["target"], dtype=float)
        counts[key] += 1
    return {k: (sums[k] / counts[k]).tolist() for k in sums}


def evaluate_prior(
    preds: Iterable[dict[str, Any]], priors: dict[tuple, list[float]]
) -> dict[str, Any]:
    return evaluate_methods(preds, {}, priors)["prior"]


def _decisions(kind, row):
    """按候选 ID 对齐，平局取原顺序首项。Resolve ties before canonicalizing IDs."""
    ids, scores, label = row.get("choice_ids", []), row["scores"], row.get("labels")
    if kind == "noul":
        valid = type(label) is bool and len(scores) == 1
        _require(valid, "noul needs a boolean label and one score")
        return ("false", "true"), {str(label).lower()}, {str(scores[0] >= 0).lower()}
    _require(len(set(ids)) == len(ids) == len(scores), "expected one score per unique candidate")
    # 等级顺序有含义，单选和多标签可重排。Only level order is semantic.
    key = tuple(ids if kind == "score" else sorted(ids))
    if kind == "multi_label":
        valid = isinstance(label, list) and all(cid in ids for cid in label)
        _require(valid, "expected a list of candidate labels")
        return key, set(label), {cid for cid, s in zip(ids, scores, strict=True) if s >= 0}
    return key, {ids[_gold(kind, row, tuple(ids))]}, {ids[np.argmax(scores)]}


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
        ranked = self.errors.most_common()
        summary["confusions"] = [dict(gold=g, predicted=p, count=n) for (g, p), n in ranked]
        return summary


def classification_report(preds: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """按任务、题型与候选集统计已知硬标签。Stream saved eval predictions by label space.

    Raw scores preserve the argmax and the sign under positive temperature scaling.
    Undefined precision, recall and F1 use zero. Multi-label errors have no unique pairing.
    """
    groups = defaultdict(_ClassCounts)
    n = 0
    for n, row in enumerate(preds, 1):
        kind = row.get("kind") if isinstance(row, dict) else None
        _require(kind in JUDGMENT_TYPES, f"row {n}: expected an eval prediction with a known kind")
        task, scores = row.get("task_id"), row.get("scores")
        if not isinstance(task, str) or not isinstance(scores, (tuple, list)) or not scores:
            raise ValueError(f"row {n}: expected task_id and scores")
        finite = all(type(s) in (float, int) and math.isfinite(s) for s in scores)
        _require(finite, f"row {n}: expected finite scores")
        ids, flag = row.get("choice_ids", ()), row.get("has_hard_label")
        if not isinstance(ids, (tuple, list)) or not all(isinstance(cid, str) for cid in ids):
            raise ValueError(f"row {n}: expected a list of candidate IDs")
        _require(flag is None or type(flag) is bool, f"row {n}: invalid hard-label flag")
        if not (flag or "labels" in row) or _hard_status(kind, row) is not True:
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
