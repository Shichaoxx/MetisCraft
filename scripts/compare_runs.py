"""对齐两次运行的评测记录。Compare saved metrics on identical, ordered questions.

python scripts/compare_runs.py BASELINE_RUN CANDIDATE_RUN [--split dev|test|eval_only]
Each delta is candidate minus baseline. A missing method or undefined metric has no delta.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

SPLITS = ("dev", "test", "eval_only")
COUNTS = ("n", "n_hard", "n_soft", "n_hard_unknown")
ALIGN = ("id", "task_id", "kind", "choice_ids", "labels", "has_hard_label", "soft", "target")


def read_object(text: str, source) -> dict:
    try:
        obj = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{source}: expected a JSON object")
    return obj


def dataset(run):
    path = run / "data.json"
    data = read_object(path.read_text("utf-8"), path)
    for key in ("name", "version", "manifests"):
        if not data.get(key) or not isinstance(data[key], dict if key == "manifests" else str):
            raise ValueError(f"{path}: missing or invalid {key}")
    # 数据目录可以搬迁，只比较封存的身份。Ignore relocation of the dataset root.
    return {k: data[k] for k in ("name", "version", "manifests")}


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def prediction(text, where):
    row = read_object(text, where)
    if not all(isinstance(row.get(k), str) and row[k] for k in ("id", "task_id", "kind")):
        raise ValueError(f"{where}: missing id, task_id or kind")
    ids = row.get("choice_ids")
    if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
        raise ValueError(f"{where}: invalid choice_ids")
    width = 1 if row["kind"] == "noul" else len(ids)
    if not width or len(set(ids)) != len(ids):
        raise ValueError(f"{where}: empty or duplicate choices")
    for key in ("scores", "target", "soft"):
        if key != "scores" and key not in row:
            continue
        vec = row.get(key)
        if not isinstance(vec, list) or len(vec) != width or not all(map(finite, vec)):
            raise ValueError(f"{where}: invalid {key}")
    return row


def aligned_counts(left, right):
    counts = defaultdict(lambda: dict.fromkeys(COUNTS, 0))
    seen = set()
    missing = object()
    with left.open(encoding="utf-8") as a, right.open(encoding="utf-8") as b:
        for line, (x, y) in enumerate(zip_longest(a, b), 1):
            if x is None or y is None:
                raise ValueError(f"prediction row count differs at line {line}")
            ref, new = prediction(x, f"{left}:{line}"), prediction(y, f"{right}:{line}")
            for key in ALIGN:
                old, value = ref.get(key, missing), new.get(key, missing)
                if type(old) is not type(value) or old != value:
                    raise ValueError(f"prediction line {line}: {key} differs")
            if ref["id"] in seen:
                raise ValueError(f"prediction line {line}: duplicate id")
            seen.add(ref["id"])
            soft = ref.get("soft") is not None
            if "labels" not in ref and not soft:
                continue
            # 旧版空答案可能含义不明。Count legacy nulls separately from known hard gold.
            hard = ref.get("has_hard_label")
            if hard is None:
                hard = ref.get("labels") is not None
                if not hard and ref["kind"] == "choice" and "__null__" in ref["choice_ids"]:
                    hard = None if soft else True
            if hard is not None and not isinstance(hard, bool):
                raise ValueError(f"prediction line {line}: invalid has_hard_label")
            group = counts[ref["kind"]]
            group["n"] += 1
            group["n_hard"] += hard is True
            group["n_soft"] += soft
            group["n_hard_unknown"] += hard is None
    if not counts:
        raise ValueError("no supervised predictions")
    return len(seen), dict(counts)


def methods(run, split, counts):
    path = run / "eval" / "metrics.json"
    result = read_object(path.read_text("utf-8"), path).get(split)
    if not isinstance(result, dict) or "model" not in result:
        raise ValueError(f"{path}: missing {split} model metrics")
    for method, groups in result.items():
        if not isinstance(groups, dict) or groups.keys() != counts.keys():
            raise ValueError(f"{path}: {method} judgment kinds differ from predictions")
        for kind, row in groups.items():
            where = f"{path}: {method}/{kind}"
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected metric object")
            for key, expected in counts[kind].items():
                if type(row.get(key)) is not int or row[key] != expected:
                    raise ValueError(f"{where}: {key} differs from predictions")
            for key, value in row.items():
                if key != "undefined_reasons" and value is not None and not finite(value):
                    raise ValueError(f"{where}: invalid {key}")
    return result


def compare_runs(baseline: Path, candidate: Path, split: str = "dev") -> dict:
    if split not in SPLITS:
        raise ValueError(f"invalid split {split!r}")
    before, after = dataset(baseline), dataset(candidate)
    for key, value in before.items():
        if value != after[key]:
            raise ValueError(f"data.json: {key} differs")
    file = Path("eval") / f"{split}.predictions.jsonl"
    n, counts = aligned_counts(baseline / file, candidate / file)
    a, b = methods(baseline, split, counts), methods(candidate, split, counts)
    results = {}
    for method in sorted(a.keys() | b.keys()):
        results[method] = {}
        for kind in counts:
            # 原值含未定义原因；不可比较项保持空值。Keep reasons and null deltas.
            x, y = a.get(method, {}).get(kind), b.get(method, {}).get(kind)
            left, right = x or {}, y or {}
            keys = (left.keys() | right.keys()) - set(COUNTS) - {"undefined_reasons"}
            delta = {}
            for key in sorted(keys):
                old, new = left.get(key), right.get(key)
                delta[key] = None if old is None or new is None else new - old
            results[method][kind] = {"baseline": x, "candidate": y, "delta": delta}
    return {
        "baseline": str(baseline),
        "candidate": str(candidate),
        "split": split,
        "dataset": before,
        "aligned_rows": n,
        "counts": counts,
        "delta_direction": "candidate - baseline",
        "methods": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    args = parser.parse_args()
    try:
        result = compare_runs(args.baseline, args.candidate, args.split)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
