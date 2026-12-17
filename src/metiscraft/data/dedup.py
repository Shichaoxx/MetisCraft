"""Eval-first deduplication (design §4.6).

A training row is dropped when its input hash, or its group, also appears in any
calib, dev, test or eval_only set; every other row of a hit group goes with it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Any

from metiscraft.data.contract import HASH_VERSION


def _group_id(row: Mapping[str, Any]) -> str | None:
    group = row.get("group")
    return group.get("id") if isinstance(group, Mapping) else None


def eval_first_filter(
    train: Sequence[Mapping[str, Any]],
    eval_sets: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    eval_hashes, eval_groups = set(), set()
    for row in chain.from_iterable(eval_sets.values()):
        eval_hashes.add(row["provenance"]["input_hash"])
        eval_groups.add(_group_id(row))
    eval_groups.discard(None)

    # 仅当输入重合还影响同组其他行时，才需要回查。Only revisit groups with input hits.
    hit_groups, kept = set(), []
    same_input = 0
    for row in train:
        if row["provenance"]["input_hash"] in eval_hashes:
            same_input += 1
            hit_groups.add(_group_id(row))
        elif _group_id(row) not in eval_groups:
            kept.append(row)
    # 同组连带剔除不重复计入直接命中。Count only direct hits before group expansion.
    same_group = len(train) - len(kept) - same_input
    hit_groups.difference_update(eval_groups, {None})
    if hit_groups:
        kept = [row for row in kept if _group_id(row) not in hit_groups]

    rules = [
        "drop training rows whose input hash appears in an evaluation set",
        "drop training rows whose group appears in an evaluation set",
        "drop every training row of a group with a hit",
    ]
    report: dict[str, Any] = dict(hash_version=HASH_VERSION, rules=rules)
    report["eval_rows"] = {role: len(rows) for role, rows in eval_sets.items()}
    report.update(train_before=len(train), train_after=len(kept))
    report.update(hits_same_input=same_input, hits_same_group=same_group)
    report["dropped"] = len(train) - len(kept)
    return kept, report
