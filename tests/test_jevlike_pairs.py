import random

import pytest

from recipes.banking77_jevlike.compare import compare
from recipes.banking77_jevlike.prepare import VARIANTS, paired_options, record


def test_controlled_edits_and_all_correct_counts():
    near, far = ["n1", "n2", "n3", "n4"], ["f1", "f2"]
    catalog = {intent: [intent, f"Paraphrased {intent}"] for intent in ["gold", *near, *far]}
    variants = paired_options("gold", near, far, random.Random(17))
    prior, gold, _ = variants["original"]
    assert tuple(variants) == VARIANTS
    reordered = variants["reordered"][0]
    assert reordered == prior and list(reordered).index(gold) != list(prior).index(gold)
    replaced = variants["new_distractors"][0]
    assert set(prior) & set(replaced) == {gold}
    assert list(prior).index(gold) == list(replaced).index(gold)
    assert list(variants["expanded"][0].items())[: len(prior)] == list(prior.items())
    swapped, new_gold, _ = variants["criteria_swapped"]
    assert list(swapped) == list(prior) and new_gold != gold
    assert swapped[new_gold] == prior[gold] and swapped[gold] == prior[new_gold]
    assert variants["paraphrased"] == (prior, gold, 1)

    source = {
        "id": "original:1",
        "supervision": {"labels": "gold"},
        "input": {"context": {"state": "The same message"}},
    }
    rows = [
        record(source, variant, options, answer, catalog, style)
        for variant, (options, answer, style) in variants.items()
    ]
    predictions = []
    for row in rows:
        answer = row["supervision"]["labels"]
        ids = [o["id"] for o in row["question"]["options"]]
        predictions.append(
            {
                "id": row["id"],
                "task_id": row["task_id"],
                "kind": "choice",
                "choice_ids": ids,
                "labels": answer,
                "scores": [float(k == answer) for k in ids],
                "has_hard_label": True,
            }
        )
    assert all(
        row["input"] == rows[0]["input"] and row["group"] == rows[0]["group"] for row in rows
    )
    result = compare(rows, predictions)
    assert result["all_variants_correct"] == 1
    assert result["paired_with_original"]["criteria_swapped"]["decision_changed"] == 1
    assert result["paired_with_original"]["reordered"]["shared_logit_abs_delta_max"] == 0

    predictions[1]["choice_ids"].reverse()
    with pytest.raises(ValueError, match="ordered"):
        compare(rows, predictions)
