"""Build paired choice records from the sealed Banking77 splits."""

from __future__ import annotations

import argparse
import random
import tempfile
from collections.abc import Sequence
from pathlib import Path

import yaml

from metiscraft.data.contract import content_hash
from metiscraft.data.local import import_dataset
from metiscraft.data.store import DatasetVersion, resolve_version, write_jsonl

DATASET, VERSION = "banking77_jevlike", "rev-18469841-pairs-v1"
SOURCE_VERSION = "rev-18469841-calib-v2"
SOURCE_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
SOURCE = f"https://huggingface.co/datasets/PolyAI/banking77/tree/{SOURCE_REVISION}"
QUESTION = "Which listed option best describes the customer's main banking intent?"
VARIANTS = (
    "original",
    "reordered",
    "new_distractors",
    "expanded",
    "paraphrased",
    "criteria_swapped",
)
DATA_SEED, TRAIN_PER_INTENT = 42, 48
SLOTS = tuple(f"route_{i:02d}" for i in range(1, 13))
CATALOG = Path(__file__).with_name("intents.yaml")


def shuffled(rng: random.Random, items: dict[str, str]) -> dict[str, str]:
    return dict(rng.sample(list(items.items()), k=len(items)))


def paired_options(
    label: str, near: Sequence[str], far: Sequence[str], rng: random.Random
) -> dict[str, tuple[dict[str, str], str, int]]:
    near = rng.sample(list(near), k=4)
    far = rng.sample(list(far), k=2)
    gold, *distractor_ids = rng.sample(SLOTS, k=7)
    candidates = dict(zip(distractor_ids, [*near[:2], far[0], *near[2:], far[1]], strict=True))
    original = shuffled(rng, {gold: label, **{k: candidates[k] for k in distractor_ids[:3]}})
    keys = list(original)
    offset = rng.randrange(1, len(keys))
    reordered = {k: original[k] for k in keys[offset:] + keys[:offset]}
    replacements = dict(zip(distractor_ids[:3], distractor_ids[3:], strict=True))
    new_distractors = {
        replacements.get(k, k): candidates[replacements[k]] if k in replacements else label
        for k in keys
    }
    other = rng.choice(distractor_ids[:3])
    swapped = {**original, gold: original[other], other: label}
    return {
        "original": (original, gold, 0),
        "reordered": (reordered, gold, 0),
        "new_distractors": (new_distractors, gold, 0),
        "expanded": ({**original, **{k: candidates[k] for k in distractor_ids[3:5]}}, gold, 0),
        "paraphrased": (original, gold, 1),
        "criteria_swapped": (swapped, other, 0),
    }


def record(
    row: dict, variant: str, choices: dict, gold: str, descriptions: dict, style: int
) -> dict:
    state = row["input"]["context"]["state"]
    return {
        "id": f"{row['id']}/{variant}",
        "task_id": DATASET,
        "input": {"query": QUESTION, "context": {"state": state}},
        "question": {
            "type": "choice",
            "options": [
                {"id": k, "text": descriptions[intent][style]} for k, intent in choices.items()
            ],
        },
        "group": {"id": row["id"], "split_key": content_hash(state)},
        "supervision": {"kind": "choice", "labels": gold, "has_hard_label": True},
        "provenance": {
            "dataset": "banking77",
            "source": SOURCE,
            "converter": "paired_choice",
            "converter_version": "1",
            "input_hash": content_hash(state),
            "extra": {"intent": row["supervision"]["labels"]},
        },
    }


def build_splits(source: DatasetVersion, catalog: dict) -> dict[str, list[dict]]:
    descriptions = {
        intent: texts for family in catalog.values() for intent, texts in family.items()
    }
    family_for = {intent: family for family in catalog.values() for intent in family}
    splits: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for role in ("test", "dev", "calib", "train"):
        rows_by_intent: dict[str, list[dict]] = {k: [] for k in descriptions}
        for row in source.load(role):
            label = row["supervision"]["labels"]
            if label not in descriptions:
                continue
            digest = content_hash(row["input"]["context"]["state"])
            if digest in seen:
                continue
            seen.add(digest)
            rows_by_intent[label].append(row)
        rows = []
        for label, items in rows_by_intent.items():
            if role == "train":
                items = random.Random(f"{DATA_SEED}/{label}").sample(items, TRAIN_PER_INTENT)
            near = [k for k in family_for[label] if k != label]
            far = [k for k in descriptions if k not in family_for[label]]
            for row in items:
                rng = random.Random(f"{DATA_SEED}/{row['id']}")
                if role == "train":
                    width = rng.randint(3, 6)
                    pool = [label, *rng.sample(near, k=2), *rng.sample(far, k=width - 3)]
                    ids = rng.sample(SLOTS, k=width)
                    choices = shuffled(rng, dict(zip(ids, pool, strict=True)))
                    variants = {"original": (choices, ids[0], 0)}
                else:
                    variants = paired_options(label, near, far, rng)
                for name in VARIANTS if role == "test" else ("original",):
                    choices, gold, style = variants[name]
                    rows.append(record(row, name, choices, gold, descriptions, style))
        splits[role] = rows
    return splits


def prepare(data_root: Path) -> DatasetVersion:
    source = resolve_version(data_root, "banking77", SOURCE_VERSION)
    source.verify()
    if source.meta()["source"]["revision"] != SOURCE_REVISION:
        raise ValueError("the source split uses a different Banking77 revision")
    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="metiscraft-paired-choice-") as directory:
        staging = Path(directory)
        splits = build_splits(source, catalog)
        files = {role: f"{role}.jsonl" for role in splits}
        for role, rows in splits.items():
            write_jsonl(staging / files[role], rows)
        manifest = staging / "dataset.yaml"
        manifest.write_text(
            yaml.safe_dump(
                {
                    "name": DATASET,
                    "version": VERSION,
                    "source": SOURCE,
                    "license": "cc-by-4.0",
                    "terms": ["attribution"],
                    "splits": files,
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return import_dataset(manifest, data_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    ds = prepare(parser.parse_args().data_root)
    print(ds.root)
    for role, info in ds.meta()["splits"].items():
        print(f"{role}: {info['rows']}")
