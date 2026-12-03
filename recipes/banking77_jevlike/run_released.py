"""Score the same MetisCraft records using the pinned upstream checkpoints and runners."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import torch

from metiscraft.config import PromptConfig
from metiscraft.data.contract import Record
from metiscraft.data.store import resolve_version, sha256_file, write_jsonl
from metiscraft.judgments import target_vector
from metiscraft.modeling.backbone import base_identity
from metiscraft.modeling.prompts import PromptBuilder
from metiscraft.trace import env_info, write_json
from recipes.banking77_jevlike.prepare import DATASET, SOURCE_REVISION, VERSION

SOURCE_FILES = {
    "kev": {
        "kev/api.py": "cdb0602684d798ccd3fc2c86be622f2a8e7bcdeee64d07f95604c7d3fd4701ec",
        "kev/model.py": "03f87dc4c081fa8dc1f31c192de8015ddb8213b235d5807b66aebd75b50cb407",
    },
    "jevforge": {
        "jevforge/encode.py": "7f9d94dcb1ae1676db0d8630cb07c6a2e2cb05d69d997e376598b85cc8066a83",
        "jevforge/model.py": "7685d05e91b804d48591406123c88c2619ca7b6d353289e72b91b77173a2d50f",
        "jevforge/predict.py": "5207553a4175a65e651dca3ecf4898889575ce3fd8c7e829cbf37a15aee6c38e",
        "jevforge/schema.py": "8457257f5c3015fe35f1ae74ee25671178453ddc8ecf44734d10f31a69d70e8d",
    },
}
RELEASES = {
    "kev": {
        "source_commit": "37cb2f6155afec1054de2cc78dfd7c7dd24a956d",
        "model": "jaredpalmer/kev-0.6b",
        "revision": "dece6dba8d43f0f7ded45e9f5b9df12474d90843",
        "weights": {
            "head.pt": "ce6cd9ffc54db41c179b65a33d60973dc8280c29e886218eb3ec07dc28d6f28b",
            "adapter_model.safetensors": (
                "deaab63b61f95d628503831e8b336e1c3e334b9a42d3530d979a5149b429c492"
            ),
        },
    },
    "jevforge": {
        "source_commit": "039badbafc242b4f8105a59e27f789320efe6e9c",
        "model": "AndeyTait/JevForge-0.8B",
        "revision": "5ca7c0861a0d9b72629a7bc40130a8f154c4840f",
        "weights": {
            "best.safetensors": "74753ad36736c454fac84e5b8d1616542ea93b504efdacab2c9c5d27fb789c52",
        },
    },
}
KEV_BASE_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def verify_files(root: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"{root / name}: does not match the pinned SHA-256")


def request(record: Record) -> dict:
    return {
        "state": record.input.context["state"],
        "questions": {
            "intent": {
                "type": "choice",
                "instructions": record.input.query,
                "criteria": {o.id: o.text for o in record.question.options},
            }
        },
    }


def kev_scorer(checkpoint: Path, base_path: Path, device: str):
    from kev.api import SystemOneRequest, to_record
    from kev.model import DecisionModel, load_tokenizer
    from peft import PeftModel

    identity = base_identity(str(base_path))
    if identity["source"]["revision"] != KEV_BASE_REVISION:
        raise ValueError("Kev-0.6B requires the pinned Qwen3-0.6B-Base")
    tokenizer = load_tokenizer(str(checkpoint))
    state = torch.load(checkpoint / "head.pt", map_location="cpu", weights_only=True)
    if state["base_revision"] != KEV_BASE_REVISION or state["option_isolation"]:
        raise ValueError("unexpected Kev checkpoint configuration")
    model = DecisionModel(
        str(base_path),
        tokenizer,
        device,
        head_dim=state["head_dim"],
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    model.lm = PeftModel.from_pretrained(model.lm, str(checkpoint))
    model.head.load_state_dict(state["head"])
    model.eval()
    builder = PromptBuilder(tokenizer, 512, PromptConfig(style="kev"))

    def encode(row: Record):
        original, _ = to_record(SystemOneRequest.model_validate(request(row)))
        return model.encode(tokenizer, original, strict=True)

    def score(rows: list[Record]):
        return [logits[0] for logits in model.forward_batch([encode(row) for row in rows])]

    def check_prompt(row: Record) -> None:
        upstream, replicated = encode(row), builder.kev(row)
        if (
            upstream["ids"] != replicated.input_ids
            or upstream["opt_idx"][0] != replicated.positions
        ):
            raise ValueError(f"{row.id}: Kev token layout differs from upstream")
        if upstream["decide_idx"] != [len(replicated.input_ids) - 1]:
            raise ValueError(f"{row.id}: Kev decision marker differs from upstream")

    return score, check_prompt, {"base_identity_sha256": identity["identity"]["sha256"]}


def jevforge_scorer(checkpoint: Path, device: str):
    from jevforge.encode import encode_examples
    from jevforge.predict import Predictor

    model = Predictor(str(checkpoint), device_name=device)
    builder = PromptBuilder(model.tokenizer, 512, PromptConfig(style="jevforge"))

    def encode(row: Record):
        return encode_examples(request(row), model.tokenizer, model.max_length)[0]

    def score(rows: list[Record]):
        return model._forward([encode(row) for row in rows])

    def check_prompt(row: Record) -> None:
        if encode(row)["leaves"] != builder.candidate_pairs(row).pairs:
            raise ValueError(f"{row.id}: JevForge token layout differs from upstream")

    return score, check_prompt, {"published_temperature": model.temperature_for("choice")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=RELEASES, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--base-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.method == "kev" and args.base_path is None:
        parser.error("Kev requires --base-path")
    if args.batch_size < 1 or args.output_dir.exists():
        parser.error("batch size must be positive and output directory must be new")
    checkpoint = args.checkpoint.resolve(strict=True)
    source = args.source_dir.resolve(strict=True)
    verify_files(source, SOURCE_FILES[args.method])
    release = RELEASES[args.method]
    verify_files(checkpoint, release["weights"])
    sys.path.insert(0, str(source))
    ds = resolve_version(args.data_root, DATASET, VERSION)
    ds.verify()
    start = perf_counter()
    if args.method == "kev":
        scorer, check, details = kev_scorer(checkpoint, args.base_path, args.device)
    else:
        scorer, check, details = jevforge_scorer(checkpoint, args.device)
    rows = [Record.model_validate(row) for row in ds.load("test")]
    for row in rows[:24]:
        check(row)
    args.output_dir.mkdir(parents=True)
    predictions = []
    with torch.inference_mode():
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset : offset + args.batch_size]
            for row, logits in zip(batch, scorer(batch), strict=True):
                predictions.append(
                    {
                        "id": row.id,
                        "task_id": row.task_id,
                        "kind": "choice",
                        "scores": logits.float().cpu().tolist(),
                        "choice_ids": [option.id for option in row.question.options],
                        "labels": row.supervision.labels,
                        "target": target_vector(row),
                        "has_hard_label": True,
                    }
                )
            if offset % (args.batch_size * 32) == 0:
                print(f"{len(predictions)}/{len(rows)} test decisions", flush=True)
    path = args.output_dir / "test.predictions.jsonl"
    write_jsonl(path, predictions)
    write_json(
        args.output_dir / "run.json",
        {
            **release,
            **details,
            "upstream_files_sha256": SOURCE_FILES[args.method],
            "data_revision": SOURCE_REVISION,
            "predictions_sha256": sha256_file(path),
            "checked_prompt_rows": min(24, len(rows)),
            "n": len(predictions),
            "device": args.device,
            "environment": env_info(),
            "seconds": perf_counter() - start,
        },
    )
    print(path)


if __name__ == "__main__":
    main()
