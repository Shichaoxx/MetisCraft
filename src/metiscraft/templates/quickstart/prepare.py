"""Create synthetic data and a random CPU model locally; no downloads or GPU use."""

from __future__ import annotations

import json
import string
from itertools import count, islice
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from metiscraft.data.store import write_jsonl, write_sha256sums

QUERY = "Which team should handle this message?"
CASES = (("billing", "Charges", "card arrival"), ("tech", "Bugs", "lost stolen"))


def records():
    options = [{"id": label, "text": text} for label, text, _ in CASES]
    for index in count():
        label, _, state = CASES[index % len(CASES)]
        key = f"case-{index}"
        yield {
            "id": key,
            "task_id": "quickstart",
            "input": {"query": QUERY, "context": {"state": f"{state} case {index}"}},
            "question": {"type": "choice", "options": options},
            "group": {"id": key},
            "supervision": {"kind": "choice", "labels": label},
        }


def main() -> None:
    root = Path.cwd()
    inputs = root / "input"
    base = root / "models" / "tiny-qwen3" / "v1"
    if inputs.exists() or base.exists():
        raise FileExistsError("input/ or models/tiny-qwen3/v1 already exists; use a new project")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    # 从样例生成词表，保持 v1 的词元编号。Derive vocabulary in v1 token order.
    words = [
        "[PAD]",
        "[UNK]",
        "[EOS]",
        *string.ascii_uppercase,
        *map(str, range(200)),
        *"Input Question Options Answer with the code of one option".split(),
        *QUERY.removesuffix("?").split(),
        *(word for _, _, state in CASES for word in state.split()),
        *(label for label, _, _ in CASES),
        *(text for _, text, _ in CASES),
        "case",
        *":?.{}",
    ]
    vocab = {word: i for i, word in enumerate(dict.fromkeys(words))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
    )
    fast.padding_side = "left"
    config = Qwen3Config(
        vocab_size=len(fast),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config).float().cpu()
    model.save_pretrained(base)
    fast.save_pretrained(base)
    source = {
        "channel": "synthetic",
        "repo": "metiscraft/quickstart-tiny-qwen3",
        "revision": "random-seed-42-v1",
        "seed": 42,
        "purpose": "CPU engineering smoke test; not a pretrained model",
    }
    (base / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    write_sha256sums(base)

    rows = records()
    for role, size in (("train", 48), ("calib", 24), ("dev", 12), ("test", 12)):
        write_jsonl(inputs / f"{role}.jsonl", islice(rows, size))
    print(f"Created synthetic inputs in {inputs}")
    print(f"Created a sealed random fp32 model in {base}")


if __name__ == "__main__":
    main()
