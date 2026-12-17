"""Create synthetic data and a random CPU model locally; no downloads or GPU use."""

from __future__ import annotations

import string
from itertools import cycle, islice
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from metiscraft.data.store import write_jsonl, write_sha256sums
from metiscraft.trace import write_json

QUERY = "Which team should handle this message?"
CASES = (("billing", "Charges", "card arrival"), ("tech", "Bugs", "lost stolen"))


def records():
    options = [{"id": label, "text": text} for label, text, _ in CASES]
    for index, (label, _, state) in enumerate(cycle(CASES)):
        key = f"case-{index}"
        source = dict(query=QUERY, context={"state": f"{state} case {index}"})
        row: dict[str, Any] = dict(id=key, task_id="quickstart", input=source)
        row.update(question=dict(type="choice", options=options), group={"id": key})
        row["supervision"] = dict(kind="choice", labels=label)
        yield row


def main() -> None:
    root = Path.cwd()
    inputs, base = root / "input", root / "models" / "tiny-qwen3" / "v1"
    if inputs.exists() or base.exists():
        raise FileExistsError("input/ or models/tiny-qwen3/v1 already exists; use a new project")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    # 从样例生成词表，保持 v1 的词元编号。Derive vocabulary in v1 token order.
    special = dict(pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]")
    words = [*special.values(), *string.ascii_uppercase, *map(str, range(200))]
    words += "Input Question Options Answer with the code of one option".split()
    words += QUERY.removesuffix("?").split()
    labels, texts, states = zip(*CASES, strict=True)
    words += [*" ".join(states).split(), *labels, *texts, "case", *":?.{}"]
    vocab = {word: i for i, word in enumerate(dict.fromkeys(words))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token=special["unk_token"]))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    # 左填充由 load_tokenizer 在加载时设置，保持 v1 的文件摘要。Set left padding on load.
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, **special)
    # 微型网络固定层数及注意力维度。Fix layer sizes and attention geometry for v1.
    model: dict[str, Any] = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2)
    model.update(num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model.update(vocab_size=len(fast), max_position_embeddings=256, tie_word_embeddings=False)
    Qwen3ForCausalLM(Qwen3Config(**model)).float().cpu().save_pretrained(base)
    fast.save_pretrained(base)
    source: dict[str, Any] = dict(channel="synthetic", repo="metiscraft/quickstart-tiny-qwen3")
    source.update(revision="random-seed-42-v1", seed=42)
    source["purpose"] = "CPU engineering smoke test; not a pretrained model"
    write_json(base / "SOURCE.json", source)
    write_sha256sums(base)

    rows = records()
    for role, size in (("train", 48), ("calib", 24), ("dev", 12), ("test", 12)):
        write_jsonl(inputs / f"{role}.jsonl", islice(rows, size))
    print(f"Created synthetic inputs in {inputs}")
    print(f"Created a sealed random fp32 model in {base}")


if __name__ == "__main__":
    main()
