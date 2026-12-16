import math

import pytest
import torch

from metiscraft.config import ReadoutConfig
from metiscraft.data.contract import Record
from metiscraft.modeling.prompts import KEV_MARKERS
from metiscraft.train.collate import Collator
from tests.modeling.tiny import choice_row, noul_row, tiny_decision_model, tiny_tokenizer

KEV = {"kind": "pointer", "head": {"hidden": 8}, "prompt": {"style": "kev"}}
JEVFORGE = {"kind": "candidate_scalar", "layout": "pairs", "prompt": {"style": "jevforge"}}


def test_candidate_order_accepts_a_single_pass_iterator():
    readout = ReadoutConfig(kind="candidate_scalar")
    builder = Collator(tiny_tokenizer(), readout, 128, train=False).builder
    record = Record.model_validate(choice_row(0))
    expected = builder.candidate_list(record, [2, 1, 0])
    assert builder.candidate_list(record, reversed(range(3))) == expected


@pytest.mark.parametrize("readout", [KEV, JEVFORGE])
def test_static_options_are_cached_but_messages_are_not(monkeypatch, readout):
    tokenizer = tiny_tokenizer()
    tokenizer.add_special_tokens({"additional_special_tokens": list(KEV_MARKERS)})
    calls = []
    encode = tokenizer.encode

    def track(text, **kwargs):
        calls.append(text)
        return encode(text, **kwargs)

    monkeypatch.setattr(tokenizer, "encode", track)
    collator = Collator(tokenizer, ReadoutConfig(**readout), 128)
    record = Record.model_validate(choice_row(0, state="lost item"))
    first = collator.encode(record)
    assert first == collator.encode(record)
    assert sum("billing" in text for text in calls) == 1
    assert sum("lost item" in text for text in calls) == 2
    if readout == KEV:
        assert collator.builder.kev(record, iter(range(3))) == first
        with pytest.raises(ValueError, match="permutation"):
            collator.builder.kev(record, [1, 1, 0])


def test_kev_marker_positions_follow_gold_and_pointer_scores_match():
    tokenizer = tiny_tokenizer()
    tokenizer.add_special_tokens({"additional_special_tokens": list(KEV_MARKERS)})
    model, _ = tiny_decision_model("qwen3", KEV, tokenizer)
    collator = Collator(tokenizer, ReadoutConfig(**KEV), 128, train=True, seed=42)
    record = Record.model_validate(choice_row(0, state="lost <|box_end|> card"))
    marker_ids = tokenizer.convert_tokens_to_ids(list(KEV_MARKERS))
    encoded = collator.builder.kev(record, [2, 0, 1])
    assert encoded.input_ids[0] == marker_ids[0] and encoded.input_ids[-1] == marker_ids[-1]
    assert [encoded.input_ids[j] for j in encoded.positions] == [marker_ids[3]] * 3
    assert encoded.input_ids.count(marker_ids[3]) == 3
    assert tokenizer.convert_ids_to_tokens(encoded.input_ids[encoded.positions[0] - 1]) == "billing"
    narrow = choice_row(1, state="card")
    narrow["question"]["options"].pop()
    batch = collator([record, narrow])
    scores = model(batch)
    hidden = model.hidden(batch["input_ids"], batch["attention_mask"], batch["position_ids"])
    for i, width in enumerate((3, 2)):
        options = hidden[i, batch["positions"][i, :width]]
        expected = model.head.k(options) @ model.head.q(hidden[i, -1]) / math.sqrt(8)
        torch.testing.assert_close(scores[i, :width], expected)
    scores[batch["mask"]].sum().backward()
    assert model.head.q.weight.grad is not None and model.head.k.weight.grad is not None


def test_jevforge_uses_independent_candidate_leaves():
    tokenizer = tiny_tokenizer()
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<|oj:state|>", "<|oj:question|>", "<|oj:answer|>"]}
    )
    model, _ = tiny_decision_model("qwen3", JEVFORGE, tokenizer)
    collator = Collator(tokenizer, ReadoutConfig(**JEVFORGE), 128)
    first = choice_row(0)
    second = choice_row(1)
    second["question"]["options"].reverse()
    second["question"]["options"][0]["text"] = "longer description"
    enc = collator.encode(Record.model_validate(first))
    assert all(row[-1] == tokenizer.convert_tokens_to_ids("<|oj:answer|>") for row in enc.pairs)
    with torch.no_grad():
        logits = model(collator([first, second]))
    torch.testing.assert_close(logits[0, :2], logits[1, [2, 1]], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("readout", [KEV, JEVFORGE])
def test_source_specific_prompts_reject_non_choice(readout):
    tokenizer = tiny_tokenizer()
    tokenizer.add_special_tokens({"additional_special_tokens": list(KEV_MARKERS)})
    collator = Collator(tokenizer, ReadoutConfig(**readout), 128)
    with pytest.raises(ValueError, match="accepts choice"):
        collator([noul_row(0)])
