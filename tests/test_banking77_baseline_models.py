import hashlib
import json

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel

from recipes.banking77.baseline_models import fit_model
from recipes.banking77.finetune_bert import fit_bert_classifier


def test_word_model_class_order_and_train_only_vocabulary():
    texts = ["refund", "salary", "card", "refund", "salary", "card"]
    predict, details = fit_model(
        "tfidf", texts, [2, 0, 1, 2, 0, 1], 3, model_path=None, device="cpu", seed=42
    )
    scores = predict(["salary", "card", "refund", "foreignword", "unseenword"])
    np.testing.assert_array_equal(scores[:3].argmax(axis=1), [0, 1, 2])
    np.testing.assert_array_equal(scores[3], scores[4])
    np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1)
    assert predict([]).shape == (0, 3)
    assert details["feature_dimension"] == 3
    json.dumps(details, allow_nan=False)


def test_reject_incomplete_class_coverage():
    with pytest.raises(ValueError, match="cover every integer class"):
        fit_model("tfidf", ["a", "b"], [0, 2], 3, model_path=None, device="cpu", seed=42)


@pytest.fixture
def tiny_bert(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "refund", "salary", "card"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=12,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=16,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        BertModel(config).save_pretrained(tmp_path)
    return tmp_path


def test_frozen_encoder_batch_padding_and_binary_columns(tiny_bert):
    predict, details = fit_model(
        "bert", ["salary", "refund"] * 3, [1, 0] * 3, 2, model_path=tiny_bert, device="cpu", seed=42
    )
    scores = predict(["salary", "refund", "card " * 32])
    assert scores.shape == (3, 2)
    np.testing.assert_allclose(scores[0], predict(["salary"])[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(scores[:2].argmax(axis=1), [1, 0])
    assert details["features"]["max_length"] == 16
    digest = hashlib.sha256((tiny_bert / "model.safetensors").read_bytes()).hexdigest()
    assert details["features"]["identity"]["files_sha256"]["model.safetensors"] == digest
    json.dumps(details, allow_nan=False)


def test_full_encoder_training_and_prediction(tiny_bert):
    predict, details = fit_bert_classifier(
        ["salary", "card", "refund"] * 2,
        [2, 0, 1] * 2,
        3,
        model_path=tiny_bert,
        device="cpu",
        seed=42,
    )
    scores = predict(["refund", "salary"])
    assert scores.shape == (2, 3) and np.isfinite(scores).all()
    np.testing.assert_allclose(scores[[1, 0]], predict(["salary", "refund"]), atol=1e-7)
    assert predict([]).shape == (0, 3)
    backbone = BertModel.from_pretrained(tiny_bert, local_files_only=True)
    head_size = (backbone.config.hidden_size + 1) * 3
    assert (
        details["trainable_parameters"] == sum(p.numel() for p in backbone.parameters()) + head_size
    )
    assert details["optimizer_steps"] == details["epochs"]
    json.dumps(details, allow_nan=False)
