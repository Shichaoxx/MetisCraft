"""Banking77 词袋与冻结编码器对照。Word and frozen-encoder reference models."""

from __future__ import annotations

import json
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from metiscraft.data.store import sha256_file


def bert_identity(model_path: str | Path) -> dict:
    """记录本地 BERT 权重和分词器的实测摘要。Hash local weights and tokenizer files."""
    root = Path(model_path).expanduser().resolve(strict=True)
    files = {
        path.name: sha256_file(path)
        for path in sorted(root.iterdir())
        if path.is_file() and (path.suffix in {".safetensors", ".bin", ".json", ".txt"})
    }
    source = {}
    if (root / "SOURCE.json").is_file():
        metadata = json.loads((root / "SOURCE.json").read_text(encoding="utf-8"))
        source = {key: metadata[key] for key in ("repo_id", "revision") if key in metadata}
    return {"path": str(root), "files_sha256": files, "source": source}


def _frozen_bert(model_path: str | Path, device: str):
    import torch
    from transformers import AutoConfig, AutoTokenizer, BertModel

    identity = bert_identity(model_path)
    path = identity["path"]
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type != "bert" or config.is_decoder:
        raise ValueError("Expected a bidirectional BERT encoder checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model, loading = BertModel.from_pretrained(
        path,
        config=config,
        add_pooling_layer=False,
        local_files_only=True,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("BERT checkpoint does not supply every encoder parameter")
    model.requires_grad_(False).float().to(device).eval()
    max_length = min(128, config.max_position_embeddings, tokenizer.model_max_length)
    batch_size = 32

    @torch.inference_mode()
    def encode(texts: list[str]) -> np.ndarray:
        chunks = []
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            chunks.append(pooled.cpu().numpy())
        return np.concatenate(chunks)

    return encode, {
        "encoder": "transformers.BertModel",
        "identity": identity,
        "strategy": "frozen encoder, last-layer mean over non-padding tokens including specials",
        "dtype": "float32",
        "max_length": max_length,
        "batch_size": batch_size,
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
        "device": str(device),
    }


def fit_model(
    method: str,
    texts: list[str],
    labels: list[int],
    class_count: int,
    *,
    model_path: str | Path | None,
    device: str,
    seed: int,
) -> tuple[Callable[[list[str]], np.ndarray], dict]:
    """仅以训练集拟合，输出按整数标签排序的 logits。Fit on train and return ordered logits."""
    targets = np.asarray(labels)
    expected = np.arange(class_count)
    if targets.shape != (len(texts),) or targets.dtype.kind not in "iu":
        raise ValueError("Expected one integer label per training text")
    if class_count < 2 or not np.array_equal(np.unique(targets), expected):
        raise ValueError("Training labels must cover every integer class from 0 to class_count-1")
    packages = ["scikit-learn", "scipy", "numpy"]
    if method == "tfidf":
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        features = vectorizer.fit_transform(texts)
        encode = vectorizer.transform
        feature_details = vectorizer.get_params()
        feature_details["dtype"] = np.dtype(feature_details["dtype"]).name
        feature_details.update(encoder="sklearn.TfidfVectorizer", device="cpu")
        solver = "saga"
    elif method == "bert":
        if model_path is None:
            raise ValueError("A local BERT model directory is required for method 'bert'")
        encode, feature_details = _frozen_bert(model_path, device)
        features = encode(texts)
        packages += ["torch", "transformers", "tokenizers", "safetensors"]
        solver = "lbfgs"
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    classifier = LogisticRegression(solver=solver, C=4.0, max_iter=500, tol=1e-4, random_state=seed)
    classifier.fit(features, targets)

    def predict_logits(batch: list[str]) -> np.ndarray:
        if not batch:
            return np.empty((0, class_count), dtype=np.float64)
        # 对数概率与 logits 仅差逐行常数，适用于温度缩放。Log probabilities are centered logits.
        return classifier.predict_log_proba(encode(batch))

    return predict_logits, {
        "method": method,
        "features": feature_details,
        "feature_dimension": features.shape[1],
        "classifier": "sklearn.linear_model.LogisticRegression",
        "classifier_params": classifier.get_params(),
        "classifier_iterations": classifier.n_iter_.tolist(),
        "classes": classifier.classes_.tolist(),
        "versions": {name: version(name) for name in packages},
    }
