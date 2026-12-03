"""Fine-tune a local Hugging Face BERT for fixed-label intent classification."""

from __future__ import annotations

import math

import numpy as np
import torch
from transformers import (
    AutoConfig,
    BertForSequenceClassification,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
    set_seed,
)


def fit_bert_classifier(texts, labels, class_count, *, model_path, device, seed):
    """Fit on the supplied training messages and return logits in integer-label order."""
    if len(texts) != len(labels) or set(labels) != set(range(class_count)):
        raise ValueError("Training messages must have aligned labels covering every class")
    set_seed(seed)
    device = torch.device(device)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True, num_labels=class_count)
    if config.model_type != "bert" or config.is_decoder:
        raise ValueError("Expected a bidirectional BERT encoder checkpoint")
    tokenizer = BertTokenizerFast.from_pretrained(model_path, local_files_only=True)
    model, loading = BertForSequenceClassification.from_pretrained(
        model_path,
        config=config,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
    )
    if any("encoder." in key or "embeddings." in key for key in loading["missing_keys"]):
        raise ValueError("BERT checkpoint does not supply every encoder parameter")
    model.to(device)
    epochs, batch_size, max_length = 5, 32, min(128, model.config.max_position_embeddings)
    learning_rate, weight_decay = 3e-5, 0.01
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(texts) / batch_size)
    warmup_steps = int(0.1 * steps)
    schedule = get_linear_schedule_with_warmup(optimizer, warmup_steps, steps)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    generator = torch.Generator().manual_seed(seed)

    def encode(messages):
        return tokenizer(
            list(messages),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

    targets = torch.as_tensor(labels, dtype=torch.long, device=device)
    model.train()
    for epoch in range(epochs):
        indices = torch.randperm(len(texts), generator=generator)
        for batch in indices.split(batch_size):
            inputs = encode([texts[i] for i in batch.tolist()])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**inputs, labels=targets[batch.to(device)]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        print(f"Finished BERT epoch {epoch + 1}/{epochs}", flush=True)
    model.eval()

    @torch.inference_mode()
    def predict_logits(messages):
        logits = []
        for start in range(0, len(messages), batch_size):
            inputs = encode(messages[start : start + batch_size])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                scores = model(**inputs).logits
            logits.append(scores.float().cpu().numpy())
        return np.concatenate(logits) if logits else np.empty((0, class_count), dtype=np.float32)

    return predict_logits, {
        "model": "BertForSequenceClassification",
        "strategy": "full fine-tuning, final epoch",
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epochs": epochs,
        "batch_size": batch_size,
        "max_length": max_length,
        "optimizer": "AdamW",
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "schedule": "linear decay after linear warmup",
        "warmup_steps": warmup_steps,
        "optimizer_steps": steps,
        "max_grad_norm": 1.0,
        "precision": "bf16 autocast" if use_bf16 else "float32",
    }
