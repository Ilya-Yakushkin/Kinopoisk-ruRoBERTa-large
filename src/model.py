"""Загрузка классификатора ruRoBERTa и выбор обучаемых параметров."""

from pathlib import Path

import torch
from transformers import RobertaForSequenceClassification


def load_classifier(directory: Path, tokenizer, labels: dict[int, str], seed: int = 42):
    """Загрузить энкодер из локального checkpoint и создать голову для тональности."""
    torch.manual_seed(seed)
    model, info = RobertaForSequenceClassification.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        use_kernels=False,  # Использовать операции PyTorch без загрузки дополнительных ядер с Hub.
        output_loading_info=True,
        dtype=torch.float32,
        id2label=labels,
        label2id={name: idx for idx, name in labels.items()},
        # В исходном config.json указан 1, но в словаре это <s>, а <pad> имеет ID 0.
        pad_token_id=tokenizer.pad_token_id,
    )
    expected = {f"classifier.{name}" for name, _ in model.classifier.named_parameters()}
    if set(info["missing_keys"]) != expected or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Не удалось корректно загрузить базовую модель: {info}")
    return model


def configure_training(model, last_layers: int | None):
    """0 — только голова, N — голова и N последних блоков, None — все параметры."""
    layers = model.roberta.encoder.layer
    if last_layers is not None and not 0 <= last_layers <= len(layers):
        raise ValueError(f"Число последних блоков должно быть от 0 до {len(layers)}")

    model.zero_grad(set_to_none=True)
    model.requires_grad_(last_layers is None)
    model.classifier.requires_grad_(True)
    if last_layers:
        for layer in layers[-last_layers:]:
            layer.requires_grad_(True)
