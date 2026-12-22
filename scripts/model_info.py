"""Проверка ruRoBERTa-large на одном батче без обновления весов."""

import csv
import hashlib
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import DataCollatorWithPadding

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_dataset import LABELS, ROOT
from scripts.preprocess import MODEL, OUTPUT, TOKENIZER_DIR, load_tokenizer
from src.model import configure_training, load_classifier


STRATEGIES = {"head_only": 0, "last_2": 2, "last_4": 4, "last_8": 8, "full": None}
# Версия Safetensors из https://huggingface.co/ai-forever/ruRoberta-large/discussions/2
WEIGHTS_REVISION = "a7f24b7854adc71f08e3b976b6dd5f7223485323"
WEIGHTS_SHA256 = "39fd1e45ab63aac463ced45aa903fceb1f31b4a2aa32b1556781ab8338c5f0ce"
METRICS = ROOT / "reports" / "metrics" / "model_info.csv"
MIB = 1024 ** 2


def ensure_weights():
    path = TOKENIZER_DIR / "model.safetensors"
    if not path.is_file():
        hf_hub_download(MODEL, path.name, revision=WEIGHTS_REVISION, local_dir=TOKENIZER_DIR)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Контрольная сумма {path.name} не совпадает с версией {WEIGHTS_REVISION}")


def example_batch(tokenizer, device):
    path = OUTPUT / "train.parquet"
    if not path.is_file():
        raise FileNotFoundError("Сначала запусти scripts/preprocess.py")
    columns = ["input_ids", "attention_mask", "labels"]
    rows = next(pq.ParquetFile(path).iter_batches(batch_size=4, columns=columns)).to_pylist()
    return DataCollatorWithPadding(tokenizer)(rows).to(device)


@torch.no_grad()
def check_padding(model, batch):
    """Сравнить логиты короткого отзыва в батче и отдельно без дополнения."""
    model.eval()
    mask = batch["attention_mask"]
    lengths = mask.sum(dim=1)
    index = int(lengths.argmin())
    length = int(lengths[index])
    if length == mask.size(1):
        raise ValueError("Для проверки дополнения нужны отзывы разной длины")
    ids = batch["input_ids"]
    if not torch.equal(ids.ne(model.config.pad_token_id), mask.bool()):
        raise ValueError("Маска не соответствует идентификатору дополнения")
    padded = model(input_ids=ids, attention_mask=mask).logits[index]
    single = model(input_ids=ids[index:index+1, :length],
                   attention_mask=mask[index:index+1, :length]).logits[0]
    torch.testing.assert_close(padded, single, rtol=1e-4, atol=1e-5)
    return (padded - single).abs().max().item()


def probe(model, batch, strategy, last_layers):
    """Измерить пик памяти PyTorch на прямом и обратном проходах в FP32."""
    configure_training(model, last_layers)
    model.train()
    torch.manual_seed(42)
    device = batch["input_ids"].device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    result = model(**batch)
    if result.logits.shape != (len(batch["labels"]), len(LABELS)) or not result.loss.isfinite():
        raise RuntimeError(f"{strategy}: некорректный выход модели")
    result.loss.backward()
    peak = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = round(torch.cuda.max_memory_allocated(device) / MIB, 1)

    params = list(model.parameters())
    first_trainable = len(model.roberta.encoder.layer) - (last_layers or 0)
    for name, param in model.named_parameters():
        expected = last_layers is None or name.startswith("classifier.")
        if last_layers is not None and name.startswith("roberta.encoder.layer."):
            expected = int(name.split(".")[3]) >= first_trainable
        if param.requires_grad != expected or (param.grad is not None) != expected:
            raise RuntimeError(f"{strategy}: ошибка расчёта градиента {name}")
    norms = [p.grad.norm() for p in params if p.requires_grad]
    if not torch.isfinite(torch.stack(norms)).all():
        raise RuntimeError(f"{strategy}: обнаружен неконечный градиент")
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    return {
        "strategy": strategy,
        "trainable_blocks": len(model.roberta.encoder.layer) if last_layers is None else last_layers,
        "trainable_embeddings": last_layers is None,
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "trainable_percent": round(100 * trainable / total, 4),
        "batch_size": len(batch["labels"]),
        "sequence_length": batch["input_ids"].shape[1],
        "peak_allocated_mib_fp32": peak,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    tokenizer = load_tokenizer()
    ensure_weights()
    model = load_classifier(TOKENIZER_DIR, tokenizer, LABELS).to(device)
    config = model.config
    print(f"{model.__class__.__name__}: {config.num_hidden_layers} блоков, "
          f"{config.num_attention_heads} голов внимания, размерность {config.hidden_size}")
    print(model.classifier)
    print(f"Память параметров: {sum(p.numel() * p.element_size() for p in model.parameters()) / MIB:.1f} МиБ")

    batch = example_batch(tokenizer, device)
    print(f"Максимальная разница логитов при дополнении: {check_padding(model, batch):.2e}")
    rows = []
    for strategy, last_layers in STRATEGIES.items():
        row = probe(model, batch, strategy, last_layers)
        rows.append(row)
        memory = f", пик GPU: {row['peak_allocated_mib_fp32']} МиБ" if device.type == "cuda" else ""
        print(f"{strategy:10} {row['trainable_params']:>12,} параметров "
              f"({row['trainable_percent']:6.2f}%){memory}")
    model.zero_grad(set_to_none=True)
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    with METRICS.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Таблица сохранена в {METRICS}")


if __name__ == "__main__":
    main()
