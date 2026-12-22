"""Общие операции для обучения, проверки и настольного приложения."""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import RobertaForSequenceClassification
from src.definitions import NAMES

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_best(name, device):
    return RobertaForSequenceClassification.from_pretrained(
        MODELS / name, local_files_only=True, use_kernels=False, use_safetensors=True,
    ).to(device).eval()


def scores(truth, predicted):
    p, r, f, _ = precision_recall_fscore_support(
        truth, predicted, labels=[0, 1, 2], average="macro", zero_division=0)
    return dict(accuracy=float(accuracy_score(truth, predicted)), precision_macro=float(p),
                recall_macro=float(r), f1_macro=float(f),
                f1_weighted=float(f1_score(truth, predicted, average="weighted", zero_division=0)))


class Reviews:
    """Динамическое дополнение до размера батча без повторной токенизации."""

    def __init__(self, split, device):
        table = pq.read_table(ROOT / "data" / "processed" / f"{split}.parquet")
        self.ids = table["id"].to_pylist()
        self.labels = torch.tensor(table["labels"].to_pylist(), device=device)
        sequences = table["input_ids"].to_pylist()
        self.lengths = [len(seq) for seq in sequences]
        self.inputs = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(seq, dtype=torch.long) for seq in sequences], batch_first=True,
            padding_value=0).to(device)

    def batches(self, size, seed=None):
        # У близких по длине отзывов меньше дополнения. На каждой эпохе меняем состав групп.
        order = list(range(len(self.ids)))
        rng = random.Random(seed)
        if seed is not None:
            rng.shuffle(order)
        order.sort(key=lambda i: self.lengths[i] // 32)
        groups = [order[i:i+size] for i in range(0, len(order), size)]
        if seed is not None:
            rng.shuffle(groups)
        for indices in groups:
            length = max(self.lengths[i] for i in indices)
            index = torch.tensor(indices, device=self.inputs.device)
            ids = self.inputs.index_select(0, index)[:, :length].contiguous()
            yield indices, dict(input_ids=ids, attention_mask=ids.ne(0).long(),
                                labels=self.labels.index_select(0, index))


@torch.no_grad()
def predict(model, data, batch_size, bf16=False):
    model.eval()
    device = data.inputs.device
    logits = torch.empty((len(data.ids), 3), device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        for indices, batch in data.batches(batch_size):
            batch.pop("labels")
            logits[indices] = model(**batch).logits.float()
    loss = torch.nn.functional.cross_entropy(logits, data.labels).item()
    probs = logits.softmax(-1).cpu().numpy()
    return {"loss": loss, **scores(data.labels.tolist(), probs.argmax(1))}, probs
