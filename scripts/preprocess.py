"""Подготовка выборок Kinopoisk для классификации с ruRoBERTa-large."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

if __package__:
    from .download_dataset import DATA_DIR, ROOT, SPLITS, validate
else:
    from download_dataset import DATA_DIR, ROOT, SPLITS, validate


OUTPUT = ROOT / "data" / "processed"
TOKENIZER_DIR = ROOT / ".cache" / "ruRoberta-large"
MODEL = "ai-forever/ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
MAX_LENGTH = 512


def load_tokenizer():
    """Использовать кэш EDA, а при первом запуске загрузить только токенизатор."""
    for filename in ("config.json", "vocab.json", "merges.txt"):
        if not (TOKENIZER_DIR / filename).is_file():
            hf_hub_download(MODEL, filename, revision=REVISION, local_dir=TOKENIZER_DIR)
    return AutoTokenizer.from_pretrained(
        TOKENIZER_DIR, local_files_only=True, truncation_side="right",
        model_max_length=MAX_LENGTH,
    )


def prepare_split(split: str) -> Dataset:
    path = DATA_DIR / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path.name}. Сначала запусти scripts/download_dataset.py")
    validate(path, SPLITS[split])
    rows = []
    seen = {}
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            review_id, label = row["id"], row["label"]
            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(f"{split}, id={review_id}: отсутствует текст отзыва")
            text = " ".join(row["text"].split())

            # Регистр игнорируем только при поиске повторов в обучающей выборке.
            if split == "train":
                key = text.casefold()
                if key in seen:
                    first_id, first_label = seen[key]
                    if label != first_label:
                        raise ValueError(f"Противоречивые метки у отзывов {first_id} и {review_id}")
                    print(f"Пропущен повтор {review_id}, оставлен {first_id}.")
                    continue
                seen[key] = (review_id, label)
            rows.append({"id": review_id, "text": text, "labels": label})
    return Dataset.from_list(rows)


def tokenize(batch, tokenizer):
    # Дополнение до длины самого длинного примера выполняется при сборке батча.
    return tokenizer(
        batch["text"], max_length=MAX_LENGTH, truncation=True, padding=False,
        add_special_tokens=True, return_attention_mask=True, return_token_type_ids=False,
    )


def main():
    tokenizer = load_tokenizer()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # При ошибке чтения или токенизации предыдущие файлы останутся на месте.
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        for split in SPLITS:
            data = prepare_split(split)
            encoded = data.map(
                tokenize, fn_kwargs={"tokenizer": tokenizer}, batched=True, batch_size=128,
                remove_columns=["text"], desc=f"Токенизация {split}",
            )
            encoded.to_parquet(str(Path(tmp) / f"{split}.parquet"))
            print(f"{split}: {len(encoded)} из {SPLITS[split]} отзывов")
        for split in SPLITS:
            filename = f"{split}.parquet"
            (Path(tmp) / filename).replace(OUTPUT / filename)
    print(f"Готовые выборки сохранены в {OUTPUT}")


if __name__ == "__main__":
    main()
