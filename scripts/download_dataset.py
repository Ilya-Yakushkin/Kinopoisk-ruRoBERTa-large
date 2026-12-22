"""Загрузка исходных отзывов Кинопоиска для лабораторной работы № 3."""

import argparse
import json
import shutil
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
DATASET = "ai-forever/kinopoisk-sentiment-classification"
REVISION = "4937df51b02a4c748b38bace5d749524fd90ae4a"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
SPLITS = {"train": 10_500, "validation": 1_500, "test": 1_500}
LABELS = {0: "Bad", 1: "Neutral", 2: "Good"}


def validate(path: Path, expected_rows: int) -> None:
    """Проверить структуру и размер выборки без изменения исходных записей."""
    count = 0
    with path.open(encoding="utf-8-sig") as file:
        for count, line in enumerate(file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}, строка {count}: некорректный JSON") from error
            if not isinstance(row, dict) or not {"id", "text", "label", "label_text"} <= row.keys():
                raise ValueError(f"{path.name}, строка {count}: неверный набор полей")
            label = row["label"]
            if type(label) is not int or label not in LABELS or LABELS[label] != row["label_text"]:
                raise ValueError(f"{path.name}, строка {count}: неизвестная метка тональности")
    if count != expected_rows:
        raise ValueError(f"{path.name}: ожидалось {expected_rows} записей, получено {count}")


def download(force: bool) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split, expected_rows in SPLITS.items():
        path = DATA_DIR / f"{split}.jsonl"
        if path.exists() and not force:
            try:
                validate(path, expected_rows)
            except ValueError as error:
                raise ValueError(f"{error}. Для повторной загрузки используй --force.") from error
            print(f"{path.name} уже загружен и проверен ({expected_rows} записей).")
            continue

        print(f"Скачиваю {path.name}...", flush=True)
        with TemporaryDirectory(dir=DATA_DIR) as directory:
            temporary = Path(directory) / path.name
            with urlopen(f"{BASE_URL}/{path.name}", timeout=60) as response, temporary.open("wb") as target:
                shutil.copyfileobj(response, target)
            validate(temporary, expected_rows)
            temporary.replace(path)
        print(f"{path.name} сохранён ({expected_rows} записей).")
    print(f"Датасет готов. Папка: {DATA_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Заново скачать все выборки")
    args = parser.parse_args()
    try:
        download(args.force)
    except (OSError, HTTPException, ValueError) as error:
        parser.exit(1, f"Ошибка загрузки: {error}\n")
