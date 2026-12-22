"""Локальный прогноз. В памяти находится максимум одна модель."""

import gc
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

ROOT = Path(__file__).resolve().parents[1]


class Inference(QObject):
    status = Signal(str)
    result = Signal(dict)
    error = Signal(str)
    done = Signal()

    def __init__(self):
        super().__init__()
        self.active = None
        self.model = None
        self.tokenizer = None

    @Slot(str, list)
    def run(self, text, names):
        try:
            import torch
            from transformers import AutoTokenizer
            from src.experiment import load_best, NAMES
            from scripts.preprocess import MAX_LENGTH

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            clean = " ".join(text.split())
            if not clean:
                raise ValueError("Введите текст отзыва.")
            if self.tokenizer is None:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    ROOT / "models" / names[0], local_files_only=True)
            tokens = self.tokenizer(clean, truncation=False, verbose=False)["input_ids"]
            inputs = self.tokenizer(clean, truncation=True, max_length=MAX_LENGTH,
                                    return_tensors="pt", return_token_type_ids=False).to(device)
            with torch.inference_mode():
                for step, name in enumerate(names, 1):
                    self.status.emit(f"{step} из {len(names)}   ·   {NAMES[name]}")
                    if self.active != name:
                        self.model = None
                        self.active = None
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        self.model = load_best(name, device)
                        self.active = name
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        # После прогрева измеряем только прямой проход, без чтения файла.
                        self.model(**inputs)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        start = time.perf_counter()
                        logits = self.model(**inputs).logits
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        elapsed = (time.perf_counter() - start) * 1000
                    self.result.emit(dict(name=name, probs=logits[0].float().softmax(0).tolist(),
                                          elapsed=elapsed, tokens=len(tokens), maximum=MAX_LENGTH,
                                          device="GPU" if device.type == "cuda" else "CPU"))
        except Exception as exc:
            self.error.emit(f"Не удалось получить прогноз. {exc}")
        finally:
            self.done.emit()
