"""Оценка лучших по валидации версий моделей на отложенных отзывах."""

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.preprocess import DATA_DIR, MAX_LENGTH, load_tokenizer
from src.experiment import METRICS, NAMES, Reviews, load_best, predict, read_json, scores
from src.plots import plot_experiments


def original_lengths(data):
    """Определить факт обрезки до 512, отличая его от длины ровно 512."""
    tokenizer = load_tokenizer()
    with (DATA_DIR / "test.jsonl").open(encoding="utf-8-sig") as file:
        rows = [json.loads(line) for line in file]
    if [r["id"] for r in rows] != data.ids or [r["label"] for r in rows] != data.labels.tolist():
        raise ValueError("ID или метки исходной и обработанной тестовой выборки различаются")
    lengths = []
    for start in range(0, len(rows), 128):
        texts = [" ".join(r["text"].split()) for r in rows[start:start+128]]
        ids = tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        lengths.extend(map(len, ids))
    if [min(n, MAX_LENGTH) for n in lengths] != data.lengths:
        raise ValueError("Длина входов не совпала с результатом предобработки")
    return np.array(lengths)


def summarize(name, run, metrics):
    history = run["history"]
    best = history[run["best_epoch"]-1]
    times = [r["train_seconds"] for r in history]
    return dict(strategy=name, epochs=len(history), best_epoch=run["best_epoch"],
                validation_f1=best["validation"]["f1_macro"], **metrics,
                trainable=run["trainable"], trainable_percent=100*run["trainable"]/run["total"],
                train_seconds=sum(times), seconds_per_epoch=np.mean(times),
                seconds_first_3=sum(times[:3]) if len(times) >= 3 else None,
                validation_f1_epoch_3=history[2]["validation"]["f1_macro"] if len(times) >= 3 else None,
                validation_seconds=sum(r["validation_seconds"] for r in history),
                peak_mib=max((r["peak_mib"] for r in history if r["peak_mib"] is not None), default=None))


def paired_intervals(predictions, repeats=3000):
    """Парный бутстрэп разности F1-macro относительно полного дообучения."""
    truth = predictions.drop_duplicates("id").set_index("id").label
    wide = predictions.pivot(index="id", columns="strategy", values="prediction").loc[truth.index]
    rng = np.random.default_rng(42)
    # Одинаковые индексы для всех моделей, исходное число отзывов каждого класса.
    by_label = [np.flatnonzero(truth.to_numpy() == i) for i in range(3)]
    samples = [rng.choice(idx, size=(repeats, len(idx))) for idx in by_label]
    distributions = {}
    for name in NAMES:
        pred = wide[name].to_numpy()
        matrices = np.array([[(pred[batch] == j).sum(axis=1) for j in range(3)] for batch in samples])
        correct = np.array([matrices[i, i] for i in range(3)])
        distributions[name] = (2 * correct / (matrices.sum(0) + matrices.sum(1))).mean(0)
    rows = []
    for name in NAMES:
        if name != "full":
            diff = distributions[name] - distributions["full"]
            low, high = np.quantile(diff, [.025, .975])
            rows.append(dict(strategy=name, reference="full", repeats=repeats, ci_low=low, ci_high=high))
    return rows


def main():
    runs = {name: read_json(METRICS / f"history_{name}.json") for name in NAMES}
    if not all(run["finished"] for run in runs.values()):
        raise RuntimeError("Сначала заверши обучение всех пяти стратегий")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Reviews("test", device)
    lengths = original_lengths(data)
    truth = data.labels.cpu().numpy()
    comparisons, per_class, by_length, matrices, results = [], [], [], {}, []
    for name, run in runs.items():
        model = load_best(name, device)
        bf16 = run["precision"] == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported()
        metrics, probs = predict(model, data, run["batch_size"], bf16)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if not np.allclose(probs.sum(1), 1.0, atol=1e-5):
            raise RuntimeError(f"Некорректные вероятности {name}")
        predicted = probs.argmax(1)
        comparisons.append(summarize(name, run, metrics))
        matrices[name] = confusion_matrix(truth, predicted, labels=[0, 1, 2])
        p, r, f, counts = precision_recall_fscore_support(
            truth, predicted, labels=[0, 1, 2], average=None, zero_division=0)
        for i in range(3):
            per_class.append(dict(strategy=name, label=i, precision=p[i], recall=r[i], f1=f[i], support=counts[i]))
        for group, mask in [("complete", lengths <= MAX_LENGTH), ("truncated", lengths > MAX_LENGTH)]:
            if mask.any():
                by_length.append(dict(strategy=name, group=group, count=mask.sum(),
                                      **scores(truth[mask], predicted[mask])))
        results.append(pd.DataFrame(dict(strategy=name, id=data.ids, label=truth, prediction=predicted,
                                         confidence=probs.max(1), p_bad=probs[:, 0], p_neutral=probs[:, 1],
                                         p_good=probs[:, 2], tokens=lengths, truncated=lengths > MAX_LENGTH)))
        print(f"{name}: test F1-macro {metrics['f1_macro']:.4f}, accuracy {metrics['accuracy']:.4f}", flush=True)

    predictions = pd.concat(results, ignore_index=True)
    errors = predictions.loc[predictions.label != predictions.prediction].copy()
    errors["wrong_models"] = errors.groupby("id").id.transform("size")
    errors = errors.sort_values(["strategy", "confidence"], ascending=[True, False])
    summary = pd.DataFrame(comparisons)
    confusion = [dict(strategy=k, actual=i, predicted=j, count=m[i, j])
                 for k, m in matrices.items() for i in range(3) for j in range(3)]
    for filename, rows in [("comparison", summary), ("per_class", per_class), ("by_length", by_length),
                           ("f1_intervals", paired_intervals(predictions)),
                           ("confusion", confusion), ("predictions", predictions), ("errors", errors)]:
        pd.DataFrame(rows).to_csv(METRICS / f"{filename}.csv", index=False, encoding="utf-8-sig",
                                  float_format="%.8f")
    plot_experiments(runs, summary, matrices)


if __name__ == "__main__":
    main()
