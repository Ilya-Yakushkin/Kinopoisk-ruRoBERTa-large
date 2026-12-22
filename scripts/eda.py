"""Разведочный анализ Kinopoisk. Запуск из корня проекта: python scripts/eda.py"""

import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from tokenizers import ByteLevelBPETokenizer
from tokenizers.processors import RobertaProcessing

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
TOKENIZER_DIR = ROOT / ".cache" / "ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
LABELS = {"Bad": "Отрицательные", "Neutral": "Нейтральные", "Good": "Положительные"}
COLORS = ["#BB4C38", "#596889", "#008377"]
LIMITS = (128, 256, 384, 512)
WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def save_table(name, rows):
    pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False,
                              encoding="utf-8-sig", float_format="%.3f")


def read_split(split):
    path = RAW / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path.name}. Сначала запусти scripts/download_dataset.py")
    frame = pd.read_json(path, lines=True, dtype=False)
    if not {"id", "text", "label", "label_text"} <= set(frame.columns):
        raise ValueError(f"{path.name} содержит неожиданный набор столбцов")
    frame["normalized"] = frame.text.fillna("").map(lambda s: " ".join(s.casefold().split()))
    return frame


def audit(splits):
    """Проверить структуру и совпадения. Не менять порядок и состав выборок."""
    quality, classes, overlaps = [], [], []
    for split, df in splits.items():
        valid = df[df.normalized.ne("")]
        expected = df.label.map(dict(enumerate(LABELS)))
        quality.append({
            "split": split, "rows": len(df),
            **{f"missing_{col}": df[col].isna().sum() for col in ("id", "text", "label", "label_text")},
            "empty_or_missing_text": len(df) - len(valid),
            "invalid_labels": (expected.isna() | expected.ne(df.label_text)).sum(),
            "duplicate_ids": df.id.duplicated().sum(),
            "duplicate_texts": valid.text.duplicated().sum(),
            "duplicate_normalized": valid.normalized.duplicated().sum(),
        })
        for label in LABELS:
            count = df.label_text.eq(label).sum()
            classes.append(dict(split=split, label=label, count=count, percent=100 * count / len(df)))
    for first, second in combinations(splits, 2):
        row = dict(first=first, second=second)
        for key in ("text", "normalized"):
            a, b = (set(splits[s][key].dropna()) - {""} for s in (first, second))
            row[key] = len(a & b)
        overlaps.append(row)
    all_data = pd.concat(splits, names=["split", "row"]).reset_index()
    valid = all_data[all_data.normalized.ne("")]
    repeated = valid[valid.normalized.duplicated(keep=False)].copy()
    repeated["pair"] = repeated.groupby("normalized", sort=False).ngroup() + 1
    save_table("duplicates", repeated[["pair", "split", "id", "label_text"]].sort_values("pair"))
    conflicts = []
    for key in ("text", "normalized"):
        counts = valid.groupby(key).label.nunique()
        conflicts.append(dict(comparison=key, conflicting_groups=(counts > 1).sum()))
    save_table("quality", quality)
    save_table("overlap", overlaps)
    save_table("conflicts", conflicts)
    save_table("classes", classes)
    print(pd.DataFrame(quality).to_string(index=False))
    return pd.DataFrame(classes)


def token_lengths(texts):
    # Загружаем только файлы токенизатора. Веса модели для EDA не нужны.
    for file in ("vocab.json", "merges.txt", "config.json"):
        if not (TOKENIZER_DIR / file).exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download("ai-forever/ruRoberta-large", file, revision=REVISION,
                            local_dir=TOKENIZER_DIR)
    config = json.loads((TOKENIZER_DIR / "config.json").read_text(encoding="utf-8"))
    tokenizer = ByteLevelBPETokenizer(str(TOKENIZER_DIR / "vocab.json"),
                                      str(TOKENIZER_DIR / "merges.txt"))
    tokenizer.post_processor = RobertaProcessing(
        sep=("</s>", config["eos_token_id"]), cls_token=("<s>", config["bos_token_id"]),
        add_prefix_space=False,
    )
    if len(tokenizer.encode("").ids) != 2:
        raise ValueError("Проверь добавление двух служебных токенов RoBERTa")
    lengths = []
    for start in range(0, len(texts), 128):
        batch = tokenizer.encode_batch(texts[start:start + 128])
        lengths.extend(len(item.ids) for item in batch)
    return lengths


def analyze_train(df):
    """Считать признаки исходного текста. Нормализация применяется только для поиска повторов."""
    df = df[df.normalized.ne("")].copy()
    df["chars"] = df.text.str.len()
    df["words"] = df.text.map(lambda s: len(WORD.findall(s)))
    df["tokens"] = token_lengths(df.text.tolist())
    patterns = {
        "html": r"</?[a-zA-Z][^<>]*>",
        "link": r"(?i)\b(?:https?://|www\.)",
        "line_break": r"[\r\n]",
        "tab": r"\t",
        "question": r"\?",
        "exclamation": r"!",
        "ellipsis": r"(?:\.{3}|…)",
        "latin": r"[a-zA-Z]",
        "score_out_of_10": r"(?i)(?<!\d)(?:10|[0-9])(?:[.,]\d+)?\s*(?:из|/)\s*10\b",
    }
    for name, pattern in patterns.items():
        df[name] = df.text.str.contains(pattern)

    lengths, truncation, features, frequencies, examples = [], [], [], [], []
    groups = {"all": df, **{key: df[df.label_text.eq(key)] for key in LABELS}}
    for group, part in groups.items():
        for unit in ("chars", "words", "tokens"):
            stats = part[unit].describe(percentiles=[.25, .5, .75, .9, .95, .99])
            lengths.append(dict(group=group, unit=unit, **stats.to_dict()))
        for limit in LIMITS:
            removed = (part.tokens - limit).clip(lower=0)
            # В каждой последовательности два служебных токена всегда сохраняются.
            truncation.append(dict(group=group, limit=limit, truncated=removed.gt(0).sum(),
                                   percent=100 * removed.gt(0).mean(),
                                   lost_content_percent=100 * removed.sum() / (part.tokens - 2).sum()))
        for name in patterns:
            features.append(dict(group=group, feature=name, count=part[name].sum(),
                                 percent=100 * part[name].mean()))
        if group != "all":
            counter = Counter(word for text in part.text for word in WORD.findall(text.casefold()))
            for word, count in counter.most_common(30):
                frequencies.append(dict(group=group, word=word, count=count,
                                        per_1000_words=1000 * count / part.words.sum()))
            ordered = part.sort_values("chars", kind="stable")
            for kind, idx in (("shortest", 0), ("middle", len(part) // 2), ("longest", -1)):
                example = ordered.iloc[idx]
                examples.append(dict(group=group, kind=kind, id=example.id, chars=example.chars,
                                     words=example.words, tokens=example.tokens,
                                     excerpt=" ".join(example.text.split())[:150]))
    for name, rows in (("lengths", lengths), ("truncation", truncation), ("features", features),
                       ("words", frequencies), ("examples", examples)):
        save_table(name, rows)
    print(pd.DataFrame(lengths).head(3).round(1).to_string(index=False))
    print(pd.DataFrame(truncation).head(4).round(2).to_string(index=False))
    return df, pd.DataFrame(truncation)


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def plot_results(classes, train, truncation):
    plt.rcParams.update({
        "font.size": 11, "text.color": "#192C40", "axes.labelcolor": "#334862",
        "axes.titleweight": "bold", "axes.titlepad": 14, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#CBD5DF",
        "axes.axisbelow": True, "grid.color": "#E2E9F0", "xtick.color": "#334862",
        "ytick.color": "#334862", "ytick.major.size": 0, "xtick.major.size": 0,
    })
    fig, ax = plt.subplots(figsize=(9, 4))
    left = np.zeros(3)
    for (key, label), color in zip(LABELS.items(), COLORS):
        part = classes[classes.label.eq(key)]
        bars = ax.barh(part.split, part.percent, left=left, label=label, color=color, height=.6)
        ax.bar_label(bars, labels=part["count"].astype(str), label_type="center",
                     color="white", fontweight="bold")
        left += part.percent.to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 100 / 3, 200 / 3, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    ax.set_title("Доля классов и число отзывов в каждой выборке", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=3, frameon=False)
    save_figure(fig, "classes")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), layout="constrained")
    for ax, unit, title in zip(axes, ("chars", "words", "tokens"), ("Символы", "Слова", "Токены")):
        values = train[unit]
        ax.hist(values, bins=75, color="#277C91", edgecolor="white", linewidth=.4)
        for value, name, color in [(values.median(), "Медиана", "#162C4A"),
                                   (values.quantile(.95), "95-й перцентиль", "#BD4F28")]:
            ax.axvline(value, label=f"{name} · {value:g}", color=color, lw=2, ls="--")
        ax.grid(axis="y")
        ax.set_xlim(left=0)
        ax.set_ylabel("Отзывов")
        ax.set_title(title, loc="left", pad=6)
        ax.legend(frameon=False)
    fig.suptitle("Длина отзывов в обучающей выборке", fontsize=16, fontweight="bold")
    save_figure(fig, "lengths")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, unit, title in zip(axes, ("words", "tokens"), ("Число слов", "Число токенов")):
        data = [train.loc[train.label_text.eq(key), unit] for key in LABELS]
        boxes = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=.5,
                           tick_labels=list(LABELS.values()), medianprops={"color": "#172639", "lw": 2},
                           flierprops={"markersize": 2, "alpha": .22, "markeredgecolor": "#425575"})
        for box, color in zip(boxes["boxes"], COLORS):
            box.set(facecolor=color, alpha=.72, edgecolor=color)
        ax.grid(axis="x")
        ax.set_title(title, loc="left")
        ax.set_xlim(left=0)
    axes[0].invert_yaxis()
    fig.suptitle("Длина отзывов по тональности · train", fontsize=15, fontweight="bold")
    save_figure(fig, "by_class")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    overall = truncation[truncation.group.eq("all")]
    x = np.arange(len(LIMITS))
    for offset, field, label, color in [
        (-.18, "percent", "Обрезанные отзывы", "#344E79"),
        (.18, "lost_content_percent", "Потерянные токены текста", "#D4753A"),
    ]:
        bars = ax.bar(x + offset, overall[field], width=.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_xticks(x, LIMITS)
    ax.set_xlabel("Лимит токенов с учётом двух служебных", labelpad=10)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y")
    ax.set_title("Влияние обрезки на обучающую выборку", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2, frameon=False)
    save_figure(fig, "truncation")


def main():
    for folder in (TABLES, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    splits = {name: read_split(name) for name in ("train", "validation", "test")}
    classes = audit(splits)
    train, truncation = analyze_train(splits["train"])
    plot_results(classes, train, truncation)
    print(f"Графики и таблицы сохранены в {ROOT / 'reports'}")


if __name__ == "__main__":
    main()
