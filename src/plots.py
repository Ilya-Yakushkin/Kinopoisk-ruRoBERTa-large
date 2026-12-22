"""Графики для анализа экспериментов и просмотра в приложении."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from src.experiment import FIGURES, NAMES

COLORS = ["#516788", "#008780", "#326CCA", "#9756AA", "#CA602D"]
SHORT = ["Голова", "+2 блока", "+4 блока", "+8 блоков", "Все"]


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=155, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def curves(runs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, split, field, title in [
        (axes[0, 0], "train", "loss", "Потери на обучении"),
        (axes[0, 1], "validation", "loss", "Потери на валидации"),
        (axes[1, 0], "train", "f1_macro", "F1-macro на обучении"),
        (axes[1, 1], "validation", "f1_macro", "F1-macro на валидации"),
    ]:
        for (name, run), color in zip(runs.items(), COLORS):
            epochs = [e["epoch"] for e in run["history"]]
            values = [e[split][field] for e in run["history"]]
            ax.plot(epochs, values, "o-", lw=2, ms=4, color=color, label=NAMES[name])
            if split == "validation" and field == "f1_macro":
                best = run["best_epoch"]
                ax.scatter(best, values[best-1], s=110, facecolors="none", edgecolors=color, lw=2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Эпоха")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5,
               frameon=False, fontsize=10)
    save(fig, "learning_curves")


def bars(summary):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, field, scale, title, fmt in [
        (axes[0, 0], "f1_macro", 1, "F1-macro на тесте", "%.3f"),
        (axes[0, 1], "trainable", 1e6, "Обучаемые параметры, млн", "%.2f"),
        (axes[1, 0], "seconds_per_epoch", 1, "Среднее время эпохи, с", "%.1f"),
        (axes[1, 1], "peak_mib", 1024, "Пик видеопамяти, ГиБ", "%.2f"),
    ]:
        values = summary[field].astype(float) / scale
        ax.set_title(title, loc="left")
        if values.isna().all():
            ax.text(.5, .5, "GPU не использовался", ha="center", transform=ax.transAxes)
            continue
        chart = ax.barh(SHORT, values, color=COLORS, height=.65)
        ax.invert_yaxis()
        ax.set_xlim(0, 1 if field == "f1_macro" else values.max()*1.23)
        ax.bar_label(chart, fmt=fmt, padding=4)
        ax.grid(axis="x")
    save(fig, "comparison")


def confusion(matrices):
    cmap = LinearSegmentedColormap.from_list("ocean", ["#EEF4FA", "#218688", "#17365B"])
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.3), layout="constrained")
    labels = ["Негат.", "Нейтр.", "Позит."]
    vmax = max(m.sum(axis=1).max() for m in matrices.values())
    for ax, (name, matrix) in zip(axes.flat, matrices.items()):
        ax.imshow(matrix, vmin=0, vmax=vmax, cmap=cmap)
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_title(NAMES[name])
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=13,
                    color="white" if count > vmax*.42 else "#162C45", fontweight="bold")
    note = axes[-1, -1]
    note.axis("off")
    note.text(.04, .76, "Матрицы ошибок", fontsize=16, weight="bold")
    note.text(.04, .64, "Строки — истинный класс.\nСтолбцы — прогноз модели.\n\n"
              "На диагонали указано число\nверных ответов. Шкала цвета\nодинакова для всех моделей.",
              va="top", fontsize=12, linespacing=1.5)
    save(fig, "confusion")


def efficiency(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, field, scale, title in zip(axes, ["trainable", "seconds_per_epoch"], [1e6, 1],
                                       ["Обучаемые параметры, млн", "Среднее время эпохи, с"]):
        for i, row in summary.iterrows():
            ax.scatter(row[field] / scale, row.f1_macro, s=105, color=COLORS[i], label=SHORT[i],
                       marker=["o", "s", "^", "D", "P"][i], edgecolor="white", linewidth=.8)
        if field == "trainable":
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 25, 50, 100, 350], ["1", "5", "10", "25", "50", "100", "350"])
            title += " (лог. шкала)"
        ax.set_ylabel("F1-macro на тесте")
        ax.set_xlabel(title)
        ax.grid()
        ax.margins(.12)
    fig.suptitle("Качество классификации и затраты на обучение", weight="bold", fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
    save(fig, "efficiency")


def plot_experiments(runs, summary, matrices):
    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 11, "axes.axisbelow": True, "text.color": "#1C324D",
                         "axes.titleweight": "bold", "axes.titlepad": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#D9E1E9", "grid.color": "#E2E9F0",
                         "xtick.color": "#485C71", "ytick.color": "#485C71",
                         "xtick.major.size": 0, "ytick.major.size": 0}):
        curves(runs)
        bars(summary)
        efficiency(summary)
        confusion(matrices)
