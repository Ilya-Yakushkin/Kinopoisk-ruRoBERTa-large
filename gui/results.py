"""Просмотр сохранённых результатов без запуска обучения и загрузки весов."""

import csv
import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QPlainTextEdit, QSizePolicy,
                               QStackedWidget, QVBoxLayout, QWidget)

from gui.inference import ROOT
from gui.widgets import button, card, label, percent, set_row, table
from src.definitions import CLASSES, NAMES

REPORTS = ROOT / "reports"


def read_csv(name):
    path = REPORTS / "metrics" / f"{name}.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


class Results(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        frame, inside = card()
        layout.addWidget(frame)
        toolbar = QHBoxLayout()
        self.choice = QComboBox()
        self.choice.setAccessibleName("Раздел результатов")
        self.choice.addItems(["Метрики на тесте", "Кривые обучения", "Ресурсы и качество",
                              "Матрицы ошибок", "Качество и затраты", "Ошибки классификации"])
        toolbar.addWidget(self.choice)
        toolbar.addStretch()
        toolbar.addWidget(button("Обновить", self.reload))
        inside.addLayout(toolbar)
        self.stack = QStackedWidget()
        inside.addWidget(self.stack, 1)
        self.summary = table(["Стратегия", "Эпохи¹", "Accuracy", "F1-macro", "Precision", "Recall",
                              "Парам., млн", "Время, мин", "Пик, ГиБ"])
        self.stack.addWidget(self.summary)
        self.chart = label()
        self.chart.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.chart.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.stack.addWidget(self.chart)
        self.image = QPixmap()
        self.stack.addWidget(self.error_page())
        self.note = label("", "caption", True)
        inside.addWidget(self.note)
        self.choice.currentIndexChanged.connect(self.change_view)
        self.reload()

    def error_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        self.strategy = QComboBox()
        for key, name in NAMES.items():
            self.strategy.addItem(name, key)
        self.filter = QComboBox()
        self.filter.addItems(["Все ошибки", "Ошиблись все модели", "Только обрезанные отзывы",
                              "Примеры с разбором"])
        controls.addWidget(self.strategy)
        controls.addWidget(self.filter)
        controls.addStretch()
        self.err_count = label("", "caption")
        controls.addWidget(self.err_count)
        layout.addLayout(controls)
        self.errors = table(["ID", "Истинный класс", "Прогноз", "Вероятность", "Токенов до обрезки"])
        layout.addWidget(self.errors, 3)
        self.review = QPlainTextEdit()
        self.review.setReadOnly(True)
        self.review.setPlaceholderText("Выберите ошибку, чтобы прочитать исходный отзыв.")
        layout.addWidget(self.review, 2)
        self.explanation = label("", "note", True)
        layout.addWidget(self.explanation)
        self.strategy.currentIndexChanged.connect(self.show_errors)
        self.filter.currentIndexChanged.connect(self.show_errors)
        self.errors.currentCellChanged.connect(self.show_review)
        return page

    def reload(self):
        self.metrics = read_csv("comparison")
        self.mistakes = read_csv("errors")
        self.examples = {r["id"]: r for r in read_csv("error_examples")}
        self.texts = {}
        raw = ROOT / "data" / "raw" / "test.jsonl"
        if self.mistakes and raw.exists():
            with raw.open(encoding="utf-8-sig") as file:
                self.texts = {row["id"]: row["text"] for row in map(json.loads, file)}
        for row in self.metrics:
            name = row["strategy"]
            values = [NAMES[name], f"{row['best_epoch']} / {row['epochs']}"]
            values.extend(f"{float(row[key]):.3f}" for key in
                          ["accuracy", "f1_macro", "precision_macro", "recall_macro"])
            values.extend([f"{int(row['trainable'])/1e6:.2f}", f"{float(row['train_seconds'])/60:.1f}",
                           f"{float(row['peak_mib'])/1024:.2f}" if row["peak_mib"] else "—"])
            set_row(self.summary, list(NAMES).index(name), values)
        self.change_view()

    def change_view(self):
        idx = self.choice.currentIndex()
        if idx == 0:
            self.stack.setCurrentIndex(0)
            self.note.setText("¹ Лучшая эпоха / всего эпох. Precision и Recall усреднены по классам. "
                              "Время включает только обучение. Пик относится к памяти тензоров PyTorch.")
        elif idx == 5:
            self.stack.setCurrentIndex(2)
            self.show_errors()
            self.note.setText("Ошибки упорядочены по убыванию вероятности предсказанного класса. "
                              "Внизу показан полный текст до обрезки.")
        else:
            self.stack.setCurrentIndex(1)
            filename = ["learning_curves", "comparison", "confusion", "efficiency"][idx-1]
            self.image = QPixmap(str(REPORTS / "figures" / f"{filename}.png"))
            self.fit_chart()
            self.note.setText("Кольцом отмечена лучшая эпоха каждой модели по F1-macro на валидации."
                              if idx == 1 else "Данные получены при тестировании лучших версий моделей.")
        if not self.metrics:
            self.note.setText("После обучения запустите scripts/evaluate.py и нажмите «Обновить».")

    def fit_chart(self):
        if self.image.isNull():
            self.chart.setText("График пока недоступен")
        else:
            self.chart.setPixmap(self.image.scaled(self.chart.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                   Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.stack.currentIndex() == 1:
            self.fit_chart()

    def show_errors(self):
        group = self.filter.currentIndex()
        rows = [r for r in self.mistakes if r["strategy"] == self.strategy.currentData()
                and (group != 1 or int(r["wrong_models"]) == len(NAMES))
                and (group != 2 or r["truncated"] == "True")
                and (group != 3 or r["id"] in self.examples)]
        self.err_count.setText(f"Ошибок: {len(rows)}")
        self.errors.blockSignals(True)
        self.errors.setRowCount(len(rows))
        for i, row in enumerate(rows):
            set_row(self.errors, i, [row["id"], CLASSES[int(row["label"])],
                                     CLASSES[int(row["prediction"])], percent(float(row["confidence"])),
                                     row["tokens"]])
        self.errors.blockSignals(False)
        self.errors.setCurrentCell(0, 0)
        self.errors.scrollToTop()
        self.show_review()

    def show_review(self):
        item = self.errors.item(self.errors.currentRow(), 0)
        self.review.setPlainText(self.texts.get(item.text(), "Загрузите data/raw/test.jsonl для просмотра.")
                                 if item else "")
        example = self.examples.get(item.text()) if item else None
        self.explanation.setVisible(bool(example))
        if example:
            self.explanation.setText(example["возможное объяснение"])
