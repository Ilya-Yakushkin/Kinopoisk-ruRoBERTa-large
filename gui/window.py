"""Главное окно с одним общим полем отзыва для двух режимов прогноза."""

import json

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QMainWindow, QPlainTextEdit,
                               QProgressBar, QStackedWidget, QTabBar, QVBoxLayout, QWidget)

from gui.inference import Inference, ROOT
from gui.results import Results
from gui.widgets import COLORS, button, card, label, percent, set_row, table
from src.definitions import CLASSES, NAMES


def available_models():
    ready = []
    for key in NAMES:
        history = ROOT / "reports" / "metrics" / f"history_{key}.json"
        if (ROOT / "models" / key / "model.safetensors").exists():
            if not history.exists() or json.loads(history.read_text(encoding="utf-8"))["finished"]:
                ready.append(key)
    return ready


class Window(QMainWindow):
    request = Signal(str, list)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Тональность отзывов  ·  ruRoBERTa-large")
        self.setMinimumSize(980, 670)
        self.resize(1170, 765)
        self.busy = False
        self.compare = False
        self.examples = [
            "Вчера посмотрел фильм про двух братьев, которые спустя много лет возвращаются в родной город. "
            "Шёл в кино без особых ожиданий, а в итоге весь вечер вспоминал отдельные сцены. "
            "Больше всего понравилось, как актёры играют молчание. В эпизоде на старой кухне они почти "
            "ничего не говорят, но сразу понимаешь, почему столько лет не могли помириться. "
            "Здорово, что режиссёр дал этой истории время и не стал объяснять каждую деталь. "
            "Очень тёплое, честное и красивое кино. С удовольствием посмотрю ещё раз.",
            "Весь зал смеялся, а финал меня тронул. Давно не видел такой живой игры актёров.",
            "Красивая картинка, но герои говорят шаблонами. Через полчаса хотелось уйти из зала.",
            "В первой части нам показывают детство героя, во второй — его возвращение домой. "
            "Отдельные сцены запомнились, хотя в целом впечатление смешанное.",
        ]
        self.example_index = 0
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        base = QVBoxLayout(root)
        base.setContentsMargins(0, 0, 0, 0)
        base.setSpacing(0)
        header = QWidget()
        header.setObjectName("header")
        bar = QHBoxLayout(header)
        bar.setContentsMargins(30, 18, 30, 18)
        bar.addWidget(label("Тональность отзывов", "brand"))
        bar.addStretch()
        bar.addWidget(label("Кинопоиск    /   ", "tag"))
        bar.addWidget(label("ruRoBERTa-large", "version"))
        base.addWidget(header)
        body = QVBoxLayout()
        body.setContentsMargins(27, 4, 27, 22)
        base.addLayout(body, 1)
        self.nav = QTabBar()
        self.nav.setExpanding(False)
        self.nav.setDrawBase(False)
        for caption in ("Анализ отзыва", "Сравнение моделей", "Результаты"):
            self.nav.addTab(caption)
        body.addWidget(self.nav)
        self.pages = QStackedWidget()
        body.addWidget(self.pages, 1)
        self.pages.addWidget(self.prediction_page())
        self.results = Results()
        self.pages.addWidget(self.results)
        self.status = label("", "caption", True)
        body.addWidget(self.status)
        self.nav.currentChanged.connect(self.navigate)
        self.text.textChanged.connect(self.reset_prediction)
        self.models.currentIndexChanged.connect(self.reset_prediction)
        self.navigate(0)

        self.thread = QThread(self)
        self.worker = Inference()
        self.worker.moveToThread(self.thread)
        self.request.connect(self.worker.run)
        self.worker.status.connect(self.status.setText)
        self.worker.result.connect(self.display)
        self.worker.done.connect(self.unlock)
        self.worker.error.connect(self.status.setText)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.start()

    def prediction_page(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 15, 0, 10)
        layout.setSpacing(16)
        editor, left = card()
        layout.addWidget(editor, 4)
        top = QHBoxLayout()
        top.addWidget(label("Текст отзыва", "title"))
        top.addStretch()
        self.example = button("Пример", self.fill_example)
        top.addWidget(self.example)
        left.addLayout(top)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("Напишите или вставьте отзыв о фильме…")
        self.text.setAccessibleName("Текст отзыва о фильме")
        left.addWidget(self.text, 1)
        info = QHBoxLayout()
        self.counter = label("", "caption")
        info.addWidget(self.counter)
        info.addStretch()
        self.clear = button("Очистить", self.text.clear)
        info.addWidget(self.clear)
        left.addLayout(info)
        self.model_title = label("Стратегия дообучения", "caption")
        left.addWidget(self.model_title)
        self.models = QComboBox()
        self.models.setAccessibleName("Стратегия дообучения")
        left.addWidget(self.models)
        self.run_button = button("Определить тональность", self.start, True)
        left.addWidget(self.run_button)
        self.output = QStackedWidget()
        layout.addWidget(self.output, 5)

        frame, right = card()
        right.addWidget(label("Прогноз модели", "title"))
        self.verdict = label("", "headline")
        right.addSpacing(10)
        right.addWidget(self.verdict)
        self.length = label("", "caption", True)
        right.addWidget(self.length)
        self.bars, self.probabilities = [], []
        right.addStretch()
        for index, name in enumerate(CLASSES):
            line = QHBoxLayout()
            line.addWidget(label(name))
            line.addStretch()
            value = label()
            line.addWidget(value)
            right.addLayout(line)
            meter = QProgressBar()
            meter.setAccessibleName(name)
            meter.setRange(0, 1000)
            meter.setFixedHeight(10)
            meter.setTextVisible(False)
            meter.setStyleSheet("QProgressBar {background:#eaf0f5; border:none; border-radius:5px;}"
                                "QProgressBar::chunk {background:" + COLORS[index] + "; border-radius:5px;}")
            self.bars.append(meter)
            self.probabilities.append(value)
            right.addWidget(meter)
        right.addStretch()
        self.hint = label("", "note", True)
        right.addWidget(self.hint)
        self.output.addWidget(frame)

        frame, right = card()
        right.addWidget(label("Прогнозы на одном тексте", "title"))
        self.comparison = table(["Стратегия", "Прогноз", "Вероятность", "Время, мс"])
        self.comparison.horizontalHeader().setSectionResizeMode(
            1, self.comparison.horizontalHeader().ResizeMode.ResizeToContents)
        right.addWidget(self.comparison)
        self.comparison_note = label("", "note", True)
        right.addWidget(self.comparison_note)
        right.addWidget(label("Время одного прямого прохода после прогрева. Чтение весов и "
                              "токенизация исключены из замера.", "caption", True))
        self.output.addWidget(frame)
        return page

    def navigate(self, index):
        self.pages.setCurrentIndex(int(index == 2))
        self.status.clear()
        if index == 2:
            self.results.reload()
            return
        self.compare = index == 1
        self.output.setCurrentIndex(index)
        self.model_title.setVisible(not self.compare)
        self.models.setVisible(not self.compare)
        selected = self.models.currentData()
        self.models.blockSignals(True)
        self.models.clear()
        self.ready = available_models()
        for name in self.ready:
            self.models.addItem(NAMES[name], name)
        if self.ready:
            default = selected if selected in self.ready else self.ready[-1]
            self.models.setCurrentIndex(self.ready.index(default))
        self.models.blockSignals(False)
        self.run_button.setText("Сравнить модели" if self.compare else "Определить тональность")
        self.reset_prediction()

    def reset_prediction(self):
        self.verdict.setText("Ожидание анализа")
        self.verdict.setStyleSheet("")
        self.length.setText("Для прогноза модель использует до 512 токенов.")
        self.hint.setText("Здесь появятся вероятности трёх классов и время прогноза.")
        for bar, value in zip(self.bars, self.probabilities):
            bar.setValue(0)
            value.setText("—")
        for i, name in enumerate(NAMES.values()):
            set_row(self.comparison, i, [name, "—", "—", "—"])
        self.comparison_note.setText("Все доступные модели получат один и тот же текст.")
        text = self.text.toPlainText()
        self.counter.setText(f"Символов: {len(text):,}".replace(",", " "))
        self.run_button.setEnabled(bool(text.strip() and self.ready) and not self.busy)
        self.status.setText(f"Доступно моделей: {len(self.ready)} из 5   ·   Обработка на этом компьютере"
                            if self.ready else "Пока нет обученных моделей. Запустите scripts/train.py.")

    def fill_example(self):
        self.text.setPlainText(self.examples[self.example_index])
        self.example_index = (self.example_index + 1) % len(self.examples)

    def start(self):
        self.reset_prediction()
        self.busy = True
        self.set_controls(False)
        self.status.setText("Загрузка модели…")
        names = self.ready if self.compare else [self.models.currentData()]
        self.request.emit(self.text.toPlainText(), names)

    def set_controls(self, enabled):
        self.text.setReadOnly(not enabled)
        for item in (self.run_button, self.clear, self.example, self.models, self.nav):
            item.setEnabled(enabled)

    def unlock(self):
        self.busy = False
        self.set_controls(True)

    def display(self, result):
        probs = result["probs"]
        choice = max(range(3), key=probs.__getitem__)
        name = result["name"]
        tokens, limit = result["tokens"], result["maximum"]
        size = f"Токенов: {tokens}" + (f"  ·  Текст обрезан до {limit}" if tokens > limit else "")
        if tokens <= 50:
            size += "  ·  На коротких текстах модели часто выбирают нейтральный класс."
        elapsed = f"{result['elapsed']:.1f}".replace(".", ",")
        if self.compare:
            index = list(NAMES).index(name)
            set_row(self.comparison, index, [NAMES[name], CLASSES[choice], percent(probs[choice]), elapsed])
            self.comparison.item(index, 1).setForeground(QColor(COLORS[choice]))
            self.comparison_note.setText(size)
        else:
            self.verdict.setText(f"{CLASSES[choice]} отзыв")
            self.verdict.setStyleSheet(f"color: {COLORS[choice]}")
            self.length.setText(size)
            for bar, value, p in zip(self.bars, self.probabilities, probs):
                bar.setValue(round(p * 1000))
                value.setText(percent(p))
            self.hint.setText(f"{NAMES[name]}   ·   {result['device']}   ·   Прогноз за {elapsed} мс")
        self.status.setText("Готово   ·   Вероятности отражают оценку модели для этого текста.")

    def closeEvent(self, event):
        if self.busy:
            self.status.setText("Дождитесь окончания обработки перед закрытием окна.")
            event.ignore()
            return
        self.thread.quit()
        self.thread.wait()
        super().closeEvent(event)
