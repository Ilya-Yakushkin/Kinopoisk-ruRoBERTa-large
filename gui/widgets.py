"""Общие элементы окон приложения."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHeaderView, QLabel,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from src.definitions import NAMES

COLORS = ("#cf4360", "#6553cc", "#098568")


def label(text="", name="", wrap=False):
    item = QLabel(text)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setObjectName(name)
    item.setWordWrap(wrap)
    return item


def button(text, callback, primary=False):
    item = QPushButton(text)
    item.setCursor(Qt.CursorShape.PointingHandCursor)
    if primary:
        item.setObjectName("primary")
    item.clicked.connect(callback)
    return item


def card():
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(22, 21, 22, 21)
    layout.setSpacing(14)
    return frame, layout


def table(headers):
    t = QTableWidget(len(NAMES), len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(42)
    t.setShowGrid(False)
    t.setAlternatingRowColors(True)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    for i, name in enumerate(NAMES.values()):
        set_row(t, i, [name] + ["—"] * (len(headers) - 1))
    return t


def set_row(t, row, values):
    for column, value in enumerate(values):
        item = QTableWidgetItem(str(value))
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter if column else
                              Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        t.setItem(row, column, item)


def percent(value):
    return f"{100 * value:.1f} %".replace(".", ",")
