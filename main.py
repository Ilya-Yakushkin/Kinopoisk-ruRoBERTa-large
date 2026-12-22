"""Запуск локального приложения для анализа отзывов о фильмах."""

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from gui.window import Window


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Тональность отзывов")
    app.setStyle("Fusion")
    app.setStyleSheet((Path(__file__).parent / "gui" / "styles.qss").read_text(encoding="utf-8"))
    window = Window()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
