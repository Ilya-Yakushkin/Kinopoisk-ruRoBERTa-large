"""Проверка интерфейса с локальными весами и снимки настоящих окон без показа на экране."""

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication

from gui.window import Window
from src.definitions import NAMES


def run_prediction(window):
    results, errors = [], []
    loop = QEventLoop()
    on_error = window.worker.error.connect(errors.append)
    on_result = window.worker.result.connect(results.append)
    on_done = window.worker.done.connect(loop.quit)
    window.run_button.click()
    QTimer.singleShot(300_000, loop.quit)
    loop.exec()
    assert not errors, errors
    assert not window.busy and results, "Превышено время ожидания прогноза"
    for row in results:
        assert abs(sum(row["probs"]) - 1) < 1e-5 and row["elapsed"] > 0
    window.worker.result.disconnect(on_result)
    window.worker.error.disconnect(on_error)
    window.worker.done.disconnect(on_done)
    return results


def main():
    app = QApplication([])
    app.setStyle("Fusion")
    for face in ("segoeui.ttf", "segoeuib.ttf", "seguisb.ttf", "segoeuil.ttf"):
        path = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / face
        if path.exists():
            QFontDatabase.addApplicationFont(str(path))
    app.setStyleSheet((ROOT / "gui" / "styles.qss").read_text(encoding="utf-8"))
    window = Window()
    directory = ROOT / "reports" / "screenshots"
    directory.mkdir(exist_ok=True, parents=True)

    def capture(name):
        app.processEvents()
        assert window.grab().save(str(directory / f"{name}.png"))

    try:
        window.show()
        app.processEvents()
        assert window.ready == list(NAMES)
        assert not window.run_button.isEnabled()
        window.example.click()
        result = run_prediction(window)[0]
        assert result["name"] == window.models.currentData()
        capture("prediction")
        window.text.setPlainText("Интересный фильм. " * 300)
        assert run_prediction(window)[0]["tokens"] > 512
        assert "512" in window.length.text()
        window.text.setPlainText(window.examples[0])
        window.nav.setCurrentIndex(1)
        predictions = run_prediction(window)
        assert [p["name"] for p in predictions] == list(NAMES)
        assert all(abs(a-b) < .001 for a, b in zip(result["probs"], predictions[-1]["probs"]))
        capture("comparison")
        window.clear.click()
        assert not window.run_button.isEnabled()
        window.nav.setCurrentIndex(2)
        page = window.results
        assert len(page.metrics) == len(NAMES)
        capture("results")
        for i in (1, 2, 3, 4):
            page.choice.setCurrentIndex(i)
            app.processEvents()
            assert not page.image.isNull()
        page.choice.setCurrentIndex(5)
        for i in range(len(NAMES)):
            page.strategy.setCurrentIndex(i)
            for mode in (0, 1, 2, 3):
                page.filter.setCurrentIndex(mode)
                if page.errors.rowCount():
                    assert page.review.toPlainText() == page.texts[page.errors.item(0, 0).text()]
        assert page.explanation.isVisible()
        capture("errors")
        print("Проверены оба режима прогноза, метрики, графики и фильтры ошибок.")
    finally:
        window.close()


if __name__ == "__main__":
    main()
