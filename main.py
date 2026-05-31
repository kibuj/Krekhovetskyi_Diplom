import sys
import os

try:
    import torch
except Exception:
    pass

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPalette, QColor

from app_window import App
from config import BG, FG, CARD, ACCENT


def main():
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
    os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "0")

    QApplication.setAttribute(Qt.AA_DisableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseSoftwareOpenGL'):
        QApplication.setAttribute(Qt.AA_UseSoftwareOpenGL, True)
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts, False)

    app = QApplication(sys.argv)

    app.setStyle("Fusion")

    pal = QPalette()
    theme_colors = [
        (QPalette.Window, BG),
        (QPalette.WindowText, FG),
        (QPalette.Base, CARD),
        (QPalette.Text, FG),
        (QPalette.Button, CARD),
        (QPalette.ButtonText, FG),
        (QPalette.Highlight, ACCENT),
        (QPalette.HighlightedText, "#ffffff")
    ]

    for role, col in theme_colors:
        pal.setColor(role, QColor(col))

    app.setPalette(pal)

    window = App()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
