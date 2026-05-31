import cv2
import numpy as np
from PyQt5.QtWidgets import QLabel
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt


class Viewer(QLabel):

    def __init__(self, text=""):
        super().__init__()
        self.setText(text)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "background:#2d2d30; border:1px dashed #3e3e42; "
            "border-radius:8px; color:#858585; font-size:11px;"
        )
        self._pix = None

    def set_cv(self, img):
        if img is None or not isinstance(img, np.ndarray):
            return


        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3 and img.shape[2] == 4:
            # BGRA -> BGR (прибираємо альфа-канал)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


        img = np.ascontiguousarray(img)
        h, w, ch = img.shape
        bytes_per_line = ch * w
        qi = QImage(img.data, w, h, bytes_per_line, QImage.Format_BGR888)

        self._pix = QPixmap.fromImage(qi.copy())

        self.setStyleSheet("background:transparent; border:none;")

        self._update_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self):
        if self._pix is not None and not self.size().isEmpty():
            scaled_pix = self._pix.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.setPixmap(scaled_pix)

    def clear(self):

        self._pix = None
        super().clear()