import os
import re
from pathlib import Path

# Load torch before PyQt5 on Windows. PyQt's bundled DLLs can otherwise make
# torch fail later when the monocular module imports c10.dll.
try:
    import torch  # noqa: F401
except Exception:
    pass

import cv2
import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import ACCENT, BG, BORDER, CARD, ERR, FG, MUTED, OK, PANEL, QSS, WARN
from monocular_worker import MonocularDepthWorker
from widgets import Viewer
from worker import Worker


PIPELINE_RESULT_MAP = {
    "source_view": ("vR1", "vR1 - Оригінал L"),
    "edges_view": ("vR1", "vR1 - Краї для WLS"),
    "base_disparity": ("vR2", "vR2 - Сира диспарантність"),
    "disparity_thermal": ("vR2", "vR2 - Теплова карта диспарантності"),
    "depth_colored": ("vR3", "vR3 - Глибина, colorized"),
    "depth_masked": ("vR3", "vR3 - Глибина з маскою ненадійних зон"),
    "segmentation": ("vR4", "vR4 - Сегментація сцени"),
    "reliability_heatmap": ("vR4", "vR4 - Теплова карта надійності"),
}


class DepthProbeViewer(Viewer):
    """Viewer with mouse hover probing for metric depth and segment distance."""

    probeMoved = pyqtSignal(object)

    def __init__(self, text=""):
        super().__init__(text)
        self.setMouseTracking(True)
        self._depth = None
        self._labels = None
        self._segment_medians = {}
        self._segment_spreads = {}
        self._component_map = None
        self._component_medians = {}
        self._component_spreads = {}

    def set_probe_data(self, depth=None, labels=None, image=None):
        if depth is not None:
            self._depth = depth
        if labels is not None:
            self._labels = labels
        if image is not None:
            self.set_cv(image)
        self._rebuild_segment_cache()

    def mouseMoveEvent(self, event):
        point = self._widget_to_image(event.pos())
        if point is None or self._depth is None:
            self.probeMoved.emit(None)
            return

        x, y = point
        depth_value, depth_spread, depth_stable = self._local_depth_stats(x, y)
        label = 0
        component = 0
        object_distance = 0.0
        object_spread = 0.0
        object_stable = False
        if self._labels is not None and self._labels.shape[:2] == self._depth.shape[:2]:
            label = int(self._labels[y, x])
            if self._component_map is not None:
                component = int(self._component_map[y, x])
            object_distance = float(
                self._component_medians.get(component, self._segment_medians.get(label, 0.0))
            )
            object_spread = float(
                self._component_spreads.get(component, self._segment_spreads.get(label, 0.0))
            )
            object_stable = object_distance > 0 and object_spread / max(object_distance, 1e-6) < 0.35

        self.probeMoved.emit(
            {
                "x": x,
                "y": y,
                "depth": depth_value,
                "depth_spread": depth_spread,
                "depth_stable": depth_stable,
                "label": label,
                "component": component,
                "object_distance": object_distance,
                "object_spread": object_spread,
                "object_stable": object_stable,
                "valid": depth_value > 0 and np.isfinite(depth_value),
            }
        )

    def leaveEvent(self, event):
        self.probeMoved.emit(None)
        super().leaveEvent(event)

    def _widget_to_image(self, pos):
        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull() or self._depth is None:
            return None

        shown_w = pixmap.width()
        shown_h = pixmap.height()
        left = (self.width() - shown_w) // 2
        top = (self.height() - shown_h) // 2
        local_x = pos.x() - left
        local_y = pos.y() - top
        if local_x < 0 or local_y < 0 or local_x >= shown_w or local_y >= shown_h:
            return None

        img_h, img_w = self._depth.shape[:2]
        x = int(local_x * img_w / max(1, shown_w))
        y = int(local_y * img_h / max(1, shown_h))
        return min(max(x, 0), img_w - 1), min(max(y, 0), img_h - 1)

    def _rebuild_segment_cache(self):
        self._segment_medians = {}
        self._segment_spreads = {}
        self._component_medians = {}
        self._component_spreads = {}
        self._component_map = None
        if self._depth is None or self._labels is None:
            return
        if self._labels.shape[:2] != self._depth.shape[:2]:
            return

        # Worker already emits connected object labels. Keep probing O(1) in UI.
        self._component_map = self._labels

        for label in np.unique(self._labels):
            label = int(label)
            if label <= 0:
                continue
            mask = (self._labels == label) & (self._depth > 0) & np.isfinite(self._depth)
            if np.count_nonzero(mask) < 20:
                continue
            median, spread = self._robust_depth_summary(self._depth[mask])
            self._segment_medians[label] = median
            self._segment_spreads[label] = spread
            self._component_medians[label] = self._segment_medians[label]
            self._component_spreads[label] = self._segment_spreads[label]

    def _local_depth_stats(self, x, y, radius=12):
        if self._depth is None:
            return 0.0, 0.0, False
        h, w = self._depth.shape[:2]
        x1 = max(0, x - radius)
        x2 = min(w, x + radius + 1)
        y1 = max(0, y - radius)
        y2 = min(h, y + radius + 1)
        patch = self._depth[y1:y2, x1:x2]
        valid = patch[(patch > 0) & np.isfinite(patch)]
        min_valid = max(12, int(patch.size * 0.12))
        if valid.size < min_valid:
            return 0.0, 0.0, False

        median, spread = self._robust_depth_summary(valid)
        stable = median > 0 and spread / max(median, 1e-6) < 0.30
        return median, spread, stable

    def _robust_depth_summary(self, values):
        values = values[(values > 0) & np.isfinite(values)].astype(np.float32)
        if values.size == 0:
            return 0.0, 0.0

        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        if mad > 1e-6:
            keep = np.abs(values - median) <= 2.5 * 1.4826 * mad
            trimmed = values[keep]
            if trimmed.size >= max(8, values.size * 0.25):
                values = trimmed

        p25, p75 = np.percentile(values, [25, 75])
        return float(np.median(values)), float((p75 - p25) * 0.5)


class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Stereo Depth Map v3.0 - Pipeline")
        self.resize(1500, 900)
        self.setMinimumSize(1100, 680)
        self.setStyleSheet(QSS + self._pipeline_qss())

        self._L = None
        self._R = None
        self._worker = None
        self._mono_worker = None
        self._results = {}
        self._mono_image = None
        self._probe_show_thermal = False
        self._cloud_preview_mode = "cloud"
        self._cloud_last_depth = None
        self._cloud_last_color = None
        self._cloud_last_points = None
        self._cloud_last_colors = None
        self._cloud_last_meta = None
        self._last_params = {}
        self._path_L = None
        self._path_R = None
        self._calib_doffs = 0.0
        self._calib_cx = None
        self._calib_cy = None
        self._calibrated = False
        self._calib_warning_shown = False

        self._build()
        self._status("Завантажте L/R зображення або згенеруйте демо-пару")

    #  UI
    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_left_panel())
        root.addWidget(self._build_right_panel(), 1)
        self.setStatusBar(QStatusBar())

    def _build_left_panel(self):
        left = QWidget()
        left.setFixedWidth(430)
        left.setStyleSheet(f"background:{PANEL};")
        layout = QVBoxLayout(left)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("STEREO DEPTH PIPELINE")
        title.setObjectName("title")
        subtitle = QLabel("єдиний конвеєр генерації та аналізу глибини")
        subtitle.setObjectName("sub")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self._hr())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)

        holder = QWidget()
        chain = QVBoxLayout(holder)
        chain.setContentsMargins(0, 0, 0, 0)
        chain.setSpacing(10)

        self._build_stage1(chain)
        self._build_stage2(chain)
        self._build_stage3(chain)
        self._build_stage4(chain)
        self._build_stage5(chain)
        self._build_monocular_stage(chain)
        chain.addStretch()

        scroll.setWidget(holder)
        layout.addWidget(scroll, 1)

        self._btn = QPushButton("▶  ЗАПУСТИТИ КОНВЕЄР")
        self._btn.setObjectName("primary")
        self._btn.setMinimumHeight(42)
        self._btn.clicked.connect(self._run)
        self._btn.setEnabled(False)
        layout.addWidget(self._btn)

        self._prog = QProgressBar()
        self._prog.setValue(0)
        self._prog.setFixedHeight(5)
        layout.addWidget(self._prog)

        bottom = QHBoxLayout()
        self._btn_save = QPushButton("Зберегти")
        self._btn_save.setEnabled(False)
        self._btn_save.clicked.connect(self._save)
        self._btn_export_3d = QPushButton("Експорт 3D")
        self._btn_export_3d.setEnabled(False)
        self._btn_export_3d.clicked.connect(self._export_point_cloud)
        self._btn_reset = QPushButton("Скинути")
        self._btn_reset.clicked.connect(self._reset_results)
        self._btn_reset.setStyleSheet(
            f"QPushButton{{background:{CARD};border:1px solid {ERR};"
            f"border-radius:6px;padding:7px 12px;color:{ERR};font-weight:bold;}}"
            f"QPushButton:hover{{background:{ERR};color:white;}}"
        )
        bottom.addWidget(self._btn_save)
        bottom.addWidget(self._btn_export_3d)
        bottom.addWidget(self._btn_reset)
        layout.addLayout(bottom)
        return left

    def _build_right_panel(self):
        right = QWidget()
        right.setStyleSheet(f"background:{BG};")
        layout = QVBoxLayout(right)
        layout.setContentsMargins(10, 10, 10, 10)

        self._tabs = QTabWidget()
        layout.addWidget(self._tabs)

        tab_in = QWidget()
        tab_in_layout = QVBoxLayout(tab_in)
        tab_in_layout.setContentsMargins(0, 0, 0, 0)
        tab_in_layout.setSpacing(8)

        input_mode_row = QHBoxLayout()
        input_mode_label = QLabel("Режим перегляду вхідних кадрів:")
        input_mode_label.setStyleSheet(f"color:{MUTED};font-size:11px;")
        self._input_mode = QComboBox()
        self._input_mode.addItems(["Пара", "Лівий кадр", "Правий кадр"])
        self._input_mode.currentIndexChanged.connect(self._update_input_view_mode)
        input_mode_row.addWidget(input_mode_label)
        input_mode_row.addWidget(self._input_mode)
        input_mode_row.addStretch(1)

        in_layout = QHBoxLayout()
        in_layout.setSpacing(8)
        self._vL = Viewer("Ліве зображення\n(не завантажено)")
        self._vR = Viewer("Праве зображення\n(не завантажено)")
        in_layout.addWidget(self._vL)
        in_layout.addWidget(self._vR)
        tab_in_layout.addLayout(input_mode_row)
        tab_in_layout.addLayout(in_layout, 1)
        self._tabs.addTab(tab_in, "  Вхід  ")

        tab_res = QWidget()
        tab_res_layout = QVBoxLayout(tab_res)
        tab_res_layout.setContentsMargins(0, 0, 0, 0)

        res_scroll = QScrollArea()
        res_scroll.setWidgetResizable(True)
        res_scroll.setFrameShape(QFrame.NoFrame)
        res_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        res_scroll.setStyleSheet(f"QScrollArea{{background:{BG};border:none;}}")
        res_content = QWidget()
        res_layout = QVBoxLayout(res_content)
        res_layout.setContentsMargins(10, 10, 10, 10)
        res_layout.setSpacing(10)
        grid = QGridLayout()
        grid.setSpacing(8)

        self._vR1 = Viewer("vR1\nОригінал L / краї")
        self._vR2 = Viewer("vR2\nСира диспарантність")
        self._vR3 = Viewer("vR3\nВідфільтрована глибина")
        self._vR4 = Viewer("vR4\nСегментація / надійність")
        for viewer in (self._vR1, self._vR2, self._vR3, self._vR4):
            viewer.setMinimumHeight(260)

        self._lbl_vR1 = QLabel("vR1 - Оригінал L / краї")
        self._lbl_vR2 = QLabel("vR2 - Сира диспарантність")
        self._lbl_vR3 = QLabel("vR3 - Відфільтрована карта глибини")
        self._lbl_vR4 = QLabel("vR4 - Сегментація або надійність")

        cells = [
            (self._lbl_vR1, self._vR1, 0, 0),
            (self._lbl_vR2, self._vR2, 0, 1),
            (self._lbl_vR3, self._vR3, 1, 0),
            (self._lbl_vR4, self._vR4, 1, 1),
        ]
        for label, viewer, row, col in cells:
            wrap = QWidget()
            wrap_layout = QVBoxLayout(wrap)
            wrap_layout.setContentsMargins(0, 0, 0, 0)
            wrap_layout.setSpacing(3)
            label.setStyleSheet(
                f"color:{MUTED};font-size:10px;letter-spacing:1px;padding-left:4px;"
            )
            wrap_layout.addWidget(label)
            wrap_layout.addWidget(viewer, 1)
            grid.addWidget(wrap, row, col)

        res_layout.addLayout(grid)

        report_box = QFrame()
        report_box.setStyleSheet(f"background:{BG};border-top:1px solid {BORDER};")
        report_layout = QVBoxLayout(report_box)
        report_layout.setContentsMargins(0, 8, 0, 0)
        report_layout.setSpacing(6)

        self._lbl_report1 = QLabel("Поточний метод")
        self._lbl_report1.setStyleSheet(f"color:{ACCENT};font-size:11px;font-weight:bold;")
        self._vReport1 = Viewer("Поточний метод")
        self._vReport1.setMinimumHeight(250)
        self._lbl_report2 = QLabel("Вплив штрафу P2")
        self._lbl_report2.setStyleSheet(f"color:{ACCENT};font-size:11px;font-weight:bold;")
        self._vReport2 = Viewer("Вплив штрафу P2")
        self._vReport2.setMinimumHeight(250)

        report_layout.addWidget(self._lbl_report1)
        report_layout.addWidget(self._vReport1)
        report_layout.addWidget(self._lbl_report2)
        report_layout.addWidget(self._vReport2)
        res_layout.addWidget(report_box)
        res_layout.addStretch(1)
        res_scroll.setWidget(res_content)
        tab_res_layout.addWidget(res_scroll)

        # Метрики лишаються як внутрішні QLabel для сумісності з існуючими
        # update-методами, але більше не додаються в інтерфейс.
        self._st_min = self._stat("Min", "-")
        self._st_max = self._stat("Max", "-")
        self._st_mean = self._stat("Середня", "-")
        self._st_cnt = self._stat("Валідних", "-")
        for stat in (self._st_min, self._st_max, self._st_mean, self._st_cnt):
            stat.setVisible(False)
        self._tabs.addTab(tab_res, "  Результат  ")

        tab_probe = QWidget()
        probe_layout = QHBoxLayout(tab_probe)
        probe_layout.setSpacing(10)
        self._vProbe = DepthProbeViewer("Наведіть курсор після запуску конвеєра")
        self._vProbe.probeMoved.connect(self._on_probe_moved)
        probe_layout.addWidget(self._vProbe, 1)

        probe_panel = QFrame()
        probe_panel.setStyleSheet(f"background:{CARD};border:1px solid {BORDER};border-radius:7px;")
        probe_panel.setFixedWidth(290)
        probe_info = QVBoxLayout(probe_panel)
        probe_info.setContentsMargins(12, 12, 12, 12)
        probe_info.setSpacing(8)

        probe_title = QLabel("Вимірювання під курсором")
        probe_title.setStyleSheet(f"color:{ACCENT};font-weight:bold;font-size:13px;border:none;")
        self._probe_view_btn = QPushButton("Показати heatmap диспарантності")
        self._probe_view_btn.setCheckable(True)
        self._probe_view_btn.clicked.connect(self._on_probe_view_toggle)
        self._probe_mode = QLabel("Режим: стартове фото")
        self._probe_mode.setWordWrap(True)
        self._probe_xy = QLabel("Піксель: -")
        self._probe_depth = QLabel("Глибина точки: -")
        self._probe_object = QLabel("Об'єкт: -")
        self._probe_object_depth = QLabel("Відстань до об'єкта: -")
        self._probe_hint = QLabel("Наведіть мишкою на карту: показується Z у точці та медіана сегмента.")
        self._probe_hint.setWordWrap(True)
        for label in (
            self._probe_xy,
            self._probe_depth,
            self._probe_object,
            self._probe_object_depth,
            self._probe_mode,
            self._probe_hint,
        ):
            label.setStyleSheet(f"color:{FG};font-size:12px;border:none;")
        self._probe_mode.setStyleSheet(f"color:{WARN};font-size:11px;border:none;")
        self._probe_hint.setStyleSheet(f"color:{MUTED};font-size:11px;border:none;")

        probe_info.addWidget(probe_title)
        probe_info.addWidget(self._probe_view_btn)
        probe_info.addWidget(self._probe_mode)
        probe_info.addWidget(self._hr())
        probe_info.addWidget(self._probe_xy)
        probe_info.addWidget(self._probe_depth)
        probe_info.addWidget(self._probe_object)
        probe_info.addWidget(self._probe_object_depth)
        probe_info.addStretch()
        probe_info.addWidget(self._probe_hint)
        probe_layout.addWidget(probe_panel)
        self._tabs.addTab(tab_probe, "  Відстань  ")

        self._tab_mono = QWidget()
        mono_layout = QVBoxLayout(self._tab_mono)
        mono_layout.setContentsMargins(8, 8, 8, 8)
        mono_layout.setSpacing(8)

        mono_grid = QHBoxLayout()
        mono_grid.setSpacing(8)
        mono_left = QWidget()
        mono_left_layout = QVBoxLayout(mono_left)
        mono_left_layout.setContentsMargins(0, 0, 0, 0)
        self._lbl_mono_input = QLabel("Монокулярний вхід")
        self._lbl_mono_input.setStyleSheet(f"color:{ACCENT};font-size:11px;font-weight:bold;")
        self._vMonoInput = Viewer("Вхідне зображення")
        self._vMonoInput.setMinimumHeight(420)
        mono_left_layout.addWidget(self._lbl_mono_input)
        mono_left_layout.addWidget(self._vMonoInput, 1)

        mono_right = QWidget()
        mono_right_layout = QVBoxLayout(mono_right)
        mono_right_layout.setContentsMargins(0, 0, 0, 0)
        self._lbl_mono_depth = QLabel("Відносна карта глибини")
        self._lbl_mono_depth.setStyleSheet(f"color:{ACCENT};font-size:11px;font-weight:bold;")
        self._vMonoDepth = Viewer("Карта глибини MiDaS / Depth Anything")
        self._vMonoDepth.setMinimumHeight(420)
        mono_right_layout.addWidget(self._lbl_mono_depth)
        mono_right_layout.addWidget(self._vMonoDepth, 1)

        mono_grid.addWidget(mono_left)
        mono_grid.addWidget(mono_right)
        mono_layout.addLayout(mono_grid, 1)

        self._mono_stats = QLabel("Модель: - | Час: - | FPS: - | Тип: відносна глибина")
        self._mono_stats.setStyleSheet(f"color:{WARN};font-size:12px;")
        mono_layout.addWidget(self._mono_stats)
        self._tabs.addTab(self._tab_mono, "  Монокулярна  ")

        self._tab_cloud = QWidget()
        cloud_layout = QVBoxLayout(self._tab_cloud)
        cloud_layout.setContentsMargins(0, 0, 0, 0)
        cloud_layout.setSpacing(8)
        self._lbl_cloud = QLabel("Технічний режим: щільна 3D-хмара точок")
        self._lbl_cloud.setStyleSheet(f"color:{ACCENT};font-size:11px;font-weight:bold;")
        self._vCloud = Viewer("3D-хмара точок\nнатисніть «Експорт 3D» після розрахунку глибини")
        self._vCloud.setFixedSize(1000, 1500)
        self._cloud_scroll = QScrollArea()
        self._cloud_scroll.setWidgetResizable(False)
        self._cloud_scroll.setFrameShape(QFrame.NoFrame)
        self._cloud_scroll.setWidget(self._vCloud)
        self._cloud_info = QLabel("PLY-файл міститиме точки X Y Z R G B. Preview показує щільну проєкцію 3D-хмари.")
        self._cloud_info.setWordWrap(True)
        self._cloud_info.setStyleSheet(f"color:{MUTED};font-size:11px;")
        cloud_layout.addWidget(self._lbl_cloud)
        cloud_layout.addWidget(self._cloud_scroll, 1)
        cloud_layout.addWidget(self._cloud_info)
        self._tabs.addTab(self._tab_cloud, "  3D  ")
        return right

    def _build_stage1(self, parent):
        group, layout = self._stage_group("Етап 1. Вхідні дані та передобробка")

        self._lL = QLabel("Ліве: не завантажено")
        self._lR = QLabel("Праве: не завантажено")
        for label in (self._lL, self._lR):
            label.setStyleSheet(f"color:{MUTED};font-size:11px;")

        btn_l = QPushButton("Відкрити ліве")
        btn_l.clicked.connect(lambda: self._open("L"))
        btn_r = QPushButton("Відкрити праве")
        btn_r.clicked.connect(lambda: self._open("R"))
        btn_demo = QPushButton("Демо-пара")
        btn_demo.clicked.connect(self._demo)

        row = QHBoxLayout()
        row.addWidget(btn_l)
        row.addWidget(btn_r)
        row.addWidget(btn_demo)
        layout.addWidget(self._lL)
        layout.addWidget(self._lR)
        layout.addLayout(row)
        layout.addWidget(self._hr())

        self._s_clahe = self._chk(layout, "CLAHE для локального контрасту", True)
        self._s_clahe_cl = self._sld(layout, "Clip limit", 5, 80, 20, scale=0.1, fmt=".1f")
        self._s_clahe_t = self._sld(layout, "Tile size", 4, 32, 8)
        self._s_bil = self._chk(layout, "Білатеральний фільтр", True)
        self._s_bil_d = self._sld(layout, "d", 3, 21, 9, step=2)
        self._s_bil_c = self._sld(layout, "sigma color", 10, 150, 75)
        self._s_bil_s = self._sld(layout, "sigma space", 10, 150, 75)
        parent.addWidget(group)

    def _build_stage2(self, parent):
        group, layout = self._stage_group("Етап 2. Базове стереоспівставлення")
        self._s_method = self._cmb(layout, "Метод:", ["SGBM", "BM"])
        self._s_nd = self._sld(layout, "Disparities x16", 1, 32, 8)
        self._s_bs = self._sld(layout, "Block size x2+1", 1, 15, 3)
        self._s_uniq = self._sld(layout, "Uniqueness", 0, 30, 10)
        self._s_sw = self._sld(layout, "Speckle window", 0, 200, 100)
        self._s_sr = self._sld(layout, "Speckle range", 1, 64, 32)
        self._s_p1 = self._sld(layout, "P1 scale", 1, 32, 8)
        self._s_p2 = self._sld(layout, "P2 scale", 4, 96, 32)
        self._s_report_panels = self._chk(layout, "Звітні панелі BM/SGBM + P2", True)
        layout.addWidget(self._hr())
        self._s_focal = self._sld(layout, "Фокус f", 100, 8000, 700)
        self._s_base = self._sld(layout, "База, мм", 10, 500, 100)
        self._s_maxd = self._sld(layout, "Max depth, м", 1, 50, 10)
        self._s_cmap = self._cmb(layout, "Colormap:", ["THERMAL", "TURBO", "JET", "PLASMA", "INFERNO", "HOT"])
        parent.addWidget(group)

    def _build_stage3(self, parent):
        self._stage3_group, layout = self._stage_group(
            "Етап 3. Контурна корекція та постобробка", checkable=True, checked=True
        )
        self._e_detector = self._cmb(layout, "Детектор меж:", ["Canny", "Sobel"])
        self._c_gauss_k = self._sld(layout, "Gauss kernel", 1, 9, 3, step=2)
        self._c_gauss_s = self._sld(layout, "Gauss sigma x0.1", 1, 50, 10, scale=0.1, fmt=".1f")
        self._c_tl = self._sld(layout, "Canny low", 1, 200, 50)
        self._c_th = self._sld(layout, "Canny high", 1, 500, 150)
        self._sob_k = self._cmb(layout, "Sobel kernel:", ["1", "3", "5", "7"], default=1)
        layout.addWidget(self._hr())
        self._s_wls = self._chk(layout, "WLS edge-aware фільтр", True)
        self._s_wls_l = self._sld(layout, "WLS lambda x100", 10, 200, 80)
        self._s_wls_s = self._sld(layout, "WLS sigma x0.1", 5, 30, 15, scale=0.1, fmt=".1f")
        self._s_median = self._chk(layout, "Медіанний фільтр після WLS", True)
        self._s_med_k = self._sld(layout, "Median k", 1, 11, 3, step=2)
        parent.addWidget(self._stage3_group)

    def _build_stage4(self, parent):
        self._stage4_group, layout = self._stage_group(
            "Етап 4. Аналіз та сегментація сцени", checkable=True, checked=True
        )
        self._seg_method = self._cmb(layout, "Метод сегментації:", ["K-means RGBD", "Watershed RGBD"])
        self._km_k = self._sld(layout, "K кластерів", 2, 64, 16)
        self._km_iter = self._sld(layout, "Max ітерацій", 10, 300, 100)
        self._km_eps = self._sld(layout, "Eps x0.01", 1, 100, 10, scale=0.01, fmt=".2f")
        self._km_att = self._sld(layout, "Attempts", 1, 10, 3)
        self._ws_dt = self._sld(layout, "Watershed dist x0.01", 1, 99, 35, scale=0.01, fmt=".2f")
        parent.addWidget(self._stage4_group)

    def _build_stage5(self, parent):
        self._stage5_group, layout = self._stage_group(
            "Етап 5. Надійність та текстура", checkable=True, checked=True
        )
        self._rel_fft = self._chk(layout, "FFT: пошук безтекстурних зон", True)
        self._rel_harris = self._chk(layout, "Harris corners: підтвердження текстури", True)
        self._rel_win = self._sld(layout, "Вікно текстури", 3, 31, 15, step=2)
        self._rel_thr = self._sld(layout, "Поріг сліпих зон", 1, 100, 22)
        self._h_block = self._sld(layout, "Harris block", 2, 9, 3)
        self._h_k = self._sld(layout, "Harris k x0.01", 1, 10, 4, scale=0.01, fmt=".2f")
        parent.addWidget(self._stage5_group)

    def _build_monocular_stage(self, parent):
        group, layout = self._stage_group("Експеримент: монокулярна глибина")
        self._mono_model = self._cmb(layout, "Модель:", ["MiDaS Small", "Depth Anything V2 Small"])
        self._mono_source = self._cmb(layout, "Джерело кадру:", ["Лівий кадр", "Окреме зображення"])
        self._mono_size = self._cmb(layout, "Inference size:", ["256", "384", "512"], default=1)

        self._mono_file_label = QLabel("Окреме зображення: не вибрано")
        self._mono_file_label.setStyleSheet(f"color:{MUTED};font-size:11px;")
        layout.addWidget(self._mono_file_label)

        btn_open = QPushButton("Відкрити mono-зображення")
        btn_open.clicked.connect(self._open_mono_image)
        layout.addWidget(btn_open)

        self._mono_run_btn = QPushButton("▶  Запустити монокулярну оцінку")
        self._mono_run_btn.clicked.connect(self._run_monocular)
        layout.addWidget(self._mono_run_btn)

        self._mono_info = QLabel("Результат нейромережі є відносною глибиною, не метрами.")
        self._mono_info.setWordWrap(True)
        self._mono_info.setStyleSheet(f"color:{WARN};font-size:11px;")
        layout.addWidget(self._mono_info)
        parent.addWidget(group)

    # --------------------------------------------------------------- helpers ----
    def _pipeline_qss(self):
        return f"""
        QScrollArea {{
            background: {PANEL};
            border: none;
        }}
        QGroupBox#stage {{
            background: {CARD};
            border: 1px solid {BORDER};
            border-radius: 7px;
            margin-top: 16px;
            padding-top: 16px;
        }}
        QGroupBox#stage::title {{
            color: {ACCENT};
            background: {CARD};
            padding: 0 6px;
        }}
        QGroupBox#stage:unchecked {{
            color: {MUTED};
        }}
        """

    def _stage_group(self, title, checkable=False, checked=True):
        group = QGroupBox(title)
        group.setObjectName("stage")
        group.setCheckable(checkable)
        group.setChecked(checked)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        return group, layout

    def _hr(self):
        frame = QFrame()
        frame.setObjectName("hr")
        frame.setFrameShape(QFrame.HLine)
        return frame

    def _stat(self, title, value):
        frame = QFrame()
        frame.setStyleSheet(f"background:{CARD};border:1px solid {BORDER};border-radius:6px;padding:5px;")
        layout = QVBoxLayout(frame)
        layout.setSpacing(1)
        label = QLabel(title)
        label.setStyleSheet(f"color:{MUTED};font-size:10px;border:none;")
        val = QLabel(value)
        val.setStyleSheet(f"color:{ACCENT};font-weight:bold;font-size:13px;border:none;")
        layout.addWidget(label)
        layout.addWidget(val)
        frame._title = label
        frame._val = val
        return frame

    def _sld(self, layout, label, vmin, vmax, default, step=1, scale=1.0, fmt="d"):
        box = QVBoxLayout()
        box.setSpacing(2)

        row = QHBoxLayout()
        text = QLabel(label)
        text.setStyleSheet(f"color:{MUTED};font-size:11px;")
        text.setMinimumWidth(120)

        slider = QSlider(Qt.Horizontal)
        slider.setRange(vmin, vmax)
        slider.setValue(default)
        slider.setSingleStep(step)

        def format_value(value):
            real = value * scale if scale != 1.0 else value
            return f"{real:{fmt}}" if fmt != "d" else str(real)

        val = QLabel(format_value(default))
        val.setObjectName("val")
        val.setMinimumWidth(54)
        val.setAlignment(Qt.AlignRight)
        val.setStyleSheet(f"color:{ACCENT};font-weight:bold;font-size:11px;")
        slider.valueChanged.connect(lambda value: val.setText(format_value(value)))

        row.addWidget(text)
        row.addStretch(1)
        row.addWidget(val)
        box.addLayout(row)
        box.addWidget(slider)
        layout.addLayout(box)
        return slider

    def _chk(self, layout, label, checked=True):
        check = QCheckBox(label)
        check.setChecked(checked)
        layout.addWidget(check)
        return check

    def _cmb(self, layout, label, items, default=0):
        layout.addWidget(QLabel(label))
        combo = QComboBox()
        combo.addItems(items)
        combo.setCurrentIndex(default)
        layout.addWidget(combo)
        return combo

    # ------------------------------------------------------------- app logic ----
    def _open(self, side):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Відкрити зображення",
            "",
            "Зображення (*.png *.jpg *.jpeg *.bmp *.tiff)",
        )
        if not path:
            return

        img = self._read_image(path)
        if img is None:
            QMessageBox.warning(self, "Помилка", f"Не вдалося відкрити:\n{path}")
            return

        original_h, original_w = img.shape[:2]
        img = self._fit_processing_frame(img)
        scaled = img.shape[:2] != (original_h, original_w)

        name = os.path.basename(path)
        self._calib_warning_shown = False
        if side == "L":
            self._L = img
            self._path_L = path
            self._lL.setText(f"Ліве: {name}")
            self._lL.setStyleSheet(f"color:{OK};font-size:11px;")
            self._vL.set_cv(img)
        else:
            self._R = img
            self._path_R = path
            self._lR.setText(f"Праве: {name}")
            self._lR.setStyleSheet(f"color:{OK};font-size:11px;")
            self._vR.set_cv(img)
        self._try_apply_stereo_calibration()
        if scaled:
            self._status(
                f"{name}: кадр зменшено з {original_w}x{original_h} до {img.shape[1]}x{img.shape[0]} для швидкої обробки",
                WARN,
            )
        self._check_ready()
        self._update_input_view_mode()

    def _open_mono_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Відкрити зображення для монокулярної оцінки",
            "",
            "Зображення (*.png *.jpg *.jpeg *.bmp *.tiff)",
        )
        if not path:
            return

        img = self._read_image(path)
        if img is None:
            QMessageBox.warning(self, "Помилка", f"Не вдалося відкрити:\n{path}")
            return

        original_h, original_w = img.shape[:2]
        img = self._fit_processing_frame(img)
        self._mono_image = img
        self._mono_file_label.setText(f"Окреме зображення: {os.path.basename(path)}")
        self._mono_file_label.setStyleSheet(f"color:{OK};font-size:11px;")
        self._vMonoInput.set_cv(img)
        self._tabs.setCurrentWidget(self._tab_mono)
        if img.shape[:2] != (original_h, original_w):
            self._status(
                f"Mono: кадр зменшено з {original_w}x{original_h} до {img.shape[1]}x{img.shape[0]}",
                WARN,
            )

    def _demo(self):
        h, w = 480, 640
        left = np.zeros((h, w, 3), np.uint8)
        left[:] = (30, 30, 40)
        cv2.rectangle(left, (50, 100), (200, 350), (80, 120, 200), -1)
        cv2.rectangle(left, (250, 150), (450, 380), (200, 80, 80), -1)
        cv2.rectangle(left, (500, 80), (620, 280), (80, 180, 80), -1)
        cv2.circle(left, (320, 240), 80, (200, 200, 60), -1)
        left = cv2.GaussianBlur(left, (3, 3), 0)
        left = cv2.add(left, np.random.randint(0, 15, left.shape, np.uint8))

        right = np.zeros_like(left)
        right[:] = (30, 30, 40)
        cv2.rectangle(right, (42, 100), (192, 350), (80, 120, 200), -1)
        cv2.rectangle(right, (230, 150), (430, 380), (200, 80, 80), -1)
        cv2.rectangle(right, (460, 80), (580, 280), (80, 180, 80), -1)
        cv2.circle(right, (300, 240), 80, (200, 200, 60), -1)
        right = cv2.add(right, np.random.randint(0, 15, right.shape, np.uint8))

        self._L = left
        self._R = right
        self._path_L = None
        self._path_R = None
        self._calib_doffs = 0.0
        self._calib_cx = None
        self._calib_cy = None
        self._calibrated = False
        self._calib_warning_shown = False
        self._lL.setText("Ліве: [демо]")
        self._lR.setText("Праве: [демо]")
        self._lL.setStyleSheet(f"color:{WARN};font-size:11px;")
        self._lR.setStyleSheet(f"color:{WARN};font-size:11px;")
        self._vL.set_cv(left)
        self._vR.set_cv(right)
        self._check_ready()
        self._update_input_view_mode()
        self._status("Демо-пара згенерована", WARN)

    def _check_ready(self):
        self._btn.setEnabled(self._L is not None and self._R is not None)

    def _read_image(self, path):
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def _fit_processing_frame(self, img, max_width=1920, max_height=1080):
        h, w = img.shape[:2]
        scale = min(1.0, max_width / max(1, w), max_height / max(1, h))
        if scale >= 1.0:
            return img
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    def _try_apply_stereo_calibration(self):
        calib = None
        calib_path = None
        for source in (self._path_L, self._path_R):
            if not source:
                continue
            candidate = Path(source).with_name("calib.txt")
            if candidate.exists():
                calib = self._read_middlebury_calibration(candidate)
                calib_path = candidate
                break

        if not calib:
            self._calib_doffs = 0.0
            self._calib_cx = None
            self._calib_cy = None
            self._calibrated = False
            return

        image = self._L if isinstance(self._L, np.ndarray) else self._R
        if not isinstance(image, np.ndarray):
            return

        img_h, img_w = image.shape[:2]
        calib_w = float(calib.get("width") or img_w)
        calib_h = float(calib.get("height") or img_h)
        scale_x = img_w / calib_w if calib_w > 0 else 1.0
        scale_y = img_h / calib_h if calib_h > 0 else scale_x

        focal = float(calib["focal"]) * scale_x
        baseline_mm = float(calib["baseline"])
        self._calib_doffs = float(calib.get("doffs", 0.0)) * scale_x
        self._calib_cx = float(calib.get("cx", (calib_w - 1) * 0.5)) * scale_x
        self._calib_cy = float(calib.get("cy", (calib_h - 1) * 0.5)) * scale_y
        self._calibrated = True

        self._set_slider_value(self._s_focal, focal)
        self._set_slider_value(self._s_base, baseline_mm)
        if calib.get("ndisp"):
            self._set_slider_value(self._s_nd, np.ceil(float(calib["ndisp"]) * scale_x / 16.0))

        self._status(
            f"Калібрування з {calib_path.name}: f={focal:.1f}px, B={baseline_mm:.1f}мм, doffs={self._calib_doffs:.1f}px",
            OK,
        )

    def _read_middlebury_calibration(self, path):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return None
        if not text.strip():
            return None

        cam0 = re.search(r"cam0=\[\s*([-+0-9.eE]+)\s+[-+0-9.eE]+\s+([-+0-9.eE]+);\s*[-+0-9.eE]+\s+([-+0-9.eE]+)\s+([-+0-9.eE]+);", text)
        baseline = re.search(r"^baseline=([-+0-9.eE]+)", text, re.MULTILINE)
        if not cam0 or not baseline:
            return None

        def number(name, default=None):
            match = re.search(rf"^{name}=([-+0-9.eE]+)", text, re.MULTILINE)
            return float(match.group(1)) if match else default

        return {
            "focal": float(cam0.group(1)),
            "cx": float(cam0.group(2)),
            "fy": float(cam0.group(3)),
            "cy": float(cam0.group(4)),
            "baseline": float(baseline.group(1)),
            "doffs": number("doffs", 0.0),
            "width": number("width"),
            "height": number("height"),
            "ndisp": number("ndisp"),
        }

    def _set_slider_value(self, slider, value):
        value = int(round(float(value)))
        value = max(slider.minimum(), min(slider.maximum(), value))
        slider.setValue(value)

    def _update_input_view_mode(self):
        if not hasattr(self, "_input_mode"):
            return
        mode = self._input_mode.currentText()
        self._vL.setVisible(mode != "Правий кадр")
        self._vR.setVisible(mode != "Лівий кадр")

    def _collect_params(self):
        value = lambda slider: slider.value()
        return {
            "clahe": self._s_clahe.isChecked(),
            "clahe_clip": value(self._s_clahe_cl) * 0.1,
            "clahe_tile": value(self._s_clahe_t),
            "bilateral": self._s_bil.isChecked(),
            "bil_d": value(self._s_bil_d) | 1,
            "bil_c": value(self._s_bil_c),
            "bil_s": value(self._s_bil_s),
            "method": self._s_method.currentText(),
            "num_disp": value(self._s_nd) * 16,
            "block_size": value(self._s_bs) * 2 + 1,
            "uniq": value(self._s_uniq),
            "speck_w": value(self._s_sw),
            "speck_r": value(self._s_sr),
            "p1_scale": value(self._s_p1),
            "p2_scale": value(self._s_p2),
            "report_panels": self._s_report_panels.isChecked(),
            "focal": float(value(self._s_focal)),
            "base": value(self._s_base) / 1000.0,
            "doffs": float(self._calib_doffs),
            "principal_x": self._calib_cx,
            "principal_y": self._calib_cy,
            "calibrated": bool(self._calibrated),
            "max_depth": float(value(self._s_maxd)),
            "colormap": self._s_cmap.currentText(),
            "stage3": self._stage3_group.isChecked(),
            "edge_detector": self._e_detector.currentText(),
            "gauss_k": value(self._c_gauss_k) | 1,
            "gauss_s": value(self._c_gauss_s) * 0.1,
            "canny_low": value(self._c_tl),
            "canny_high": value(self._c_th),
            "sobel_ksize": int(self._sob_k.currentText()),
            "wls": self._s_wls.isChecked(),
            "wls_l": value(self._s_wls_l) * 100,
            "wls_s": value(self._s_wls_s) * 0.1,
            "median": self._s_median.isChecked(),
            "med_k": value(self._s_med_k) | 1,
            "stage4": self._stage4_group.isChecked(),
            "seg_method": self._seg_method.currentText(),
            "k_clusters": value(self._km_k),
            "max_iter": value(self._km_iter),
            "eps": value(self._km_eps) * 0.01,
            "attempts": value(self._km_att),
            "dist_thr": value(self._ws_dt) * 0.01,
            "stage5": self._stage5_group.isChecked(),
            "rel_fft": self._rel_fft.isChecked(),
            "rel_harris": self._rel_harris.isChecked(),
            "texture_win": value(self._rel_win) | 1,
            "blind_thr": value(self._rel_thr),
            "harris_block": value(self._h_block),
            "harris_k": value(self._h_k) * 0.01,
        }

    def _collect_mono_params(self):
        return {
            "model": self._mono_model.currentText(),
            "infer_size": int(self._mono_size.currentText()),
        }

    def _run_monocular(self):
        if self._mono_worker and self._mono_worker.isRunning():
            return

        source = self._mono_source.currentText()
        image = self._mono_image if "Окрем" in source or "РћРєСЂ" in source else self._L
        if image is None:
            QMessageBox.information(
                self,
                "Немає зображення",
                "Завантажте лівий кадр або виберіть окреме зображення для монокулярної оцінки.",
            )
            return

        self._mono_run_btn.setEnabled(False)
        self._btn_save.setEnabled(False)
        self._prog.setValue(0)
        self._tabs.setCurrentWidget(self._tab_mono)
        self._mono_stats.setText("Модель завантажується/виконується... Тип результату: відносна глибина.")
        self._status("Запуск монокулярної оцінки...", ACCENT)

        self._mono_worker = MonocularDepthWorker(image, self._collect_mono_params())
        self._mono_worker.progress.connect(lambda p, m: (self._prog.setValue(p), self._status(m)))
        self._mono_worker.result.connect(self._on_mono_result)
        self._mono_worker.done.connect(self._on_mono_done)
        self._mono_worker.error.connect(self._on_mono_error)
        self._mono_worker.start()

    def _run(self):
        if self._worker and self._worker.isRunning():
            return
        if self._L is None or self._R is None:
            QMessageBox.information(self, "Немає даних", "Для конвеєра потрібні ліве і праве зображення.")
            return
        if not self._calibrated and not self._calib_warning_shown:
            QMessageBox.warning(
                self,
                "Немає калібрування",
                "Для цієї стереопари не знайдено заповнений calib.txt.\n\n"
                "Карта диспарантності буде побудована, але метрична відстань є орієнтовною, "
                "бо для точного розрахунку Z потрібні реальні параметри камери: фокус f, база B та doffs.\n\n"
                "Для точних метрів використовуйте стереопари з calib.txt або задайте параметри вручну.",
            )
            self._calib_warning_shown = True

        self._btn.setEnabled(False)
        self._btn_save.setEnabled(False)
        self._btn_export_3d.setEnabled(False)
        self._prog.setValue(0)
        self._results = {}
        self._reset_viewers_only()
        self._reset_stats()
        self._tabs.setCurrentIndex(1)
        self._status("Запуск конвеєра...", ACCENT)

        self._last_params = self._collect_params()
        self._worker = Worker("pipeline", self._L, self._R, self._last_params)
        self._worker.progress.connect(lambda p, m: (self._prog.setValue(p), self._status(m)))
        self._worker.result.connect(self._on_result)
        self._worker.done.connect(self._on_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_mono_result(self, key, value):
        self._results[key] = value
        if key == "mono_input" and isinstance(value, np.ndarray):
            self._vMonoInput.set_cv(value)
        elif key == "mono_depth_colored" and isinstance(value, np.ndarray):
            self._vMonoDepth.set_cv(value)
            self._lbl_mono_depth.setText("Відносна карта глибини (нейромережа)")
        elif key == "mono_stats" and isinstance(value, dict):
            self._mono_stats.setText(
                f"Модель: {value.get('model', '-')} | "
                f"Розмір: {value.get('infer_size', '-')} | "
                f"Час: {value.get('time_s', 0):.2f} с | "
                f"FPS: {value.get('fps', 0):.2f} | "
                "Тип: відносна глибина"
            )

    def _on_mono_done(self):
        self._mono_run_btn.setEnabled(True)
        self._btn_save.setEnabled("mono_depth_colored" in self._results)
        self._prog.setValue(100)
        self._status("Монокулярну оцінку виконано", OK)

    def _on_mono_error(self, msg):
        self._mono_run_btn.setEnabled(True)
        self._btn_save.setEnabled(bool(self._results))
        self._status("Помилка монокулярної оцінки", ERR)
        QMessageBox.critical(
            self,
            "Помилка монокулярної оцінки",
            msg[:1200]
            + "\n\nЯкщо це перший запуск, перевірте інтернет або локальний кеш ваг моделей.",
        )

    def _on_result(self, key, img):
        self._results[key] = img
        if not isinstance(img, np.ndarray):
            return

        mapping = PIPELINE_RESULT_MAP.get(key)
        if key == "reliability_heatmap" and "segmentation" in self._results:
            mapping = None
        if mapping:
            viewer_name, label = mapping
            viewer = getattr(self, "_" + viewer_name)
            viewer.set_cv(img)
            label_widget = getattr(self, "_lbl_" + viewer_name)
            label_widget.setText(label)
            label_widget.setStyleSheet(
                f"color:{ACCENT};font-size:10px;letter-spacing:1px;padding-left:4px;font-weight:bold;"
            )

        if key == "bm_sgbm_panel" and hasattr(self, "_vReport1"):
            self._vReport1.set_cv(img)
            method = self._s_method.currentText() if hasattr(self, "_s_method") else ""
            self._lbl_report1.setText(f"Поточний метод: {method}")
            if method == "BM" and hasattr(self, "_vReport2"):
                self._vReport2._pix = None
                self._vReport2.clear()
                self._vReport2.setText("Параметр P2 використовується тільки для SGBM")
                self._vReport2.setStyleSheet(
                    f"background:{CARD};border:1px dashed {BORDER};border-radius:8px;"
                    f"color:{MUTED};font-size:11px;"
                )
                self._lbl_report2.setText("P2 недоступний для BM")
        elif key == "p2_panel" and hasattr(self, "_vReport2"):
            self._vReport2.set_cv(img)
            self._lbl_report2.setText("Вплив штрафу P2")

        if key == "depth_raw":
            self._update_depth_stats(img)
        elif key == "reliability_mask":
            self._update_reliability_stats(img)

        if key in (
            "depth_raw",
            "depth_colored",
            "depth_masked",
            "disparity_thermal",
            "segmentation",
            "segment_labels",
        ):
            self._refresh_probe_view()

    def _on_probe_view_toggle(self, checked):
        self._probe_show_thermal = bool(checked)
        if checked:
            self._probe_view_btn.setText("Показати стартове фото")
            self._probe_mode.setText("Режим: heatmap диспарантності. Колір показує зсув пікселів, не метри.")
        else:
            self._probe_view_btn.setText("Показати heatmap диспарантності")
            self._probe_mode.setText("Режим: стартове фото")
        self._refresh_probe_view()

    def _refresh_probe_view(self):
        if not hasattr(self, "_vProbe"):
            return

        depth = self._results.get("depth_raw")
        if not isinstance(depth, np.ndarray):
            return

        labels = self._results.get("segment_labels")
        if not isinstance(labels, np.ndarray):
            labels = None

        image = None
        if self._probe_show_thermal:
            candidate = self._results.get("disparity_thermal")
            if isinstance(candidate, np.ndarray):
                image = candidate
        else:
            candidate = self._results.get("source_view")
            if isinstance(candidate, np.ndarray):
                image = candidate
            elif self._L is not None:
                image = self._L

        self._vProbe.set_probe_data(depth=depth, labels=labels, image=image)

    def _on_probe_moved(self, info):
        if info is None:
            self._probe_xy.setText("Піксель: -")
            self._probe_depth.setText("Глибина області: -")
            self._probe_object.setText("Об'єкт / область: -")
            self._probe_object_depth.setText("Відстань до об'єкта: -")
            return

        self._probe_xy.setText(f"Піксель: x={info['x']}, y={info['y']}")
        if info["valid"]:
            suffix = f" ± {self._fmt_distance(info['depth_spread'])}"
            if info["depth_stable"]:
                self._probe_depth.setText(f"Глибина області: {self._fmt_distance(info['depth'])}{suffix}")
            else:
                self._probe_depth.setText(
                    f"Глибина області: нестабільно ({self._fmt_distance(info['depth'])}{suffix})"
                )
        else:
            self._probe_depth.setText("Глибина області: немає достатньо валідної диспарантності")

        if info["label"] > 0:
            self._probe_object.setText(f"Об'єкт / область: #{info['label']}")
            if info["object_distance"] > 0:
                suffix = f" ± {self._fmt_distance(info['object_spread'])}"
                if info["object_stable"]:
                    self._probe_object_depth.setText(
                        f"Відстань до об'єкта: {self._fmt_distance(info['object_distance'])}{suffix}"
                    )
                else:
                    self._probe_object_depth.setText(
                        f"Відстань до об'єкта: нестабільно ({self._fmt_distance(info['object_distance'])}{suffix})"
                    )
            else:
                self._probe_object_depth.setText("Відстань до об'єкта: немає валідних пікселів")
        else:
            self._probe_object.setText("Об'єкт / область: -")
            self._probe_object_depth.setText("Відстань до об'єкта: -")

    def _fmt_distance(self, value):
        if value <= 0 or not np.isfinite(value):
            return "-"
        return f"{value * 100:.1f} см" if value < 1.0 else f"{value:.2f} м"

    def _on_done(self):
        self._btn.setEnabled(True)
        self._btn_save.setEnabled(bool(self._results))
        self._btn_export_3d.setEnabled(isinstance(self._results.get("depth_raw"), np.ndarray))
        self._prog.setValue(100)
        self._status("✓ Конвеєр виконано", OK)

    def _on_error(self, msg):
        self._btn.setEnabled(True)
        self._btn_save.setEnabled(bool(self._results))
        self._btn_export_3d.setEnabled(isinstance(self._results.get("depth_raw"), np.ndarray))
        self._status("Помилка конвеєра", ERR)
        QMessageBox.critical(self, "Помилка", msg[:900])

    def _reset_results(self):
        self._results = {}
        self._btn_save.setEnabled(False)
        self._btn_export_3d.setEnabled(False)
        self._prog.setValue(0)
        self._reset_viewers_only()
        self._reset_stats()
        self._status("Результати скинуто", MUTED)

    def _reset_viewers_only(self):
        for viewer, text in (
            (self._vR1, "vR1\nОригінал L / краї"),
            (self._vR2, "vR2\nСира диспарантність"),
            (self._vR3, "vR3\nВідфільтрована глибина"),
            (self._vR4, "vR4\nСегментація / надійність"),
        ):
            viewer._pix = None
            viewer.clear()
            viewer.setText(text)
            viewer.setStyleSheet(
                f"background:{CARD};border:1px dashed {BORDER};border-radius:8px;"
                f"color:{MUTED};font-size:11px;"
            )

        labels = {
            self._lbl_vR1: "vR1 - Оригінал L / краї",
            self._lbl_vR2: "vR2 - Сира диспарантність",
            self._lbl_vR3: "vR3 - Відфільтрована карта глибини",
            self._lbl_vR4: "vR4 - Сегментація або надійність",
        }
        for label, text in labels.items():
            label.setText(text)
            label.setStyleSheet(f"color:{MUTED};font-size:10px;letter-spacing:1px;padding-left:4px;")

        if hasattr(self, "_vReport1"):
            for viewer, text in (
                (self._vReport1, "Поточний метод"),
                (self._vReport2, "Вплив штрафу P2"),
            ):
                viewer._pix = None
                viewer.clear()
                viewer.setText(text)
                viewer.setStyleSheet(
                    f"background:{CARD};border:1px dashed {BORDER};border-radius:8px;"
                    f"color:{MUTED};font-size:11px;"
                )
            self._lbl_report1.setText("Поточний метод")
            self._lbl_report2.setText("Вплив штрафу P2")
        if hasattr(self, "_vProbe"):
            self._probe_show_thermal = False
            if hasattr(self, "_probe_view_btn"):
                self._probe_view_btn.setChecked(False)
                self._probe_view_btn.setText("Показати heatmap диспарантності")
            if hasattr(self, "_probe_mode"):
                self._probe_mode.setText("Режим: стартове фото")
            self._vProbe._pix = None
            self._vProbe.clear()
            self._vProbe.setText("Наведіть курсор після запуску конвеєра")
            self._vProbe.setStyleSheet(
                f"background:{CARD};border:1px dashed {BORDER};border-radius:8px;"
                f"color:{MUTED};font-size:11px;"
            )
            self._vProbe._depth = None
            self._vProbe._labels = None
            self._vProbe._segment_medians = {}
            self._vProbe._segment_spreads = {}
            self._vProbe._component_map = None
            self._vProbe._component_medians = {}
            self._vProbe._component_spreads = {}
            self._on_probe_moved(None)
        if hasattr(self, "_vMonoInput"):
            for viewer, text in (
                (self._vMonoInput, "Вхідне зображення"),
                (self._vMonoDepth, "Карта глибини MiDaS / Depth Anything"),
            ):
                viewer._pix = None
                viewer.clear()
                viewer.setText(text)
                viewer.setStyleSheet(
                    f"background:{CARD};border:1px dashed {BORDER};border-radius:8px;"
                    f"color:{MUTED};font-size:11px;"
                )
            self._mono_stats.setText("Модель: - | Час: - | FPS: - | Тип: відносна глибина")
        if hasattr(self, "_vCloud"):
            self._vCloud._pix = None
            self._vCloud.clear()
            self._cloud_preview_mode = "overview"
            self._cloud_last_depth = None
            self._cloud_last_color = None
            self._cloud_last_points = None
            self._cloud_last_colors = None
            self._cloud_last_meta = None
            self._vCloud.setText("3D-хмара точок\nнатисніть «Експорт 3D» після розрахунку глибини")
            self._vCloud.setStyleSheet(
                f"background:{CARD};border:1px dashed {BORDER};border-radius:8px;"
                f"color:{MUTED};font-size:11px;"
            )
            self._lbl_cloud.setText("Технічний режим: щільна 3D-хмара точок")
            self._cloud_info.setText("PLY-файл міститиме точки X Y Z R G B. Preview показує щільну проєкцію 3D-хмари.")

    def _reset_stats(self):
        defaults = [("Min", "-"), ("Max", "-"), ("Середня", "-"), ("Валідних", "-")]
        for stat, (title, value) in zip((self._st_min, self._st_max, self._st_mean, self._st_cnt), defaults):
            stat._title.setText(title)
            stat._val.setText(value)

    def _update_depth_stats(self, depth):
        valid = depth[(depth > 0) & np.isfinite(depth)]
        titles = ["Min глибина", "Max глибина", "Середня", "Валідних"]
        for stat, title in zip((self._st_min, self._st_max, self._st_mean, self._st_cnt), titles):
            stat._title.setText(title)

        if valid.size == 0:
            for stat in (self._st_min, self._st_max, self._st_mean, self._st_cnt):
                stat._val.setText("-")
            return

        def fmt(value):
            return f"{value * 100:.1f} см" if value < 1.0 else f"{value:.2f} м"

        self._st_min._val.setText(fmt(float(valid.min())))
        self._st_max._val.setText(fmt(float(valid.max())))
        self._st_mean._val.setText(fmt(float(valid.mean())))
        self._st_cnt._val.setText(f"{valid.size / depth.size * 100:.1f}%")

    def _update_reliability_stats(self, mask):
        blind = np.count_nonzero(mask == 0)
        reliable = mask.size - blind
        self._st_min._title.setText("Сліпі зони")
        self._st_max._title.setText("Надійні")
        self._st_mean._title.setText("Покриття")
        self._st_cnt._title.setText("Пікселів")
        self._st_min._val.setText(f"{blind / mask.size * 100:.1f}%")
        self._st_max._val.setText(f"{reliable / mask.size * 100:.1f}%")
        self._st_mean._val.setText(f"{mask.mean() / 255 * 100:.1f}%")
        self._st_cnt._val.setText(str(mask.size))

    def _status(self, msg, color=None):
        self.statusBar().showMessage(msg)
        self.statusBar().setStyleSheet(f"QStatusBar{{color:{color or MUTED};background:{PANEL};}}")

    def _save(self):
        preferred = (
            "mono_depth_colored",
            "depth_colored",
            "depth_masked",
            "segmentation",
            "reliability_heatmap",
            "base_disparity",
        )
        img = None
        for key in preferred:
            candidate = self._results.get(key)
            if isinstance(candidate, np.ndarray):
                img = candidate
                break
        if img is None:
            return

        path, _ = QFileDialog.getSaveFileName(self, "Зберегти результат", "pipeline_result.png", "PNG (*.png);;TIFF (*.tiff)")
        if not path:
            return
        out = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) if img.dtype != np.uint8 else img
        out_path = Path(path)
        if out_path.suffix.lower() not in (".png", ".tif", ".tiff"):
            out_path = out_path.with_suffix(".png")
        ok, encoded = cv2.imencode(out_path.suffix, out)
        if not ok:
            QMessageBox.warning(self, "Помилка", f"Не вдалося закодувати файл:\n{out_path}")
            return
        encoded.tofile(str(out_path))
        path = str(out_path)
        self._status(f"Збережено: {path}", OK)
    def _export_point_cloud(self):
        depth = self._results.get("depth_raw")
        if not isinstance(depth, np.ndarray):
            QMessageBox.information(self, "Немає карти глибини", "Спершу запустіть конвеєр і отримайте depth_raw.")
            return

        color = self._results.get("source_view")
        if not isinstance(color, np.ndarray):
            color = self._L
        if not isinstance(color, np.ndarray):
            QMessageBox.information(self, "Немає зображення", "Для кольорової 3D-хмари потрібне ліве зображення.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Експорт 3D-хмари точок",
            "point_cloud.ply",
            "PLY point cloud (*.ply)",
        )
        if not path:
            return
        if not path.lower().endswith(".ply"):
            path += ".ply"

        mask = self._results.get("reliability_mask")
        if not isinstance(mask, np.ndarray) or mask.shape[:2] != depth.shape[:2]:
            mask = None

        points, colors, meta = self._depth_to_point_cloud(depth, color, mask)
        if points.size == 0:
            QMessageBox.warning(self, "Немає валідних точок", "Не знайдено валідних пікселів для експорту 3D-хмари.")
            return

        self._export_point_cloud_ply(points, colors, path)
        self._cloud_last_depth = depth
        self._cloud_last_color = color
        self._cloud_last_points = points
        self._cloud_last_colors = colors
        self._cloud_last_meta = meta
        preview = self._build_point_cloud_preview(points, colors)
        preview_path = os.path.splitext(path)[0] + "_preview.png"
        if preview is not None:
            self._vCloud.set_cv(preview)
            self._lbl_cloud.setText("Технічний режим: щільна 3D-хмара точок")
            self._cloud_info.setText(
                f"Експортовано {meta['exported_points']} з {meta['valid_points']} валідних точок; "
                f"Z={meta['min_z']:.2f}-{meta['max_z']:.2f} м; "
                f"маска надійності: {'так' if meta['used_reliability_mask'] else 'ні'}."
            )
            ok, encoded = cv2.imencode(".png", preview)
            if ok:
                encoded.tofile(preview_path)

        self._tabs.setCurrentWidget(self._tab_cloud)
        self._status(f"3D-хмару збережено: {path}", OK)
        QMessageBox.information(
            self,
            "Експорт 3D завершено",
            f"PLY: {path}\n"
            f"Preview: {preview_path}\n"
            f"Точок: {meta['exported_points']}\n"
            f"Діапазон Z: {meta['min_z']:.3f} - {meta['max_z']:.3f} м",
        )

    def _depth_to_point_cloud(self, depth, color_bgr, reliability_mask=None):
        depth = depth.astype(np.float32, copy=False)
        h, w = depth.shape[:2]
        params = self._last_params or self._collect_params()
        fx = float(params.get("focal", 700.0))
        fy = float(params.get("focal", 700.0))
        cx = params.get("principal_x")
        cy = params.get("principal_y")
        cx = float(cx) if cx is not None else (w - 1) * 0.5
        cy = float(cy) if cy is not None else (h - 1) * 0.5
        max_depth = float(params.get("max_depth", 10.0))

        color = color_bgr
        if len(color.shape) == 2:
            color = cv2.cvtColor(color, cv2.COLOR_GRAY2BGR)
        elif color.shape[2] == 4:
            color = cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
        if color.shape[:2] != depth.shape[:2]:
            color = cv2.resize(color, (w, h), interpolation=cv2.INTER_AREA)

        valid = (depth > 0) & np.isfinite(depth) & (depth <= max_depth)
        used_reliability = reliability_mask is not None
        if used_reliability:
            valid &= reliability_mask > 0

        valid_points = int(np.count_nonzero(valid))
        if valid_points == 0:
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8), {
                "valid_points": 0,
                "exported_points": 0,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "used_reliability_mask": used_reliability,
                "min_z": 0.0,
                "max_z": 0.0,
            }

        yy, xx = np.indices(depth.shape)

        xs = xx[valid].astype(np.float32)
        ys = yy[valid].astype(np.float32)
        z = depth[valid].astype(np.float32)
        x = (xs - cx) * z / fx
        y = (ys - cy) * z / fy
        points = np.column_stack((x, y, z)).astype(np.float32)
        colors = color[valid][:, ::-1].astype(np.uint8)

        return points, colors, {
            "valid_points": valid_points,
            "exported_points": int(points.shape[0]),
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "used_reliability_mask": used_reliability,
            "min_z": float(z.min()) if z.size else 0.0,
            "max_z": float(z.max()) if z.size else 0.0,
        }

    def _export_point_cloud_ply(self, points, colors, path):
        with open(path, "w", encoding="ascii", newline="\n") as fh:
            fh.write("ply\n")
            fh.write("format ascii 1.0\n")
            fh.write("comment Generated by Stereo Depth Pipeline\n")
            fh.write(f"element vertex {points.shape[0]}\n")
            fh.write("property float x\n")
            fh.write("property float y\n")
            fh.write("property float z\n")
            fh.write("property uchar red\n")
            fh.write("property uchar green\n")
            fh.write("property uchar blue\n")
            fh.write("end_header\n")
            for (x, y, z), (r, g, b) in zip(points, colors):
                fh.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")

    def _build_point_cloud_preview(self, points, colors):
        canvas = np.full((1500, 1000, 3), (27, 31, 38), dtype=np.uint8)
        pts, cols = self._prepare_cloud_preview_points(points, colors)
        if pts.size == 0:
            cv2.putText(canvas, "No valid 3D points", (360, 720), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA)
            return canvas

        cv2.rectangle(canvas, (26, 60), (974, 700), (38, 43, 52), -1)
        cv2.rectangle(canvas, (26, 800), (974, 1440), (38, 43, 52), -1)
        cv2.putText(canvas, "3D angled view", (42, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (226, 232, 238), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Z side view: left = near, right = far", (42, 778), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (226, 232, 238), 1, cv2.LINE_AA)

        self._plot_isometric_cloud(canvas, pts, cols, (26, 60, 948, 640))
        self._plot_projection_clean(canvas, pts[:, 2], -pts[:, 1], cols, (26, 800, 948, 640))
        self._draw_depth_legend(canvas, pts[:, 2], (760, 1470))
        return canvas

    def _prepare_cloud_preview_points(self, points, colors):
        if points.size == 0:
            return points, colors

        z = points[:, 2]
        z_min, z_max = np.percentile(z, [2, 98])
        keep = (z >= z_min) & (z <= z_max)
        pts = points[keep]
        cols = colors[keep][:, ::-1]
        if pts.size == 0:
            return pts, cols

        max_points = 300000
        if pts.shape[0] > max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(pts.shape[0], max_points, replace=False)
            pts = pts[idx]
            cols = cols[idx]
        return pts.astype(np.float32, copy=False), cols.astype(np.uint8, copy=False)

    def _plot_isometric_cloud(self, canvas, points, colors_bgr, rect):
        left, top, width, height = rect
        center = np.median(points, axis=0)
        p = points - center
        p[:, 1] *= -1.0

        yaw = np.deg2rad(34.0)
        pitch = np.deg2rad(18.0)
        x = p[:, 0]
        y = p[:, 1]
        z = p[:, 2]
        u = x * np.cos(yaw) + z * np.sin(yaw)
        v = -x * np.sin(yaw) * np.sin(pitch) + y * np.cos(pitch) + z * np.cos(yaw) * np.sin(pitch)
        depth_order = np.argsort(z)[::-1]

        px, py = self._projection_to_pixels(u, v, rect)
        layer = np.zeros_like(canvas)
        mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
        px = px[depth_order]
        py = py[depth_order]
        cols = colors_bgr[depth_order]
        inside = (px >= left) & (px < left + width) & (py >= top) & (py < top + height)
        px = px[inside]
        py = py[inside]
        cols = cols[inside]
        layer[py, px] = cols
        mask[py, px] = 255

        kernel = np.ones((2, 2), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        layer = cv2.dilate(layer, kernel, iterations=1)
        canvas[mask > 0] = layer[mask > 0]
        cv2.rectangle(canvas, (left, top), (left + width, top + height), (65, 72, 84), 1)
        cv2.putText(canvas, "near", (left + 18, top + height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (176, 214, 190), 1, cv2.LINE_AA)
        cv2.putText(canvas, "far", (left + width - 54, top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 180, 120), 1, cv2.LINE_AA)

    def _plot_projection_clean(self, canvas, x_values, y_values, colors_bgr, rect):
        left, top, width, height = rect
        px, py = self._projection_to_pixels(x_values, y_values, rect)
        layer = np.zeros_like(canvas)
        mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
        order = np.argsort(x_values)
        px = px[order]
        py = py[order]
        cols = colors_bgr[order]
        inside = (px >= left) & (px < left + width) & (py >= top) & (py < top + height)
        px = px[inside]
        py = py[inside]
        cols = cols[inside]
        layer[py, px] = cols
        mask[py, px] = 255
        kernel = np.ones((2, 2), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        layer = cv2.dilate(layer, kernel, iterations=1)
        canvas[mask > 0] = layer[mask > 0]
        cv2.rectangle(canvas, (left, top), (left + width, top + height), (65, 72, 84), 1)

    def _projection_to_pixels(self, x_values, y_values, rect):
        left, top, width, height = rect
        x_min, x_max = np.percentile(x_values, [1, 99])
        y_min, y_max = np.percentile(y_values, [1, 99])
        if abs(x_max - x_min) < 1e-6:
            x_min -= 0.5
            x_max += 0.5
        if abs(y_max - y_min) < 1e-6:
            y_min -= 0.5
            y_max += 0.5
        xs = np.clip((x_values - x_min) / (x_max - x_min), 0, 1)
        ys = np.clip((y_values - y_min) / (y_max - y_min), 0, 1)
        px = (left + 12 + xs * (width - 24)).astype(np.int32)
        py = (top + height - 12 - ys * (height - 24)).astype(np.int32)
        return px, py

    def _draw_depth_legend(self, canvas, z_values, origin):
        x0, y0 = origin
        z_min = float(np.percentile(z_values, 2))
        z_max = float(np.percentile(z_values, 98))
        cv2.putText(canvas, f"Z min: {z_min:.2f} m", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 220, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Z max: {z_max:.2f} m", (x0, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 220, 230), 1, cv2.LINE_AA)

