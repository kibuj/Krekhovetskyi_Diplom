BG = "#1e1e1e"  #Головний фон
FG = "#cccccc"  #Основний текст
PANEL = "#252526"  #Фон бічних панелей
CARD = "#2d2d30"  #Фонвіджетів, кнопок
ACCENT = "#007acc"  #Колір акценту (синій)
WARN = "#d7ba7d"
OK = "#4CAF50"
ERR = "#f44336"
MUTED = "#858585"
BORDER = "#3e3e42"

RESULT_MAP = {
    "pre_L": (0, "vR1", "Передобробка L"),
    "pre_R": (0, "vR2", "Передобробка R"),
    "disparity": (0, "vR3", "Диспарантність"),
    "depth_colored": (0, "vR4", "Карта глибини"),

    #Canny
    "canny_input": (0, "vR1", "Після Gauss"),
    "canny_result": (0, "vR2", "Краї (T_high)"),
    "canny_overlay": (0, "vR3", "Overlay на фото"),
    "canny_weak": (0, "vR4", "Слабкі краї (T_low)"),

    #Sobel
    "sobel_gx": (0, "vR1", "Gx (горизонтальні)"),
    "sobel_gy": (0, "vR2", "Gy (вертикальні)"),
    "sobel_mag": (0, "vR3", "Магнітуда"),
    "sobel_ang": (0, "vR4", "Напрямок"),

    #LoG
    "log_blur": (0, "vR1", "Згладжене"),
    "log_lap": (0, "vR2", "Лапласіан"),
    "log_zc": (0, "vR3", "Zero-crossings"),
    "log_overlay": (0, "vR4", "Краї на фото"),

    #Harris
    "harris_heat": (0, "vR1", "Теплова карта R (log)"),
    "harris_corners": (0, "vR2", "Кути (червоні)"),
    "harris_multi": (0, "vR3", "Рівні кутів"),
    "harris_zoom": (0, "vR4", "Збільшена ділянка кутів"),

    #ORB
    "orb_left": (0, "vR1", "Ключові точки L"),
    "orb_right": (0, "vR2", "Ключові точки R"),
    "orb_matches": (0, "vR3", "Матчі L ↔ R"),
    "orb_matches2": (0, "vR4", "Матчі (деталь)"),

    #k-means
    "kmeans_seg": (0, "vR1", "Сегментований"),
    "kmeans_labels": (0, "vR2", "Карта кластерів"),
    "kmeans_diff": (0, "vR3", "Різниця (втрата деталей)"),
    "kmeans_contours": (0, "vR4", "Контури кластерів"),

    #Watershed
    "ws_dt": (0, "vR1", "Distance Transform"),
    "ws_markers": (0, "vR2", "Маркери"),
    "ws_result": (0, "vR3", "Watershed (межі)"),
    "ws_overlay": (0, "vR4", "Watershed на фото"),

    #FFT
    "fft_spectrum": (0, "vR1", "Спектр (log)"),
    "fft_mask": (0, "vR2", "Маска H(u,v)"),
    "fft_result": (0, "vR3", "Відфільтроване"),
    "fft_compare": (0, "vR4", "Різниця (оригінал - результат)"),

    #Gabor
    "gabor_orient_0": (0, "vR1", "Орієнтація 0°"),
    "gabor_orient_1": (0, "vR2", "Орієнтація 45°"),
    "gabor_orient_2": (0, "vR3", "Орієнтація 90°"),
    "gabor_orient_3": (0, "vR4", "Орієнтація 135°"),
    "gabor_energy": (0, "vR4", "Сумарна енергія Gabor"),  # Якщо N_theta > 4
}

QSS = f"""
/* Головне вікно та загальні тексти */
QMainWindow {{ 
    background-color: {BG}; 
}}
QLabel {{ 
    color: {FG}; 
}}

/* Заголовки */
QLabel#title {{ 
    font-size: 18px; 
    font-weight: bold; 
    color: {FG}; 
    letter-spacing: 2px;
}}
QLabel#sub {{ 
    font-size: 11px; 
    color: {MUTED}; 
    margin-bottom: 5px;
}}
QLabel#val {{
    color: {ACCENT};
    font-weight: bold;
}}

/* Групи налаштувань (QGroupBox) */
QGroupBox {{ 
    color: {ACCENT}; 
    font-weight: bold; 
    border: 1px solid {BORDER}; 
    border-radius: 6px; 
    margin-top: 12px; 
    padding-top: 15px; 
}}
QGroupBox::title {{ 
    subcontrol-origin: margin; 
    left: 10px; 
    top: -5px; 
    background-color: {PANEL}; 
    padding: 0 5px;
}}

/* Кнопки */
QPushButton {{
    background-color: {CARD}; 
    color: {FG};
    border: 1px solid {BORDER}; 
    border-radius: 4px; 
    padding: 8px;
    font-weight: 500;
}}
QPushButton:hover {{ 
    background-color: #3e3e40; 
    border-color: {ACCENT};
}}
QPushButton:pressed {{ 
    background-color: {ACCENT}; 
}}
QPushButton:disabled {{ 
    background-color: {BG}; 
    color: {MUTED}; 
    border: 1px dashed {BORDER}; 
}}

/* Головна кнопка запуску */
QPushButton#primary {{
    background-color: {ACCENT}; 
    color: white; 
    font-weight: bold;
    border-radius: 6px;
    font-size: 13px;
    letter-spacing: 1px;
}}
QPushButton#primary:hover {{ 
    background-color: #0098ff; 
}}

/* Дерево алгоритмів */
QTreeWidget {{
    background-color: {CARD}; 
    border: 1px solid {BORDER}; 
    border-radius: 6px; 
    color: {FG}; 
    outline: 0;
    padding: 5px;
}}
QTreeWidget::item {{ 
    padding: 4px; 
    border-radius: 4px; 
}}
QTreeWidget::item:hover {{ 
    background-color: #3e3e42; 
}}
QTreeWidget::item:selected {{ 
    background-color: {ACCENT}; 
    color: white; 
}}

/* Слайдери */
QSlider::groove:horizontal {{
    border: 1px solid {BORDER};
    height: 4px;
    background: {BG};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {FG};
    border: 1px solid {BORDER};
    width: 12px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{
    background: white;
    border: 1px solid {ACCENT};
}}

/* Вкладки (QTabWidget) */
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    background: {BG};
}}
QTabBar::tab {{
    background: {CARD};
    color: {MUTED};
    border: 1px solid {BORDER};
    border-bottom: none;
    padding: 8px 16px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}
QTabBar::tab:selected {{
    background: {BG};
    color: {ACCENT};
    font-weight: bold;
}}
QTabBar::tab:hover:!selected {{
    background: #3e3e42;
    color: {FG};
}}

/* Прогрес-бар */
QProgressBar {{
    border: none;
    background-color: {CARD};
    border-radius: 2px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 2px;
}}

/* Горизонтальна лінія */
QFrame#hr {{
    color: {BORDER};
}}
"""