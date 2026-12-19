"""
Futuristic Glassmorphic Qt 6 Design System — OptiType v8.0
==========================================================
Brand palette: Deep Obsidian (#05070e) · Electric Blue (#18a0f8) · Cyan (#22d3ee) · Bio-Green (#41cf6e)
Designed for custom frameless window chrome, pill navigation, animated toggles, and spatial HUD cards.
"""

from __future__ import annotations

from PySide6.QtGui import QFontDatabase

from optitype.paths import get_asset_path

DARK_PALETTE: dict[str, str] = {
    "bg": "#05070e",
    "bg2": "#0a0e1a",
    "card": "#0e1322",
    "card_alpha": "rgba(14, 19, 34, 212)",
    "surface": "#141b2e",
    "surface_alpha": "rgba(20, 27, 46, 200)",
    "surface_hover": "#1c2640",
    "border": "#1e2740",
    "border_light": "#2d3b5e",
    "text": "#eef2ff",
    "text2": "#9aa6c4",
    "text3": "#5d688a",
    "blue": "#18a0f8",
    "cyan": "#22d3ee",
    "green": "#41cf6e",
    "amber": "#facc15",
    "red": "#f87171",
    "purple": "#a78bfa",
}

LIGHT_PALETTE: dict[str, str] = {
    "bg": "#eef2fa",
    "bg2": "#e5ebf6",
    "card": "#ffffff",
    "card_alpha": "rgba(255, 255, 255, 232)",
    "surface": "#f3f6fc",
    "surface_alpha": "rgba(243, 246, 252, 225)",
    "surface_hover": "#e4ecf9",
    "border": "#d0d9eb",
    "border_light": "#b4c2dc",
    "text": "#111827",
    "text2": "#4b5675",
    "text3": "#7d88a8",
    "blue": "#0e86d4",
    "cyan": "#0891b2",
    "green": "#16a34a",
    "amber": "#d97706",
    "red": "#dc2626",
    "purple": "#7c3aed",
}


def get_palette(theme: str = "dark") -> dict[str, str]:
    return LIGHT_PALETTE if theme == "light" else DARK_PALETTE


def load_bundled_fonts() -> str:
    loaded_family = ""
    for fname in ("regular.ttf", "bold.ttf", "mono.ttf"):
        fp = get_asset_path("fonts", fname)
        if fp.exists():
            fid = QFontDatabase.addApplicationFont(str(fp))
            if fid != -1 and not loaded_family and fname == "regular.ttf":
                families = QFontDatabase.applicationFontFamilies(fid)
                if families:
                    loaded_family = families[0]
    return loaded_family or "Inter"


def build_stylesheet(theme: str = "dark", font_family: str = "DejaVu Sans") -> str:
    p = get_palette(theme)
    pill_active_text = "#ffffff"
    return f"""
    QWidget {{
        background-color: transparent;
        color: {p['text']};
        font-family: "{font_family}", "Inter", "Segoe UI", sans-serif;
        font-size: 13px;
    }}

    QDialog, QMessageBox, QInputDialog {{
        background-color: {p['bg2']};
        color: {p['text']};
    }}

    /* ── Glass Containers ── */
    QFrame#GlassCard {{
        background-color: {p['card_alpha']};
        border: 1px solid {p['border']};
        border-radius: 18px;
    }}

    QFrame#SubCard {{
        background-color: {p['surface_alpha']};
        border: 1px solid {p['border']};
        border-radius: 13px;
    }}

    QFrame#NavPillDock {{
        background-color: {p['card_alpha']};
        border: 1px solid {p['border_light']};
        border-radius: 20px;
    }}

    QFrame#StatusPill {{
        background-color: {p['card_alpha']};
        border: 1px solid {p['border']};
        border-radius: 14px;
    }}

    QFrame#HeroCard {{
        background-color: {p['card_alpha']};
        border: 1px solid {p['border_light']};
        border-radius: 22px;
    }}

    /* ── Typography ── */
    QLabel {{
        background-color: transparent;
        color: {p['text']};
    }}

    QLabel#PageTitle {{
        font-size: 26px;
        font-weight: 900;
        letter-spacing: -0.5px;
        color: {p['text']};
    }}

    QLabel#PageSubtitle {{
        font-size: 13px;
        color: {p['text2']};
    }}

    QLabel#SectionTitle {{
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.8px;
        color: {p['blue']};
    }}

    QLabel#Muted {{
        color: {p['text2']};
    }}

    /* ── Buttons ── */
    QPushButton {{
        background-color: {p['surface_alpha']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 11px;
        padding: 8px 16px;
        font-weight: 600;
    }}

    QPushButton:hover {{
        background-color: {p['surface_hover']};
        border-color: {p['blue']};
    }}

    QPushButton:pressed {{
        background-color: {p['card']};
    }}

    QPushButton:disabled {{
        color: {p['text3']};
        border-color: {p['border']};
    }}

    QPushButton#GradientBtn {{
        background-color: qlineargradient(
            x1:0, y1:0, x2:1, y2:0,
            stop:0 {p['blue']}, stop:1 {p['green']}
        );
        color: #ffffff;
        border: none;
        border-radius: 12px;
        padding: 10px 22px;
        font-weight: 800;
        font-size: 13px;
    }}

    QPushButton#GradientBtn:hover {{
        background-color: qlineargradient(
            x1:0, y1:0, x2:1, y2:0,
            stop:0 {p['cyan']}, stop:1 {p['green']}
        );
    }}

    QPushButton#PrimaryBtn {{
        background-color: rgba(24, 160, 248, 0.22);
        color: {p['cyan'] if theme == 'dark' else p['blue']};
        border: 1px solid {p['blue']};
        border-radius: 11px;
        padding: 8px 16px;
        font-weight: 700;
    }}

    QPushButton#PrimaryBtn:hover {{
        background-color: {p['blue']};
        color: #ffffff;
    }}

    QPushButton#SuccessBtn {{
        background-color: rgba(65, 207, 110, 0.18);
        color: {p['green']};
        border: 1px solid {p['green']};
        border-radius: 11px;
        padding: 8px 18px;
        font-weight: 800;
    }}

    QPushButton#SuccessBtn:hover {{
        background-color: {p['green']};
        color: #05070e;
    }}

    QPushButton#DangerBtn {{
        background-color: rgba(248, 113, 113, 0.10);
        color: {p['red']};
        border: 1px solid rgba(248, 113, 113, 0.45);
        border-radius: 11px;
        padding: 8px 15px;
        font-weight: 700;
    }}

    QPushButton#DangerBtn:hover {{
        background-color: {p['red']};
        color: #ffffff;
        border-color: {p['red']};
    }}

    /* ── Floating Top Pill Nav Buttons ── */
    QPushButton#PillNavBtn {{
        background-color: transparent;
        color: {p['text2']};
        border: 1px solid transparent;
        border-radius: 15px;
        padding: 6px 14px;
        font-size: 12px;
        font-weight: 700;
    }}

    QPushButton#PillNavBtn:hover {{
        color: {p['text']};
        background-color: {p['surface_hover']};
    }}

    QPushButton#PillNavBtn[active="true"] {{
        background-color: qlineargradient(
            x1:0, y1:0, x2:1, y2:0,
            stop:0 {p['blue']}, stop:1 {p['green']}
        );
        color: {pill_active_text};
        border: 1px solid transparent;
        border-radius: 14px;
    }}

    /* ── Custom Frameless Window Controls ── */
    QPushButton#IconBtn {{
        background-color: rgba(255, 255, 255, 0.04);
        color: {p['text2']};
        border: 1px solid {p['border']};
        border-radius: 12px;
        padding: 0px;
        font-size: 12px;
        font-weight: 700;
    }}

    QPushButton#IconBtn:hover {{
        background-color: {p['surface_hover']};
        color: {p['text']};
        border-color: {p['blue']};
    }}

    QPushButton#WinBtn {{
        background-color: rgba(255, 255, 255, 0.04);
        color: {p['text2']};
        border: 1px solid {p['border']};
        border-radius: 10px;
        padding: 0px;
        font-size: 10.5px;
        font-weight: 700;
    }}

    QPushButton#WinBtn:hover {{
        background-color: {p['surface_hover']};
        color: {p['text']};
        border-color: {p['blue']};
    }}

    QPushButton#GhostBtn {{
        background-color: rgba(255, 255, 255, 0.04);
        color: {p['text2']};
        border: 1px solid {p['border']};
        border-radius: 11px;
        padding: 5px 13px;
        font-size: 11.5px;
        font-weight: 700;
    }}

    QPushButton#GhostBtn:hover {{
        background-color: {p['surface_hover']};
        color: {p['text']};
        border-color: {p['blue']};
    }}

    QPushButton#WinCloseBtn {{
        background-color: rgba(248, 113, 113, 0.12);
        color: {p['red']};
        border: 1px solid rgba(248, 113, 113, 0.35);
        border-radius: 10px;
        padding: 0px;
        font-size: 11.5px;
        font-weight: 700;
    }}

    QPushButton#WinCloseBtn:hover {{
        background-color: {p['red']};
        color: #ffffff;
        border-color: {p['red']};
    }}

    /* ── Word Prediction Chips ── */
    QPushButton#SuggestionChip {{
        background-color: rgba(65, 207, 110, 0.12);
        color: {p['green']};
        border: 1px solid rgba(65, 207, 110, 0.40);
        border-radius: 14px;
        padding: 5px 14px;
        font-weight: 700;
        font-size: 12.5px;
    }}

    QPushButton#SuggestionChip:hover {{
        background-color: {p['green']};
        color: #05070e;
        border-color: {p['green']};
    }}

    /* ── Checkboxes ── */
    QCheckBox {{
        color: {p['text']};
        spacing: 9px;
        font-weight: 600;
    }}

    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 5px;
        border: 1.5px solid {p['border_light']};
        background-color: {p['surface']};
    }}

    QCheckBox::indicator:hover {{
        border-color: {p['blue']};
    }}

    QCheckBox::indicator:checked {{
        border-color: {p['green']};
        background-color: qlineargradient(
            x1:0, y1:0, x2:1, y2:1,
            stop:0 {p['blue']}, stop:1 {p['green']}
        );
    }}

    /* ── Inputs ── */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {p['surface']};
        color: {p['text']};
        border: 1px solid {p['border_light']};
        border-radius: 11px;
        padding: 7px 12px;
        selection-background-color: {p['blue']};
        selection-color: #ffffff;
    }}

    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {p['blue']};
    }}

    QComboBox::drop-down {{
        border: none;
        width: 26px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {p['card']};
        color: {p['text']};
        border: 1px solid {p['border_light']};
        border-radius: 8px;
        selection-background-color: {p['blue']};
        selection-color: #ffffff;
        padding: 4px;
    }}

    /* ── Sliders ── */
    QSlider::groove:horizontal {{
        height: 6px;
        background: {p['surface']};
        border-radius: 3px;
        border: 1px solid {p['border']};
    }}

    QSlider::sub-page:horizontal {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p['blue']}, stop:1 {p['green']});
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        width: 16px;
        height: 16px;
        margin: -6px 0;
        border-radius: 8px;
        background: #ffffff;
        border: 2px solid {p['blue']};
    }}

    /* ── Progress Bars ── */
    QProgressBar {{
        background-color: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 7px;
        text-align: center;
        color: {p['text']};
        height: 14px;
        font-size: 10px;
        font-weight: 700;
    }}

    QProgressBar::chunk {{
        background-color: qlineargradient(
            x1:0, y1:0, x2:1, y2:0,
            stop:0 {p['blue']}, stop:1 {p['green']}
        );
        border-radius: 6px;
    }}

    /* ── Tables & Trees ── */
    QTableWidget, QTreeWidget {{
        background-color: {p['card_alpha']};
        alternate-background-color: {p['surface_alpha']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 14px;
        gridline-color: {p['border']};
        padding: 4px;
    }}

    QHeaderView::section {{
        background-color: {p['bg2']};
        color: {p['text2']};
        padding: 9px 10px;
        border: none;
        border-bottom: 1px solid {p['border']};
        font-weight: 700;
        font-size: 11.5px;
    }}

    /* ── Tabs (Insights) ── */
    QTabWidget::pane {{
        border: 1px solid {p['border']};
        border-radius: 16px;
        background-color: {p['card_alpha']};
        top: -1px;
    }}

    QTabBar::tab {{
        background-color: {p['surface_alpha']};
        color: {p['text2']};
        padding: 8px 16px;
        border: 1px solid {p['border']};
        border-radius: 12px;
        margin-right: 6px;
        margin-bottom: 8px;
        font-weight: 700;
        font-size: 12px;
    }}

    QTabBar::tab:hover {{
        color: {p['text']};
        border-color: {p['blue']};
    }}

    QTabBar::tab:selected {{
        background-color: qlineargradient(
            x1:0, y1:0, x2:1, y2:0,
            stop:0 {p['blue']}, stop:1 {p['green']}
        );
        color: #ffffff;
        border: none;
    }}

    /* ── Scrollbars ── */
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 7px;
        margin: 4px 1px;
    }}

    QScrollBar::handle:vertical {{
        background: {p['border_light']};
        border-radius: 3px;
        min-height: 28px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {p['blue']};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
