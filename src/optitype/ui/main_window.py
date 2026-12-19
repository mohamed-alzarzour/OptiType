"""
Edge-Locked Fullscreen Frameless Main Window — OptiType v8.0
============================================================
- Starts fullscreen by default so TL/TM/TR and BL/BM/BR sit on the exact screen edges
- Dynamic Header Placement:
    * Eye Control Mode (Eyes On) on Home / Typing / Quick Settings:
      Header + Typing text capsule dock in the MIDDLE band between the top-edge
      row and bottom-edge row for maximum vertical eye-tracking separation.
    * Mouse Mode (Eyes Off) or Insights / Settings / History / Creator / About:
      Header moves smoothly to the TOP of the window just like a classic desktop app.
- 3-Stage Startup Choreography:
    1. Brand Intro (60 FPS iris animation)
    2. Interactive 4-page Animated Setup & Eye-Movement Guide (until "Do not show again")
    3. 5 -> 0 Countdown + "Start Typing" reveal
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QKeyEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from optitype import __version__
from optitype.config import AppConfig, load_config, save_config
from optitype.core.camera import CameraInfo, CameraWorker, FramePacket, detect_cameras
from optitype.core.keyboard_layout import TypingEngine
from optitype.core.keystroke_injector import KeystrokeInjector
from optitype.core.predictor import WordPredictor
from optitype.ml import trainer
from optitype.paths import ensure_user_dirs, get_asset_path
from optitype.ui.frameless_shell import AmbientShellWidget, FramelessMainWindow
from optitype.ui.gaze_controller import GazeController
from optitype.ui.intro_overlay import IntroOverlay
from optitype.ui.onboarding_overlay import OnboardingOverlay
from optitype.ui.overlay_window import DesktopOverlayWindow
from optitype.ui.theme import build_stylesheet, load_bundled_fonts
from optitype.ui.views.about_view import AboutView
from optitype.ui.views.calibration_view import CalibrationView
from optitype.ui.views.creator_view import CreatorView
from optitype.ui.views.gaze_settings_view import GazeSettingsView
from optitype.ui.views.history_view import HistoryView
from optitype.ui.views.home_view import HomeView
from optitype.ui.views.insights_view import InsightsView
from optitype.ui.views.settings_view import SettingsView
from optitype.ui.views.typing_view import TypingView
from optitype.ui.widgets import AsyncWorker, EyeHoldHud

_LAB_PAGES = ("insights", "history", "creator", "settings", "about")
_MIDDLE_HEADER_PAGES = ("home", "typing", "gaze_settings")
_EYE_HOLD_SHOW_DELAY = 0.7
_EYE_HOLD_TRIGGER_SEC = 5.0
_EYE_OPEN_GRACE_SEC = 0.25


class _DraggableHeader(QWidget):
    """Slim custom header bar supporting native OS drag & double-click fullscreen toggle."""

    def __init__(self, win: FramelessMainWindow, on_double_click: Any) -> None:
        super().__init__(win)
        self._win = win
        self._on_dbl = on_double_click

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._win.begin_system_drag(event)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_dbl()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class MainWindow(FramelessMainWindow):
    """OptiType v8.0 fullscreen edge-locked spatial desktop application."""

    def __init__(self, start_camera: bool = True, play_intro: bool | None = None) -> None:
        super().__init__()
        ensure_user_dirs()
        self._font_family = load_bundled_fonts()
        self.config: AppConfig = load_config()
        self._start_camera_on_boot = start_camera
        self._play_intro_on_boot = start_camera if play_intro is None else bool(play_intro)
        self._intro_active: bool = False
        self._intro_overlay: IntroOverlay | None = None
        self._onboarding_overlay: OnboardingOverlay | None = None

        self.setWindowTitle(f"OptiType v{__version__}")
        self.resize(1320, 810)
        self.setMinimumSize(1020, 650)

        icon_path = get_asset_path("logo-256.png")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        # Shared engines
        self.engine = TypingEngine(self.config.keyboard_layout)
        self.predictor = WordPredictor("tr" if self.config.keyboard_layout.startswith("tr") else "en")
        self.injector = KeystrokeInjector()
        self.gaze = GazeController(self.config)
        self._camera_worker: CameraWorker | None = None
        self._init_workers: list[AsyncWorker] = []
        self._model_data: dict[str, Any] | None = None
        self._cameras: list[CameraInfo] = []
        self._active_page: str = "home"
        self._eye_tracking_enabled: bool = True
        self._eyes_closed_elapsed: float = 0.0
        self._eyes_open_grace: float = 0.0
        self._eyes_closed_latched: bool = False
        self._last_gesture_ts: float = 0.0
        self._was_fullscreen_before_overlay: bool = False

        # ── Custom Frameless Obsidian Glass Shell ──
        self.shell = AmbientShellWidget(theme=self.config.theme)
        self.setCentralWidget(self.shell)

        self._outer_layout = QVBoxLayout(self.shell)
        self._outer_layout.setContentsMargins(10, 8, 10, 8)
        self._outer_layout.setSpacing(6)

        # ── TOP HEADER HOST (visible in Mouse Mode & Insights/Settings/Lab pages) ──
        self._top_header_host = QWidget()
        self._top_header_slot = QVBoxLayout(self._top_header_host)
        self._top_header_slot.setContentsMargins(0, 0, 0, 0)
        self._top_header_slot.setSpacing(0)
        self._outer_layout.addWidget(self._top_header_host)

        # ── SINGLE REUSABLE DYNAMIC HEADER (moves seamlessly between Middle and Top!) ──
        self.header = _DraggableHeader(self, self._toggle_maximize)
        self.header.setFixedHeight(38)
        h_lay = QHBoxLayout(self.header)
        h_lay.setContentsMargins(6, 0, 4, 0)
        h_lay.setSpacing(9)

        b_logo = QLabel()
        lp = get_asset_path("logo-64.png")
        if lp.exists():
            b_logo.setPixmap(
                QPixmap(str(lp)).scaled(
                    22, 22, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
            )
        self.b_word = QLabel()
        h_lay.addWidget(b_logo)
        h_lay.addWidget(self.b_word)

        self.btn_back_home = QPushButton("← Home")
        self.btn_back_home.setObjectName("GhostBtn")
        self.btn_back_home.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_back_home.clicked.connect(lambda: self.navigate("home"))
        self.btn_back_home.setVisible(False)
        h_lay.addWidget(self.btn_back_home)

        self.st_live = QLabel("● Standby")
        self.st_live.setStyleSheet("font-size: 11px; color: #5d688a; font-weight: 700; margin-left: 4px;")
        h_lay.addWidget(self.st_live)

        h_lay.addStretch(1)

        # Secondary Lab Sub-Nav (plain borderless QWidget — zero boxy square, preserves child pill QSS!)
        self.lab_dock = QWidget()
        ld_lay = QHBoxLayout(self.lab_dock)
        ld_lay.setContentsMargins(0, 0, 0, 0)
        ld_lay.setSpacing(4)

        self._lab_buttons: dict[str, QPushButton] = {}
        for key, label in (
            ("insights", "Insights"),
            ("history", "History"),
            ("creator", "Creator"),
            ("settings", "Settings"),
            ("about", "About"),
        ):
            btn = QPushButton(label)
            btn.setObjectName("PillNavBtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self.navigate(k))
            self._lab_buttons[key] = btn
            ld_lay.addWidget(btn)
        self.lab_dock.setVisible(False)
        h_lay.addWidget(self.lab_dock)

        h_lay.addStretch(1)

        # Right Controls: Eye Tracking toggle + Tools + Theme + Compact Window Controls
        self.btn_eye_toggle = QPushButton()
        self.btn_eye_toggle.setCheckable(True)
        self.btn_eye_toggle.setChecked(True)
        self.btn_eye_toggle.setFixedHeight(24)
        self.btn_eye_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_eye_toggle.setToolTip("Stop / Resume eye tracking (moves header to top for mouse control)")
        self.btn_eye_toggle.clicked.connect(self._toggle_eye_tracking)
        h_lay.addWidget(self.btn_eye_toggle)

        self.btn_tools = QPushButton("⚙")
        self.btn_tools.setObjectName("IconBtn")
        self.btn_tools.setFixedSize(24, 24)
        self.btn_tools.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tools.setToolTip("Settings & Lab Tools")
        self.btn_tools.clicked.connect(lambda: self.navigate("settings"))
        h_lay.addWidget(self.btn_tools)

        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("IconBtn")
        self.btn_theme.setFixedSize(24, 24)
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setToolTip("Switch Dark / Light theme")
        self.btn_theme.clicked.connect(self._toggle_theme)
        h_lay.addWidget(self.btn_theme)

        self._hdr_sep = QFrame()
        self._hdr_sep.setFixedSize(1, 12)
        h_lay.addWidget(self._hdr_sep)

        win_ctrl = QHBoxLayout()
        win_ctrl.setContentsMargins(0, 0, 0, 0)
        win_ctrl.setSpacing(6)

        btn_min = QPushButton("−")
        btn_min.setObjectName("WinBtn")
        btn_min.setFixedSize(20, 20)
        btn_min.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_min.setToolTip("Minimize")
        btn_min.clicked.connect(self.showMinimized)

        self.btn_max = QPushButton("□")
        self.btn_max.setObjectName("WinBtn")
        self.btn_max.setFixedSize(20, 20)
        self.btn_max.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_max.setToolTip("Toggle Fullscreen / Windowed (F11)")
        self.btn_max.clicked.connect(self._toggle_maximize)

        btn_close = QPushButton("×")
        btn_close.setObjectName("WinCloseBtn")
        btn_close.setFixedSize(20, 20)
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.setToolTip("Close OptiType")
        btn_close.clicked.connect(self.close)

        for wb in (btn_min, self.btn_max, btn_close):
            win_ctrl.addWidget(wb)
        h_lay.addLayout(win_ctrl)

        self._top_header_slot.addWidget(self.header)

        # ── Views Stack ──
        self.stack = QStackedWidget()
        self.home_view = HomeView(theme=self.config.theme)
        self.typing_view = TypingView(self.config, self.engine, self.predictor, self.injector)
        self.calibration_view = CalibrationView(self.config)
        self.gaze_settings_view = GazeSettingsView(self.config)
        self.history_view = HistoryView(self.config)
        self.insights_view = InsightsView(theme=self.config.theme)
        self.creator_view = CreatorView()
        self.settings_view = SettingsView(self.config)
        self.about_view = AboutView()

        self._views: dict[str, QWidget] = {
            "home": self.home_view,
            "typing": self.typing_view,
            "calibration": self.calibration_view,
            "gaze_settings": self.gaze_settings_view,
            "history": self.history_view,
            "insights": self.insights_view,
            "creator": self.creator_view,
            "settings": self.settings_view,
            "about": self.about_view,
        }
        for v in self._views.values():
            self.stack.addWidget(v)
        self._outer_layout.addWidget(self.stack, 1)

        # Floating 5-second eyes-closed pause/resume HUD
        self.eye_hold_hud = EyeHoldHud(self.shell, theme=self.config.theme)

        # Translucent Desktop Overlay
        self.overlay = DesktopOverlayWindow(
            self.config, self.engine, self.predictor, self.injector
        )
        self.overlay.closed_to_main.connect(self._on_overlay_closed)
        self.overlay.home_requested.connect(lambda: self.navigate("home"))
        self.overlay.rest_toggled.connect(self.gaze.set_rest_mode)
        self.overlay.config_changed.connect(self._on_typing_config_changed)

        # Wire Signals
        self.home_view.navigate_requested.connect(self._handle_home_action)
        self.home_view.gaze_nav_toggled.connect(self._toggle_gaze_nav)
        self.typing_view.overlay_requested.connect(self.launch_overlay)
        self.typing_view.home_requested.connect(lambda: self.navigate("home"))
        self.typing_view.config_changed.connect(self._on_typing_config_changed)
        self.typing_view.rest_toggled.connect(self.gaze.set_rest_mode)
        self.calibration_view.model_retrained.connect(self.reload_model_async)
        self.calibration_view.creator_session_done.connect(self._on_creator_session_done)
        self.calibration_view.finished_to_home.connect(lambda: self.navigate("home"))
        self.gaze_settings_view.home_requested.connect(lambda: self.navigate("home"))
        self.gaze_settings_view.advanced_requested.connect(lambda: self.navigate("settings"))
        self.gaze_settings_view.config_changed.connect(self._on_typing_config_changed)
        self.gaze_settings_view.theme_changed.connect(self.apply_theme)
        self.gaze_settings_view.model_switched.connect(self._switch_model)
        self.insights_view.home_requested.connect(lambda: self.navigate("home"))
        self.history_view.model_retrained.connect(self.reload_model_async)
        self.creator_view.collect_participant_requested.connect(self._start_creator_collect)
        self.creator_view.default_model_rebuilt.connect(self.reload_model_async)
        self.settings_view.settings_saved.connect(self._on_settings_saved)
        self.settings_view.theme_changed.connect(self.apply_theme)
        self.settings_view.model_switched.connect(self._switch_model)
        self.settings_view.camera_changed.connect(self.start_camera_worker)

        self.gaze.gaze_updated.connect(self._on_gaze_updated)
        self.gaze.zone_selected.connect(self._on_gaze_zone_selected)
        self.gaze.rest_woken.connect(self._on_rest_woken)

        self.apply_theme(self.config.theme)
        self.home_view.set_gaze_nav_enabled(self.config.gaze_nav_enabled)
        self.navigate("home")

        # Background initialization (runs concurrently while intro/guide play!)
        self.reload_model_async()
        if self._start_camera_on_boot:
            self._discover_cameras_async()

        # 3-Stage Startup Choreography
        if self._play_intro_on_boot:
            self._start_intro()

    # ── Fullscreen & Window Management ──
    def enter_fullscreen(self) -> None:
        self.shell.set_maximized_style(True)
        self._outer_layout.setContentsMargins(6, 4, 6, 4)
        self.btn_max.setText("❐")
        if self._intro_overlay is not None:
            self._intro_overlay.set_corner_radius(0.0)
        self.showFullScreen()

    def _toggle_maximize(self) -> None:
        if self.isFullScreen() or self.isMaximized():
            self.showNormal()
            self.shell.set_maximized_style(False)
            self._outer_layout.setContentsMargins(12, 10, 12, 10)
            self.btn_max.setText("□")
            if self._intro_overlay is not None:
                self._intro_overlay.set_corner_radius(18.0)
        else:
            self.enter_fullscreen()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F11:
            self._toggle_maximize()
            return
        super().keyPressEvent(event)

    # ── Dynamic Middle / Top Header Docking ──
    def _sync_header_position(self) -> None:
        """
        Place header in the MIDDLE band between top & bottom gaze rows when Eye Control
        is active on Home / Typing / Quick Settings; move it UP to the top in Mouse Mode
        or when inspecting Insights / History / Creator / Settings / About / Calibration.
        """
        use_middle = self._eye_tracking_enabled and (self._active_page in _MIDDLE_HEADER_PAGES)

        if use_middle:
            self._top_header_host.setVisible(False)
            if self._active_page == "home":
                self.home_view.middle_band.setVisible(True)
                self.home_view.middle_header_slot.addWidget(self.header)
            elif self._active_page == "typing":
                self.typing_view.set_middle_docked(True)
                self.typing_view.middle_header_slot.addWidget(self.header)
            elif self._active_page == "gaze_settings":
                self.gaze_settings_view.middle_band.setVisible(True)
                self.gaze_settings_view.middle_header_slot.addWidget(self.header)
        else:
            self._top_header_slot.addWidget(self.header)
            self._top_header_host.setVisible(True)
            self.home_view.middle_band.setVisible(False)
            self.typing_view.set_middle_docked(False)
            self.gaze_settings_view.middle_band.setVisible(True)

    # ── 3-Stage Startup Choreography (Brand Intro -> Guide -> 5..0 Countdown) ──
    def _start_intro(self) -> None:
        self._intro_active = True
        mode = "brand" if self.config.show_onboarding_guide else "full"
        self._intro_overlay = IntroOverlay(self.shell, theme=self.config.theme, mode=mode)
        self._intro_overlay.set_corner_radius(0.0 if (self.isFullScreen() or self.isMaximized()) else 18.0)
        if mode == "brand":
            self._intro_overlay.finished.connect(self._on_brand_intro_finished)
        else:
            self._intro_overlay.finished.connect(self._on_startup_sequence_done)
        self._intro_overlay.start()

    def _on_brand_intro_finished(self) -> None:
        if self._intro_overlay is not None:
            self._intro_overlay.deleteLater()
            self._intro_overlay = None
        self._onboarding_overlay = OnboardingOverlay(self.shell, theme=self.config.theme)
        self._onboarding_overlay.finished.connect(self._on_onboarding_finished)
        self._onboarding_overlay.start()

    def _on_onboarding_finished(self, dont_show_again: bool) -> None:
        if self._onboarding_overlay is not None:
            self._onboarding_overlay.deleteLater()
            self._onboarding_overlay = None

        if dont_show_again:
            self.config.show_onboarding_guide = False
            save_config(self.config)
            self.settings_view.load_from_config()

        # Now play 5 -> 0 Countdown + "Start Typing" reveal!
        self._intro_overlay = IntroOverlay(self.shell, theme=self.config.theme, mode="countdown")
        self._intro_overlay.set_corner_radius(0.0 if (self.isFullScreen() or self.isMaximized()) else 18.0)
        self._intro_overlay.finished.connect(self._on_startup_sequence_done)
        self._intro_overlay.start()

    def _on_startup_sequence_done(self) -> None:
        self._intro_active = False
        if self._intro_overlay is not None:
            self._intro_overlay.deleteLater()
            self._intro_overlay = None
        if self._onboarding_overlay is not None:
            self._onboarding_overlay.deleteLater()
            self._onboarding_overlay = None
        self.gaze.reset_state()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._intro_overlay is not None:
            self._intro_overlay.setGeometry(self.shell.rect())
        if self._onboarding_overlay is not None:
            self._onboarding_overlay.setGeometry(self.shell.rect())
        if self.eye_hold_hud.isVisible():
            self.eye_hold_hud._recenter()

    # ── Theme & Eye Tracking Controls ──
    def apply_theme(self, theme: str) -> None:
        self.config.theme = theme
        self.shell.set_theme(theme)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(theme, self._font_family))
        opti_col = "#111827" if theme == "light" else "#eef2ff"
        blue_col = "#0e86d4" if theme == "light" else "#18a0f8"
        self.b_word.setText(
            f"<span style='color:{opti_col};font-weight:900;font-size:15px'>Opti</span>"
            f"<span style='color:{blue_col};font-weight:900;font-size:15px'>Type</span>"
        )
        self._hdr_sep.setStyleSheet("background: #cbd5e1;" if theme == "light" else "background: #1e2740;")
        self.home_view.set_theme(theme)
        self.typing_view.set_theme(theme)
        self.calibration_view.set_theme(theme)
        self.gaze_settings_view.set_theme(theme)
        self.insights_view.set_theme(theme)
        self.about_view.set_theme(theme)
        self.overlay.set_theme(theme)
        self.eye_hold_hud.set_theme(theme)
        self.btn_theme.setText("☀" if theme == "dark" else "☾")
        self._refresh_eye_toggle_btn()

    def _refresh_eye_toggle_btn(self) -> None:
        on = self._eye_tracking_enabled
        is_light = self.config.theme == "light"
        self.btn_eye_toggle.blockSignals(True)
        self.btn_eye_toggle.setChecked(on)
        self.btn_eye_toggle.blockSignals(False)
        if on:
            fg = "#16a34a" if is_light else "#41cf6e"
            bg = "rgba(22, 163, 74, 0.12)" if is_light else "rgba(65, 207, 110, 0.14)"
            bd = "rgba(22, 163, 74, 0.45)" if is_light else "rgba(65, 207, 110, 0.45)"
            self.btn_eye_toggle.setText("● Eyes On")
        else:
            fg = "#d97706" if is_light else "#facc15"
            bg = "rgba(217, 119, 6, 0.12)" if is_light else "rgba(250, 204, 21, 0.14)"
            bd = "rgba(217, 119, 6, 0.45)" if is_light else "rgba(250, 204, 21, 0.45)"
            self.btn_eye_toggle.setText("○ Eyes Off")
        self.btn_eye_toggle.setStyleSheet(
            f"background: {bg}; color: {fg}; border: 1px solid {bd}; "
            f"border-radius: 11px; padding: 0px 10px; font-weight: 800; font-size: 11px;"
        )

    def _toggle_eye_tracking(self, enabled: bool) -> None:
        self._eye_tracking_enabled = bool(enabled)
        self.gaze.set_paused(not self._eye_tracking_enabled)
        self._refresh_eye_toggle_btn()
        self.home_view.set_gaze_nav_enabled(self._eye_tracking_enabled and self.config.gaze_nav_enabled)
        self._sync_header_position()
        if not self._eye_tracking_enabled:
            self.home_view.on_gaze_update(None, 0.0)
            self.typing_view.on_gaze_update(None, 0.0, 0.0, False)
            self.gaze_settings_view.on_gaze_update(None, 0.0)
            self.insights_view.on_gaze_update(None, 0.0)
            self.calibration_view.on_gaze_update(None, 0.0)
            if self.overlay.isVisible():
                self.overlay.on_gaze_update(None, 0.0, 0.0, False)

    def _toggle_theme(self) -> None:
        nxt = "light" if self.config.theme == "dark" else "dark"
        self.apply_theme(nxt)
        self.settings_view.load_from_config()
        save_config(self.config)

    def _toggle_gaze_nav(self, checked: bool) -> None:
        self.config.gaze_nav_enabled = checked
        save_config(self.config)
        self.home_view.set_gaze_nav_enabled(checked)
        self.settings_view.load_from_config()

    def navigate(self, page: str) -> None:
        if page not in self._views:
            return
        self._active_page = page
        self.stack.setCurrentWidget(self._views[page])

        is_lab = page in _LAB_PAGES
        self.btn_back_home.setVisible(page != "home")
        self.lab_dock.setVisible(is_lab)
        self.btn_tools.setVisible(not is_lab)

        for key, btn in self._lab_buttons.items():
            btn.setProperty("active", key == page)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        self._sync_header_position()

        self.gaze.set_rest_mode(False)
        self.gaze.reset_state()
        if page == "typing":
            self.typing_view.set_resting(False)
            self.typing_view.sync_from_config()
        elif page == "history":
            self.history_view.refresh(self._model_data)
        elif page == "insights":
            self.insights_view.load_charts()
        elif page == "creator":
            self.creator_view.refresh()
        elif page == "calibration":
            self.calibration_view.refresh_intro_summary()
        elif page == "gaze_settings":
            self.gaze_settings_view.refresh_cards()
        elif page == "settings":
            self.settings_view.refresh_models(self._model_data)

    def _handle_home_action(self, target: str) -> None:
        if target == "overlay":
            self.launch_overlay()
        elif target == "quick_cal":
            self.navigate("calibration")
            self.calibration_view.start_session(mode="quick")
        else:
            self.navigate(target)

    def launch_overlay(self) -> None:
        self._was_fullscreen_before_overlay = self.isFullScreen()
        if not self._eye_tracking_enabled:
            self._toggle_eye_tracking(True)
        self.gaze.set_rest_mode(False)
        self.gaze.reset_state()
        self._eyes_closed_elapsed = 0.0
        self._eyes_open_grace = 0.0
        self._eyes_closed_latched = False
        self.typing_view.sync_from_config()
        target_screen = self.screen()
        self.hide()
        self.overlay.open_fullscreen_overlay(screen=target_screen)

    def _on_overlay_closed(self) -> None:
        self.gaze.set_rest_mode(False)
        self.gaze.reset_state()
        self.typing_view.refresh_ui()
        if self._was_fullscreen_before_overlay:
            self.enter_fullscreen()
        else:
            self.show()
        self.raise_()
        self.activateWindow()

    def _on_rest_woken(self) -> None:
        if self.overlay.isVisible():
            self.overlay.set_resting(False)
        elif self._active_page == "typing":
            self.typing_view.set_resting(False)

    def _start_creator_collect(self, participant: str, save_dir: Path, cfg_dict: dict[str, Any]) -> None:
        self.navigate("calibration")
        self.calibration_view.start_session(
            mode="creator",
            participant_name=participant,
            save_dir=save_dir,
            custom_cfg=cfg_dict,
        )

    def _on_creator_session_done(
        self, participant: str, filename: str, report: dict[str, Any], accepted: bool
    ) -> None:
        self.creator_view.on_session_collected(participant, filename, report, accepted)
        self.navigate("creator")

    def _on_typing_config_changed(self) -> None:
        self.gaze.apply_config(self.config)
        save_config(self.config)
        self.settings_view.load_from_config()

    def _on_settings_saved(self, cfg: AppConfig) -> None:
        self.gaze.apply_config(cfg)
        self.typing_view.sync_from_config()
        self.home_view.set_gaze_nav_enabled(self._eye_tracking_enabled and cfg.gaze_nav_enabled)
        if self._camera_worker is not None:
            self._camera_worker.set_blink_threshold(cfg.blink_ear_threshold)

    # ── Background Model & Camera Management ──
    def reload_model_async(self) -> None:
        w = AsyncWorker(lambda: (trainer.load_model(auto_rebuild=True), trainer.load_history()))
        w.completed.connect(self._on_model_loaded)
        w.failed.connect(lambda err: self.st_live.setText(f"● Model error: {err}"))
        self._init_workers.append(w)
        w.start()

    def _on_model_loaded(self, payload: Any) -> None:
        model_data, history = payload
        self._model_data = model_data
        self.gaze.set_model(model_data)
        self.home_view.update_model_status(model_data, history)
        self.gaze_settings_view.update_model_info(model_data)
        self.settings_view.refresh_models(model_data)
        if model_data:
            self.config.model_key = str(model_data.get("model_key", self.config.model_key))
            acc = float(model_data.get("accuracy", 0.0))
            short = trainer.MODEL_CONFIGS.get(self.config.model_key, {}).get("short", self.config.model_key)
            self._model_badge = f"{short} {acc:.0%}"
        else:
            self._model_badge = "Untrained"
        self._refresh_live_status("Standby", "#22d3ee")

    def _refresh_live_status(self, cam_text: str, color: str) -> None:
        mb = getattr(self, "_model_badge", "")
        txt = f"● {cam_text}" + (f"  ·  {mb}" if mb else "")
        self.st_live.setText(txt)
        self.st_live.setStyleSheet(f"font-size: 11px; color: {color}; font-weight: 700; margin-left: 4px;")

    def _switch_model(self, model_key: str) -> None:
        self._refresh_live_status(f"Loading {model_key}...", "#facc15")
        w = AsyncWorker(lambda: (trainer.switch_model(model_key), trainer.load_history()))
        w.completed.connect(self._on_model_loaded)
        self._init_workers.append(w)
        w.start()

    def _discover_cameras_async(self) -> None:
        w = AsyncWorker(detect_cameras)
        w.completed.connect(self._on_cameras_discovered)
        w.failed.connect(lambda _err: self._refresh_live_status("No Camera", "#f87171"))
        self._init_workers.append(w)
        w.start()

    def _on_cameras_discovered(self, cams: list[CameraInfo]) -> None:
        self._cameras = cams
        self.settings_view.set_cameras(cams)
        if not cams:
            self._refresh_live_status("No Camera", "#f87171")
            return

        valid_indices = [c.index for c in cams]
        if self.config.camera_index not in valid_indices:
            self.config.camera_index = cams[0].index
            save_config(self.config)
            self.settings_view.set_cameras(cams)

        self.start_camera_worker(self.config.camera_index)

    def start_camera_worker(self, cam_idx: int) -> None:
        if self._camera_worker is not None:
            self._camera_worker.stop()
            self._camera_worker = None

        worker = CameraWorker(
            camera_index=cam_idx,
            blink_ear_threshold=self.config.blink_ear_threshold,
        )
        worker.frame_ready.connect(self._on_frame_ready)
        worker.status_changed.connect(self._on_camera_status)
        worker.error_occurred.connect(self._on_camera_error)
        self._camera_worker = worker
        worker.start()

    def _on_camera_status(self, status: str) -> None:
        col = "#41cf6e" if "active" in status.lower() else "#facc15"
        self._refresh_live_status("Tracking" if "active" in status.lower() else status, col)

    def _on_camera_error(self, msg: str) -> None:
        self._refresh_live_status(msg, "#f87171")

    def _update_eye_close_gesture(self, packet: FramePacket) -> bool:
        """
        Hands-free 5-second eyes-closed gesture:
        Keep both eyes closed for 5 seconds to toggle between Eye Mode (Eyes On)
        and Mouse/Paused Mode (Eyes Off). Returns True while actively holding (>0.7s).
        """
        now = packet.timestamp if packet.timestamp > 0 else time.perf_counter()
        dt = (
            min(0.2, now - self._last_gesture_ts)
            if (self._last_gesture_ts > 0 and now > self._last_gesture_ts)
            else 0.033
        )
        self._last_gesture_ts = now

        if packet.face_detected and packet.is_blinking:
            self._eyes_open_grace = 0.0
            if self._eyes_closed_latched:
                return True
            self._eyes_closed_elapsed += dt
            if self._eyes_closed_elapsed >= _EYE_HOLD_TRIGGER_SEC:
                self._eyes_closed_latched = True
                self._eyes_closed_elapsed = 0.0
                if self.overlay.isVisible():
                    new_rest = not self.overlay._resting
                    self.overlay.set_resting(new_rest)
                    self.overlay.eye_hold_hud.show_toggled(not new_rest)
                else:
                    new_state = not self._eye_tracking_enabled
                    self._toggle_eye_tracking(new_state)
                    self.eye_hold_hud.show_toggled(new_state)
                return True
            if self._eyes_closed_elapsed >= _EYE_HOLD_SHOW_DELAY:
                prog = (self._eyes_closed_elapsed - _EYE_HOLD_SHOW_DELAY) / (
                    _EYE_HOLD_TRIGGER_SEC - _EYE_HOLD_SHOW_DELAY
                )
                rem = _EYE_HOLD_TRIGGER_SEC - self._eyes_closed_elapsed
                if self.overlay.isVisible():
                    self.overlay.eye_hold_hud.show_progress(
                        prog, rem, will_pause=not self.overlay._resting
                    )
                else:
                    self.eye_hold_hud.show_progress(prog, rem, will_pause=self._eye_tracking_enabled)
                return True
            return False

        # Eyes open (or face lost)
        if self._eyes_closed_elapsed > 0.0 or self._eyes_closed_latched:
            self._eyes_open_grace += dt
            if self._eyes_open_grace >= _EYE_OPEN_GRACE_SEC or not packet.face_detected:
                self._eyes_closed_elapsed = 0.0
                self._eyes_open_grace = 0.0
                self._eyes_closed_latched = False
                self.eye_hold_hud.hide_progress()
                self.overlay.eye_hold_hud.hide_progress()
        return False

    def _on_frame_ready(self, packet: FramePacket) -> None:
        if self._intro_active:
            return

        # Skip 5s pause gesture ONLY during active calibration sample recording
        cal_recording = (
            not self.overlay.isVisible()
            and self._active_page == "calibration"
            and not self.calibration_view.is_gaze_interactive()
        )
        if not cal_recording:
            self._update_eye_close_gesture(packet)

        # Desktop Overlay ALWAYS owns camera & gaze frames whenever open
        # (including when launched directly from Home, Quick Settings, or Insights!)
        if self.overlay.isVisible():
            self.overlay.on_frame(packet)
            if self._eye_tracking_enabled:
                self.gaze.process_packet(packet)
            return

        if not self._eye_tracking_enabled:
            if self._active_page == "home":
                self.home_view.on_frame(packet)
            elif self._active_page == "typing":
                self.typing_view.on_frame(packet)
            elif self._active_page == "gaze_settings":
                self.gaze_settings_view.on_frame(packet)
            elif self._active_page == "calibration" and not self.calibration_view.is_gaze_interactive():
                self.calibration_view.on_frame(packet)
            return

        if self._active_page == "calibration":
            if self.calibration_view.is_gaze_interactive():
                if self.config.gaze_nav_enabled:
                    self.gaze.process_packet(packet)
            else:
                self.calibration_view.on_frame(packet)
            return

        if self._active_page == "home":
            self.home_view.on_frame(packet)
            if self.config.gaze_nav_enabled:
                self.gaze.process_packet(packet)
            return

        if self._active_page == "gaze_settings":
            self.gaze_settings_view.on_frame(packet)
            if self.config.gaze_nav_enabled:
                self.gaze.process_packet(packet)
            return

        if self._active_page == "insights":
            if self.config.gaze_nav_enabled:
                self.gaze.process_packet(packet)
            return

        if self._active_page == "typing":
            self.typing_view.on_frame(packet)
            self.gaze.process_packet(packet)

    def _on_gaze_updated(self, zone: str | None, conf: float, progress: float, blinking: bool) -> None:
        if self.overlay.isVisible():
            self.overlay.on_gaze_update(zone, conf, progress, blinking)
        elif self._active_page == "typing":
            self.typing_view.on_gaze_update(zone, conf, progress, blinking)
        elif self._active_page == "home" and self.config.gaze_nav_enabled:
            self.home_view.on_gaze_update(zone, progress)
        elif self._active_page == "gaze_settings" and self.config.gaze_nav_enabled:
            self.gaze_settings_view.on_gaze_update(zone, progress)
        elif self._active_page == "insights" and self.config.gaze_nav_enabled:
            self.insights_view.on_gaze_update(zone, progress)
        elif self._active_page == "calibration" and self.calibration_view.is_gaze_interactive():
            self.calibration_view.on_gaze_update(zone, progress)

    def _on_gaze_zone_selected(self, zone: str) -> None:
        if self.overlay.isVisible():
            self.overlay.handle_zone_selection(zone)
        elif self._active_page == "typing":
            self.typing_view.handle_zone_selection(zone)
        elif self._active_page == "home" and self.config.gaze_nav_enabled:
            self.home_view.trigger_zone(zone)
        elif self._active_page == "gaze_settings" and self.config.gaze_nav_enabled:
            self.gaze_settings_view.trigger_zone(zone)
        elif self._active_page == "insights" and self.config.gaze_nav_enabled:
            self.insights_view.trigger_zone(zone)
        elif self._active_page == "calibration" and self.calibration_view.is_gaze_interactive():
            self.calibration_view.trigger_zone(zone)

    def closeEvent(self, event: Any) -> None:
        if self._intro_overlay is not None:
            self._intro_overlay._timer.stop()
            self._intro_overlay.hide()
            self._intro_overlay = None
        if self._onboarding_overlay is not None:
            self._onboarding_overlay.visual.stop()
            self._onboarding_overlay.hide()
            self._onboarding_overlay = None
        if self._camera_worker is not None:
            self._camera_worker.stop()
        if self.overlay.isVisible():
            self.overlay._closing_intentionally = True
            self.overlay.close()
        sub_workers = [
            *self._init_workers,
            self.calibration_view._worker,
            self.history_view._worker,
            self.insights_view._worker,
            self.creator_view._worker,
            self.settings_view._cam_worker,
        ]
        for w in sub_workers:
            if w is not None and w.isRunning():
                w.wait(10_000)
        save_config(self.config)
        super().closeEvent(event)
