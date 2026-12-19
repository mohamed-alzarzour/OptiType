"""
Edge-Locked Translucent Desktop Overlay — OptiType v8.0
=======================================================
Top 3 translucent gaze zones (TL, TM, TR) flush with the TOP desktop edge;
bottom 3 zones (BL, BM, BR) flush with the BOTTOM desktop edge;
slim translucent preview bar sits right in the middle band!
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optitype.config import AppConfig
from optitype.core.camera import FramePacket
from optitype.core.keyboard_layout import KeyEvent, TypingEngine
from optitype.core.keystroke_injector import KeystrokeInjector
from optitype.core.predictor import WordPredictor
from optitype.ui.widgets import EyeHoldHud, GazeZoneCard, MiniEyeIndicator


class DesktopOverlayWindow(QWidget):
    """Edge-locked translucent fullscreen overlay for 100% hands-free desktop typing."""

    closed_to_main = Signal()
    home_requested = Signal()
    rest_toggled = Signal(bool)
    config_changed = Signal()

    def __init__(
        self,
        config: AppConfig,
        engine: TypingEngine,
        predictor: WordPredictor,
        injector: KeystrokeInjector,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._engine = engine
        self._predictor = predictor
        self._injector = injector
        self._resting = False
        self._face_detected = False
        self._closing_intentionally = False
        self._zones: dict[str, GazeZoneCard] = {}

        self.setWindowTitle("OptiType Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowOpacity(self._config.overlay_opacity)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(10)

        # ── TOP EDGE ROW (TL · TM · TR) ──
        top_row = QHBoxLayout()
        top_row.setSpacing(14)
        for zone in ("TL", "TM", "TR"):
            card = GazeZoneCard(zone, theme=self._config.theme, translucent=True)
            card.clicked.connect(self._on_card_clicked)
            self._zones[zone] = card
            top_row.addWidget(card, 1)
        root.addLayout(top_row, 1)

        # ── SLIM MIDDLE TRANSLUCENT PREVIEW STRIP (44px) ──
        bar = QFrame()
        bar.setFixedHeight(44)
        bar.setStyleSheet(
            "QFrame { background: rgba(8, 12, 22, 205); border: 1px solid rgba(45, 59, 94, 175); border-radius: 15px; }"
        )
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(10, 4, 10, 4)
        bar_lay.setSpacing(10)

        self.mini_eye = MiniEyeIndicator(size=28)
        bar_lay.addWidget(self.mini_eye)

        self.preview_lbl = QLabel("")
        self.preview_lbl.setStyleSheet(
            "font-size: 16px; font-weight: 800; color: #eef2ff; background: transparent; border: none;"
        )
        bar_lay.addWidget(self.preview_lbl, 1)

        self.gaze_lbl = QLabel("● Tracking")
        self.gaze_lbl.setStyleSheet(
            "font-weight: 800; color: #22d3ee; font-size: 11.5px; background: transparent; border: none;"
        )
        bar_lay.addWidget(self.gaze_lbl)

        exit_btn = QPushButton("×")
        exit_btn.setObjectName("WinCloseBtn")
        exit_btn.setFixedSize(20, 20)
        exit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        exit_btn.setToolTip("Return to OptiType")
        exit_btn.clicked.connect(self._close_overlay)
        bar_lay.addWidget(exit_btn)

        root.addWidget(bar)

        # ── BOTTOM EDGE ROW (BL · BM · BR) ──
        bot_row = QHBoxLayout()
        bot_row.setSpacing(14)
        for zone in ("BL", "BM", "BR"):
            card = GazeZoneCard(zone, theme=self._config.theme, translucent=True)
            card.clicked.connect(self._on_card_clicked)
            self._zones[zone] = card
            bot_row.addWidget(card, 1)
        root.addLayout(bot_row, 1)

        self.eye_hold_hud = EyeHoldHud(self, theme=self._config.theme)
        self.refresh_ui()

    def open_fullscreen_overlay(self, screen: Any = None) -> None:
        self._resting = False
        self._closing_intentionally = False
        self.eye_hold_hud.hide()
        target_screen = screen or QApplication.primaryScreen()
        if target_screen is not None:
            self.setGeometry(target_screen.geometry())
        self.setWindowOpacity(self._config.overlay_opacity)
        for card in self._zones.values():
            card.set_gaze_state(False, 0.0)
        self.refresh_ui()
        self.show()

    def set_theme(self, theme: str) -> None:
        for z in self._zones.values():
            z.set_theme(theme)
        self.eye_hold_hud.set_theme(theme)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self.eye_hold_hud.isVisible():
            self.eye_hold_hud._recenter()

    def set_resting(self, resting: bool) -> None:
        self._resting = resting
        self.rest_toggled.emit(resting)
        self.refresh_ui()

    def _close_overlay(self) -> None:
        if self._closing_intentionally:
            return
        self._closing_intentionally = True
        self._resting = False
        self.eye_hold_hud.hide()
        self.hide()
        self.closed_to_main.emit()

    def closeEvent(self, event: Any) -> None:
        if not self._closing_intentionally and self.isVisible():
            self._closing_intentionally = True
            self._resting = False
            self.eye_hold_hud.hide()
            self.closed_to_main.emit()
        super().closeEvent(event)

    def on_frame(self, packet: FramePacket) -> None:
        """Update live camera lens and face-lock indicator inside Desktop Overlay."""
        if not self.isVisible():
            return
        self._face_detected = packet.face_detected
        self.mini_eye.update_telemetry(
            packet.face_rgb,
            packet.face_detected,
            packet.is_blinking,
            packet.fps,
        )
        if not packet.face_detected and not self._resting:
            self.gaze_lbl.setText("● No Face")
            self.gaze_lbl.setStyleSheet(
                "font-weight: 800; color: #f87171; font-size: 11.5px; background: transparent; border: none;"
            )

    def _on_card_clicked(self, zone: str) -> None:
        if self._resting:
            if zone == "BM":
                self.set_resting(False)
            return
        self.handle_zone_selection(zone)

    def handle_zone_selection(self, zone: str) -> None:
        if self._resting or not self.isVisible():
            return
        ev = self._engine.select_zone(zone)
        self._dispatch_event(ev)

    def _dispatch_event(self, ev: KeyEvent) -> None:
        if ev.kind == "app":
            if ev.value == "OVERLAY":
                self._close_overlay()
                return
            if ev.value == "HOME":
                self._close_overlay()
                self.home_requested.emit()
                return
            if ev.value == "REST":
                self.set_resting(True)
                return
            if ev.value == "LAYOUT":
                order = ("en_frequency", "en_alpha", "tr_frequency")
                idx = (order.index(self._config.keyboard_layout) + 1) % len(order) if self._config.keyboard_layout in order else 0
                self._config.keyboard_layout = order[idx]
                self._engine.set_layout(self._config.keyboard_layout)
                self._predictor.set_language("tr" if self._config.keyboard_layout.startswith("tr") else "en")
                self.config_changed.emit()
            elif ev.value == "SPEED":
                speeds = (1.0, 1.4, 2.0)
                nxt = speeds[0]
                for i, v in enumerate(speeds):
                    if abs(self._config.dwell_time - v) < 0.25:
                        nxt = speeds[(i + 1) % len(speeds)]
                        break
                self._config.dwell_time = nxt
                self.config_changed.emit()
        elif ev.kind in ("char", "word"):
            if ev.value.endswith(" "):
                self._predictor.learn_from_text(self._engine.typed_text)
            if self._injector.is_available:
                self._injector.type_text(ev.value)
            if self._config.auto_copy_clipboard:
                cb = QApplication.clipboard()
                if cb:
                    cb.setText(self._engine.typed_text)
        elif ev.kind == "backspace":
            if self._injector.is_available:
                self._injector.send_backspace()
        elif ev.kind == "enter":
            if self._injector.is_available:
                self._injector.send_enter()
        elif ev.kind == "copy":
            cb = QApplication.clipboard()
            if cb:
                cb.setText(self._engine.typed_text)
        self.refresh_ui()

    def refresh_ui(self) -> None:
        tail = self._engine.typed_text[-56:] if self._engine.typed_text else "Look at any edge zone to type into the active app..."
        self.preview_lbl.setText(tail + (" |" if self._engine.typed_text else ""))

        suggestions = (
            self._predictor.suggest(self._engine.typed_text, limit=5)
            if self._config.enable_word_prediction
            else []
        )
        self._engine.set_suggestions(suggestions)

        if self._resting:
            for z, card in self._zones.items():
                if z == "BM":
                    card.set_dimmed(False)
                    card.set_content(title="Resume Eyes", subtitle="Hold gaze here to wake up", accent="success")
                else:
                    card.set_dimmed(True)
                    card.set_gaze_state(False, 0.0)
                    card.set_content(title="", subtitle="", items=None, accent="muted")
        else:
            displays = self._engine.get_zone_displays()
            for z, disp in displays.items():
                self._zones[z].set_dimmed(False)
                self._zones[z].set_content(
                    title=disp.title,
                    subtitle=disp.subtitle,
                    items=disp.items,
                    accent=disp.accent,
                )

    def on_gaze_update(self, zone: str | None, conf: float, progress: float, blinking: bool) -> None:
        if not self.isVisible():
            return
        if self._resting:
            self.gaze_lbl.setText("● RESTING · Look BM to wake")
            self.gaze_lbl.setStyleSheet(
                "font-weight: 800; color: #facc15; font-size: 11.5px; background: transparent; border: none;"
            )
        elif not self._face_detected and zone is None:
            self.gaze_lbl.setText("● No Face")
            self.gaze_lbl.setStyleSheet(
                "font-weight: 800; color: #f87171; font-size: 11.5px; background: transparent; border: none;"
            )
        elif zone:
            self.gaze_lbl.setText(f"● {zone} {conf:.0%}" + (" · BLINK" if blinking else ""))
            self.gaze_lbl.setStyleSheet(
                "font-weight: 800; color: #41cf6e; font-size: 11.5px; background: transparent; border: none;"
            )
        else:
            self.gaze_lbl.setText("● Tracking" + (" · BLINK" if blinking else ""))
            self.gaze_lbl.setStyleSheet(
                "font-weight: 800; color: #22d3ee; font-size: 11.5px; background: transparent; border: none;"
            )
        for z, card in self._zones.items():
            if self._resting:
                card.set_gaze_state(z == "BM" and zone == "BM", progress if z == "BM" else 0.0)
            else:
                card.set_gaze_state(z == zone, progress if z == zone else 0.0)
