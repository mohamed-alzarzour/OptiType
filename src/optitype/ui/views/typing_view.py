"""
Edge-Locked Spatial Gaze Typing View — OptiType v8.0
====================================================
In Eye Control Mode:
  - TL, TM, TR sit flush against the TOP edge of the fullscreen display
  - Header + Floating Text Capsule sit together in the MIDDLE band
  - BL, BM, BR sit flush against the BOTTOM edge of the fullscreen display

In Mouse Mode (Eyes Off):
  - MainWindow moves the header to the top, and the text capsule docks right
    beneath the top header for comfortable mouse usage.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optitype.config import AppConfig
from optitype.core.camera import FramePacket
from optitype.core.keyboard_layout import LAYOUT_LABELS, KeyEvent, TypingEngine
from optitype.core.keystroke_injector import KeystrokeInjector
from optitype.core.predictor import WordPredictor
from optitype.ui.widgets import GazeZoneCard, MiniEyeIndicator

_LAYOUT_CYCLE = ("en_frequency", "en_alpha", "tr_frequency")
_SPEED_CYCLE = ((1.0, "Fast 1.0s"), (1.4, "Normal 1.4s"), (2.0, "Relaxed 2.0s"))


class TypingView(QWidget):
    """Edge-locked 6-zone spatial keyboard with dynamic middle/top header & text dock."""

    overlay_requested = Signal()
    home_requested = Signal()
    config_changed = Signal()
    rest_toggled = Signal(bool)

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
        self._middle_docked = True
        self._zones: dict[str, GazeZoneCard] = {}
        self._suggestion_btns: list[QPushButton] = []

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)
        self._toast_text = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(10)

        # ── TOP CAPSULE SLOT (used ONLY when Mouse Mode moves header to top!) ──
        self.top_capsule_host = QWidget()
        self.top_capsule_slot = QVBoxLayout(self.top_capsule_host)
        self.top_capsule_slot.setContentsMargins(0, 0, 0, 0)
        self.top_capsule_slot.setSpacing(0)
        self.top_capsule_host.setVisible(False)
        root.addWidget(self.top_capsule_host)

        # ── TOP EDGE ROW (TL · TM · TR) ──
        top_row = QHBoxLayout()
        top_row.setSpacing(14)
        for zone in ("TL", "TM", "TR"):
            card = GazeZoneCard(zone, theme=self._config.theme)
            card.clicked.connect(self._on_card_clicked)
            self._zones[zone] = card
            top_row.addWidget(card, 1)
        root.addLayout(top_row, 1)

        # ── MIDDLE BAND (Header + Text Capsule sit here in Eye Mode!) ──
        self.middle_band = QFrame()
        self.middle_band.setObjectName("GlassCard")
        mid_lay = QVBoxLayout(self.middle_band)
        mid_lay.setContentsMargins(10, 6, 10, 6)
        mid_lay.setSpacing(6)

        self.middle_header_slot = QVBoxLayout()
        self.middle_header_slot.setContentsMargins(0, 0, 0, 0)
        self.middle_header_slot.setSpacing(0)
        mid_lay.addLayout(self.middle_header_slot)

        self.middle_capsule_slot = QVBoxLayout()
        self.middle_capsule_slot.setContentsMargins(0, 0, 0, 0)
        self.middle_capsule_slot.setSpacing(0)
        mid_lay.addLayout(self.middle_capsule_slot)

        root.addWidget(self.middle_band)

        # Build the single reusable Floating Text Capsule
        self.capsule = QFrame()
        self.capsule.setObjectName("SubCard")
        self.capsule.setFixedHeight(56)
        cap_lay = QHBoxLayout(self.capsule)
        cap_lay.setContentsMargins(16, 6, 12, 6)
        cap_lay.setSpacing(10)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Look at any edge zone to type with your eyes...")
        self.output_edit.setStyleSheet(
            "font-size: 20px; font-weight: 800; background: transparent; border: none; padding: 2px 4px;"
        )
        self.output_edit.textEdited.connect(self._on_manual_text_edit)
        cap_lay.addWidget(self.output_edit, 1)

        for i in range(3):
            btn = QPushButton("")
            btn.setObjectName("SuggestionChip")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setVisible(False)
            btn.clicked.connect(lambda _c=False, idx=i: self._accept_suggestion_idx(idx))
            self._suggestion_btns.append(btn)
            cap_lay.addWidget(btn)

        self.mode_pill = QLabel("")
        self.mode_pill.setFixedHeight(28)
        self.mode_pill.setVisible(False)
        cap_lay.addWidget(self.mode_pill)

        self.eye_lens = MiniEyeIndicator(size=32)
        cap_lay.addWidget(self.eye_lens)

        # Dock capsule in middle by default (Eye Mode)
        self.middle_capsule_slot.addWidget(self.capsule)

        # ── BOTTOM EDGE ROW (BL · BM · BR) ──
        bot_row = QHBoxLayout()
        bot_row.setSpacing(14)
        for zone in ("BL", "BM", "BR"):
            card = GazeZoneCard(zone, theme=self._config.theme)
            card.clicked.connect(self._on_card_clicked)
            self._zones[zone] = card
            bot_row.addWidget(card, 1)
        root.addLayout(bot_row, 1)

        self.refresh_ui()

    def set_middle_docked(self, middle: bool) -> None:
        """Move text capsule into the middle band (Eye Mode) or top bar (Mouse Mode)."""
        self._middle_docked = bool(middle)
        if middle:
            self.middle_capsule_slot.addWidget(self.capsule)
            self.capsule.setObjectName("SubCard")
            self.middle_band.setVisible(True)
            self.top_capsule_host.setVisible(False)
        else:
            self.top_capsule_slot.addWidget(self.capsule)
            self.capsule.setObjectName("GlassCard")
            self.top_capsule_host.setVisible(True)
            self.middle_band.setVisible(False)
        self.capsule.style().unpolish(self.capsule)
        self.capsule.style().polish(self.capsule)

    def set_theme(self, theme: str) -> None:
        for z in self._zones.values():
            z.set_theme(theme)

    def sync_from_config(self) -> None:
        self._engine.set_layout(self._config.keyboard_layout)
        self._predictor.set_language("tr" if self._config.keyboard_layout.startswith("tr") else "en")
        self.eye_lens.setVisible(self._config.show_camera_hud)
        self.refresh_ui()

    def set_resting(self, resting: bool) -> None:
        self._resting = resting
        self.rest_toggled.emit(resting)
        self.refresh_ui()

    def _show_toast(self, text: str, duration_ms: int = 2000) -> None:
        self._toast_text = text
        self._update_mode_pill()
        self._toast_timer.start(duration_ms)

    def _clear_toast(self) -> None:
        self._toast_text = ""
        self._update_mode_pill()

    def _on_manual_text_edit(self, text: str) -> None:
        self._engine.typed_text = text
        self.refresh_ui(update_edit=False)

    def _on_card_clicked(self, zone: str) -> None:
        if self._resting:
            if zone == "BM":
                self.set_resting(False)
            return
        self.handle_zone_selection(zone)

    def _accept_suggestion_idx(self, idx: int) -> None:
        if self._resting:
            return
        if idx < len(self._engine.suggestions):
            ev = self._engine.apply_word(self._engine.suggestions[idx])
            self._handle_key_event(ev)

    def handle_zone_selection(self, zone: str) -> None:
        if self._resting:
            return
        ev = self._engine.select_zone(zone)
        self._handle_key_event(ev)

    def _cycle_layout(self) -> None:
        cur = self._config.keyboard_layout
        nxt_idx = (_LAYOUT_CYCLE.index(cur) + 1) % len(_LAYOUT_CYCLE) if cur in _LAYOUT_CYCLE else 0
        self._config.keyboard_layout = _LAYOUT_CYCLE[nxt_idx]
        self._engine.set_layout(self._config.keyboard_layout)
        self._predictor.set_language("tr" if self._config.keyboard_layout.startswith("tr") else "en")
        self.config_changed.emit()
        self._show_toast(LAYOUT_LABELS.get(self._config.keyboard_layout, self._config.keyboard_layout))

    def _cycle_speed(self) -> None:
        cur = self._config.dwell_time
        nxt = _SPEED_CYCLE[0]
        for i, (val, _lbl) in enumerate(_SPEED_CYCLE):
            if abs(cur - val) < 0.25:
                nxt = _SPEED_CYCLE[(i + 1) % len(_SPEED_CYCLE)]
                break
        self._config.dwell_time = nxt[0]
        self.config_changed.emit()
        self._show_toast(f"Dwell · {nxt[1]}")

    def _handle_key_event(self, ev: KeyEvent) -> None:
        if ev.kind == "app":
            if ev.value == "HOME":
                self.home_requested.emit()
                return
            if ev.value == "OVERLAY":
                self.overlay_requested.emit()
                return
            if ev.value == "REST":
                self.set_resting(True)
                return
            if ev.value == "LAYOUT":
                self._cycle_layout()
            elif ev.value == "SPEED":
                self._cycle_speed()
        elif ev.kind == "copy":
            cb = QApplication.clipboard()
            if cb:
                cb.setText(self._engine.typed_text)
            self._show_toast("Copied")
        elif ev.kind in ("char", "word"):
            if ev.value.endswith(" "):
                self._predictor.learn_from_text(self._engine.typed_text)
            if self._config.enable_os_typing and self._injector.is_available:
                self._injector.type_text(ev.value)
            if self._config.auto_copy_clipboard:
                cb = QApplication.clipboard()
                if cb:
                    cb.setText(self._engine.typed_text)
        elif ev.kind == "backspace":
            if self._config.enable_os_typing and self._injector.is_available:
                self._injector.send_backspace()
        elif ev.kind == "enter":
            self._predictor.learn_from_text(self._engine.typed_text)
            if self._config.enable_os_typing and self._injector.is_available:
                self._injector.send_enter()
        self.refresh_ui()

    def _update_mode_pill(self) -> None:
        if self._resting:
            self.mode_pill.setText("RESTING")
            self.mode_pill.setStyleSheet(
                "font-size: 10.5px; font-weight: 800; padding: 4px 11px; border-radius: 11px;"
                "background: rgba(250, 204, 21, 0.16); color: #facc15; border: 1px solid rgba(250,204,21,0.45);"
            )
            self.mode_pill.setVisible(True)
            return

        if self._toast_text:
            self.mode_pill.setText(self._toast_text)
            self.mode_pill.setStyleSheet(
                "font-size: 10.5px; font-weight: 800; padding: 4px 11px; border-radius: 11px;"
                "background: rgba(65, 207, 110, 0.16); color: #41cf6e; border: 1px solid rgba(65,207,110,0.45);"
            )
            self.mode_pill.setVisible(True)
            return

        if self._engine.mode == "GROUP":
            self.mode_pill.setVisible(False)
            return

        mode_map = {
            "CHAR": ("PICK LETTER", "#41cf6e", "rgba(65, 207, 110, 0.14)"),
            "MORE": ("MORE", "#facc15", "rgba(250, 204, 21, 0.14)"),
            "SUBCHAR": ("SELECT", "#22d3ee", "rgba(24, 160, 248, 0.14)"),
            "PREDICT": ("WORDS", "#41cf6e", "rgba(65, 207, 110, 0.14)"),
        }
        label, fg, bg = mode_map.get(self._engine.mode, ("", "#22d3ee", "rgba(24,160,248,0.14)"))
        if label:
            self.mode_pill.setText(label)
            self.mode_pill.setStyleSheet(
                f"font-size: 10.5px; font-weight: 800; padding: 4px 11px; border-radius: 11px;"
                f"background: {bg}; color: {fg}; border: 1px solid {fg};"
            )
            self.mode_pill.setVisible(True)
        else:
            self.mode_pill.setVisible(False)

    def refresh_ui(self, update_edit: bool = True) -> None:
        text = self._engine.typed_text
        if update_edit:
            self.output_edit.setText(text)
            self.output_edit.setCursorPosition(len(text))

        suggestions = (
            self._predictor.suggest(text, limit=5) if self._config.enable_word_prediction else []
        )
        self._engine.set_suggestions(suggestions)

        for i, btn in enumerate(self._suggestion_btns):
            if not self._resting and i < len(suggestions) and text.strip():
                btn.setText(suggestions[i])
                btn.setVisible(True)
            else:
                btn.setVisible(False)

        if self._resting:
            for z, card in self._zones.items():
                if z == "BM":
                    card.set_dimmed(False)
                    card.set_content(
                        title="Resume Eyes",
                        subtitle="Hold gaze here to wake up",
                        accent="success",
                    )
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

        self._update_mode_pill()

    def on_frame(self, packet: FramePacket) -> None:
        self.eye_lens.update_telemetry(
            packet.face_rgb,
            packet.face_detected,
            packet.is_blinking,
            packet.fps,
        )

    def on_gaze_update(self, zone: str | None, conf: float, progress: float, blinking: bool) -> None:
        for z, card in self._zones.items():
            if self._resting:
                card.set_gaze_state(z == "BM" and zone == "BM", progress if z == "BM" else 0.0)
            else:
                card.set_gaze_state(z == zone, progress if z == zone else 0.0)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not self.output_edit.hasFocus():
            self.set_resting(not self._resting)
            return
        if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal) and not self.output_edit.hasFocus():
            self._config.dwell_time = round(max(0.4, self._config.dwell_time - 0.1), 1)
            self.config_changed.emit()
            self._show_toast(f"Dwell · {self._config.dwell_time:.1f}s")
            return
        if event.key() == Qt.Key.Key_Minus and not self.output_edit.hasFocus():
            self._config.dwell_time = round(min(4.0, self._config.dwell_time + 0.1), 1)
            self.config_changed.emit()
            self._show_toast(f"Dwell · {self._config.dwell_time:.1f}s")
            return
        super().keyPressEvent(event)
