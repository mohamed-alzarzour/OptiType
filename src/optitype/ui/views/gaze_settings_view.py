"""
Edge-Locked 100% Hands-Free Quick Settings View — OptiType v8.0
===============================================================
Top 3 cards (TL, TM, TR) flush at top edge; bottom 3 cards (BL, BM, BR) flush
at bottom edge; global header docks cleanly in the middle band in Eye Mode.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optitype.config import AppConfig, save_config
from optitype.core.camera import FramePacket
from optitype.core.keyboard_layout import LAYOUT_LABELS
from optitype.ml import trainer
from optitype.ui.widgets import GazeZoneCard, MiniEyeIndicator

_LAYOUT_ORDER = ("en_frequency", "en_alpha", "tr_frequency")
_SPEED_TIERS = ((1.0, "Fast · 1.0s"), (1.4, "Normal · 1.4s"), (2.0, "Relaxed · 2.0s"))


class GazeSettingsView(QWidget):
    """Edge-locked 6-zone hands-free Quick Settings screen."""

    home_requested = Signal()
    advanced_requested = Signal()
    config_changed = Signal()
    theme_changed = Signal(str)
    model_switched = Signal(str)

    def __init__(self, config: AppConfig, parent: Any = None) -> None:
        super().__init__(parent)
        self._config = config
        self._model_accs: dict[str, float] = {}
        self._cards: dict[str, GazeZoneCard] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(10)

        # ── TOP EDGE ROW (TL · TM · TR) ──
        top_row = QHBoxLayout()
        top_row.setSpacing(14)
        for zone in ("TL", "TM", "TR"):
            card = GazeZoneCard(zone, theme=self._config.theme)
            card.clicked.connect(self.trigger_zone)
            self._cards[zone] = card
            top_row.addWidget(card, 1)
        root.addLayout(top_row, 1)

        # ── MIDDLE CONTROL BAND ──
        self.middle_band = QFrame()
        self.middle_band.setObjectName("GlassCard")
        mid_lay = QVBoxLayout(self.middle_band)
        mid_lay.setContentsMargins(10, 6, 10, 6)
        mid_lay.setSpacing(4)

        self.middle_header_slot = QVBoxLayout()
        self.middle_header_slot.setContentsMargins(0, 0, 0, 0)
        self.middle_header_slot.setSpacing(0)
        mid_lay.addLayout(self.middle_header_slot)

        whisper = QHBoxLayout()
        whisper.setContentsMargins(6, 0, 6, 0)
        whisper.setSpacing(10)
        self.eye_lens = MiniEyeIndicator(size=28)
        prompt = QLabel("Quick Settings  ·  Look at any edge card to adjust, or look at Home to return")
        prompt.setStyleSheet("font-size: 12.5px; font-weight: 600; color: #9aa6c4;")
        btn_adv = QPushButton("Advanced (Mouse)  ↗")
        btn_adv.setObjectName("GhostBtn")
        btn_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_adv.clicked.connect(self.advanced_requested.emit)
        whisper.addWidget(self.eye_lens)
        whisper.addWidget(prompt)
        whisper.addStretch(1)
        whisper.addWidget(btn_adv)
        mid_lay.addLayout(whisper)

        root.addWidget(self.middle_band)

        # ── BOTTOM EDGE ROW (BL · BM · BR) ──
        bot_row = QHBoxLayout()
        bot_row.setSpacing(14)
        for zone in ("BL", "BM", "BR"):
            card = GazeZoneCard(zone, theme=self._config.theme)
            card.clicked.connect(self.trigger_zone)
            self._cards[zone] = card
            bot_row.addWidget(card, 1)
        root.addLayout(bot_row, 1)

        self.refresh_cards()

    def set_theme(self, theme: str) -> None:
        for card in self._cards.values():
            card.set_theme(theme)
        self.refresh_cards()

    def update_model_info(self, model_data: dict[str, Any] | None) -> None:
        if model_data and isinstance(model_data.get("all_results"), list):
            self._model_accs = {
                str(r["key"]): float(r.get("accuracy", 0.0))
                for r in model_data["all_results"]
            }
        self.refresh_cards()

    def refresh_cards(self) -> None:
        c = self._config

        layout_label = LAYOUT_LABELS.get(c.keyboard_layout, c.keyboard_layout)
        self._cards["TL"].set_content(
            title=layout_label,
            subtitle="Keyboard layout · gaze to switch",
            accent="primary",
        )

        speed_label = f"{c.dwell_time:.1f}s"
        for val, lbl in _SPEED_TIERS:
            if abs(c.dwell_time - val) < 0.2:
                speed_label = lbl
                break
        self._cards["TM"].set_content(
            title=f"Speed: {speed_label}",
            subtitle="Dwell time · gaze to cycle",
            accent="primary",
        )

        short = trainer.MODEL_CONFIGS.get(c.model_key, {}).get("short", c.model_key)
        acc = self._model_accs.get(c.model_key)
        model_title = f"Model: {short} ({acc:.0%})" if acc is not None else f"Model: {short}"
        self._cards["TR"].set_content(
            title=model_title,
            subtitle="Active classifier · gaze to switch",
            accent="warning",
        )

        theme_title = "Obsidian Dark" if c.theme == "dark" else "Daylight Light"
        self._cards["BL"].set_content(
            title=theme_title,
            subtitle="Appearance · gaze to switch",
            accent="muted",
        )

        os_on = c.enable_os_typing
        self._cards["BM"].set_content(
            title="OS Typing: ON" if os_on else "OS Typing: OFF",
            subtitle="Type directly into external apps",
            accent="success" if os_on else "muted",
        )

        self._cards["BR"].set_content(
            title="← Home",
            subtitle="Return to main screen",
            accent="success",
        )

    def on_frame(self, packet: FramePacket) -> None:
        self.eye_lens.update_telemetry(
            packet.face_rgb,
            packet.face_detected,
            packet.is_blinking,
            packet.fps,
        )

    def on_gaze_update(self, zone: str | None, progress: float) -> None:
        for z, card in self._cards.items():
            card.set_gaze_state(z == zone, progress if z == zone else 0.0)

    def trigger_zone(self, zone: str) -> None:
        c = self._config
        if zone == "TL":
            idx = (_LAYOUT_ORDER.index(c.keyboard_layout) + 1) % len(_LAYOUT_ORDER) if c.keyboard_layout in _LAYOUT_ORDER else 0
            c.keyboard_layout = _LAYOUT_ORDER[idx]
            save_config(c)
            self.config_changed.emit()
            self.refresh_cards()
        elif zone == "TM":
            nxt = _SPEED_TIERS[0][0]
            for i, (val, _lbl) in enumerate(_SPEED_TIERS):
                if abs(c.dwell_time - val) < 0.2:
                    nxt = _SPEED_TIERS[(i + 1) % len(_SPEED_TIERS)][0]
                    break
            c.dwell_time = nxt
            save_config(c)
            self.config_changed.emit()
            self.refresh_cards()
        elif zone == "TR":
            order = list(trainer.MODEL_ORDER)
            idx = (order.index(c.model_key) + 1) % len(order) if c.model_key in order else 0
            c.model_key = order[idx]
            save_config(c)
            self.model_switched.emit(c.model_key)
            self.refresh_cards()
        elif zone == "BL":
            c.theme = "light" if c.theme == "dark" else "dark"
            save_config(c)
            self.theme_changed.emit(c.theme)
            self.refresh_cards()
        elif zone == "BM":
            c.enable_os_typing = not c.enable_os_typing
            save_config(c)
            self.config_changed.emit()
            self.refresh_cards()
        elif zone == "BR":
            self.home_requested.emit()
