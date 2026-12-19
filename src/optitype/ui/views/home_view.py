"""
Edge-Locked Spatial Gaze Home — OptiType v8.0
=============================================
Top 3 gaze cards (TL, TM, TR) sit flush against the TOP edge of the screen;
bottom 3 gaze cards (BL, BM, BR) sit flush against the BOTTOM edge.
When Eye Control is active, MainWindow docks the unified header right into the
middle band between the top and bottom rows for maximum vertical gaze accuracy.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from optitype.core.camera import FramePacket
from optitype.ui.widgets import GazeZoneCard, MiniEyeIndicator

_SPATIAL_TILES: dict[str, tuple[str, str, str, str]] = {
    "TL": ("Eye Typing", "Type with your eyes", "typing", "primary"),
    "TM": ("Desktop Overlay", "Type into any app", "overlay", "success"),
    "TR": ("Quick Calibrate", "12-second gaze lock", "quick_cal", "warning"),
    "BL": ("Improve Accuracy", "Full session & retrain", "calibration", "primary"),
    "BM": ("Insights", "Charts & accuracy report", "insights", "muted"),
    "BR": ("Quick Settings", "Layout, speed, model & theme", "gaze_settings", "muted"),
}


class HomeView(QWidget):
    """Edge-locked 6-zone spatial launchpad with dynamic center header dock."""

    navigate_requested = Signal(str)
    gaze_nav_toggled = Signal(bool)

    def __init__(self, theme: str = "dark", parent: Any = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._tiles: dict[str, GazeZoneCard] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(10)

        # ── TOP EDGE ROW (TL · TM · TR) ──
        top_row = QHBoxLayout()
        top_row.setSpacing(14)
        for zone in ("TL", "TM", "TR"):
            title, subtitle, target, accent = _SPATIAL_TILES[zone]
            tile = GazeZoneCard(zone, theme=theme)
            tile.set_content(title=title, subtitle=subtitle, accent=accent)
            tile.clicked.connect(lambda _z, tgt=target: self.navigate_requested.emit(tgt))
            self._tiles[zone] = tile
            top_row.addWidget(tile, 1)
        root.addLayout(top_row, 1)

        # ── MIDDLE CONTROL BAND (Between top edge & bottom edge zones!) ──
        self.middle_band = QFrame()
        self.middle_band.setObjectName("GlassCard")
        mid_lay = QVBoxLayout(self.middle_band)
        mid_lay.setContentsMargins(10, 6, 10, 6)
        mid_lay.setSpacing(4)

        # Slot where MainWindow docks the global header in Eye Mode
        self.middle_header_slot = QVBoxLayout()
        self.middle_header_slot.setContentsMargins(0, 0, 0, 0)
        self.middle_header_slot.setSpacing(0)
        mid_lay.addLayout(self.middle_header_slot)

        # Quiet status line with live circular eye lens
        whisper = QHBoxLayout()
        whisper.setContentsMargins(6, 0, 6, 0)
        whisper.setSpacing(10)
        self.eye_lens = MiniEyeIndicator(size=28)
        self.prompt_lbl = QLabel("Look at any edge card to begin")
        self.prompt_lbl.setStyleSheet("font-size: 12.5px; font-weight: 600; color: #9aa6c4;")
        whisper.addWidget(self.eye_lens)
        whisper.addWidget(self.prompt_lbl)
        whisper.addStretch(1)
        mid_lay.addLayout(whisper)

        root.addWidget(self.middle_band)

        # ── BOTTOM EDGE ROW (BL · BM · BR) ──
        bot_row = QHBoxLayout()
        bot_row.setSpacing(14)
        for zone in ("BL", "BM", "BR"):
            title, subtitle, target, accent = _SPATIAL_TILES[zone]
            tile = GazeZoneCard(zone, theme=theme)
            tile.set_content(title=title, subtitle=subtitle, accent=accent)
            tile.clicked.connect(lambda _z, tgt=target: self.navigate_requested.emit(tgt))
            self._tiles[zone] = tile
            bot_row.addWidget(tile, 1)
        root.addLayout(bot_row, 1)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        for tile in self._tiles.values():
            tile.set_theme(theme)

    def set_gaze_nav_enabled(self, enabled: bool) -> None:
        if enabled:
            self.prompt_lbl.setText("Look at any edge card to begin")
        else:
            self.prompt_lbl.setText("Eye tracking paused — control with mouse or click Eyes On")
            for tile in self._tiles.values():
                tile.set_gaze_state(False, 0.0)

    def update_model_status(
        self, model_data: dict[str, Any] | None, history: dict[str, Any] | None
    ) -> None:
        pass

    def on_frame(self, packet: FramePacket) -> None:
        self.eye_lens.update_telemetry(
            packet.face_rgb,
            packet.face_detected,
            packet.is_blinking,
            packet.fps,
        )

    def on_gaze_update(self, zone: str | None, progress: float) -> None:
        for z, tile in self._tiles.items():
            tile.set_gaze_state(z == zone, progress if z == zone else 0.0)

    def trigger_zone(self, zone: str) -> None:
        if zone in _SPATIAL_TILES:
            self.navigate_requested.emit(_SPATIAL_TILES[zone][2])
