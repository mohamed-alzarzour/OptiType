"""
Gaze Classification & Dwell Controller — OptiType v8.0
======================================================
Converts live FramePackets into smoothed gaze zone predictions and dwell progress.
Features blink-tolerant dwell holding (natural blinks freeze dwell briefly instead
of resetting progress) and shared usage for BOTH typing and hands-free UI navigation.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from optitype.config import AppConfig
from optitype.core.camera import FramePacket
from optitype.core.features import BASE_FEATURE_NAMES


class GazeController(QObject):
    """Real-time gaze zone classifier + dwell timer."""

    gaze_updated = Signal(object, float, float, bool)  # zone|None, confidence, dwell_progress, blinking
    zone_selected = Signal(str)
    rest_woken = Signal()

    def __init__(self, config: AppConfig, model_data: dict[str, Any] | None = None) -> None:
        super().__init__()
        self._config = config
        self._model: Any = None
        self._features_list: list[str] = list(BASE_FEATURE_NAMES)
        self._classes: list[str] = []
        self._pred_buffer: deque[str] = deque(maxlen=config.smooth_window)

        self.paused: bool = False
        self.rest_mode: bool = False
        self.active: bool = True
        self._current_zone: str | None = None
        self._confidence: float = 0.0
        self._dwell_zone: str | None = None
        self._dwell_elapsed: float = 0.0
        self._last_frame_time: float = 0.0
        self._last_action_time: float = 0.0
        self._no_face_frames: int = 0

        if model_data:
            self.set_model(model_data)

    def set_model(self, model_data: dict[str, Any] | None) -> None:
        if not model_data or "model" not in model_data:
            self._model = None
            return
        self._model = model_data["model"]
        self._features_list = list(model_data.get("features", BASE_FEATURE_NAMES))
        self._classes = [str(c) for c in getattr(self._model, "classes_", [])]
        self.reset_state()

    def apply_config(self, config: AppConfig) -> None:
        self._config = config
        if self._pred_buffer.maxlen != config.smooth_window:
            self._pred_buffer = deque(self._pred_buffer, maxlen=config.smooth_window)

    def reset_state(self) -> None:
        self._pred_buffer.clear()
        self._current_zone = None
        self._dwell_zone = None
        self._dwell_elapsed = 0.0
        self._last_frame_time = 0.0

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        if paused:
            self.reset_state()
            self.gaze_updated.emit(None, 0.0, 0.0, False)

    def set_rest_mode(self, resting: bool) -> None:
        """Hands-free rest mode: ignores all zones except sustained dwell on BM to wake up."""
        self.rest_mode = resting
        self.reset_state()
        self.gaze_updated.emit(None, 0.0, 0.0, False)

    def _predict(self, feat: dict[str, float]) -> tuple[str | None, float]:
        if self._model is None:
            return None, 0.0
        try:
            vec = [float(feat.get(name, 0.0)) for name in self._features_list]
            X = np.array([vec], dtype=np.float64)
            proba = self._model.predict_proba(X)[0]
            best_idx = int(np.argmax(proba))
            best_conf = float(proba[best_idx])
            best_zone = self._classes[best_idx] if best_idx < len(self._classes) else str(
                self._model.classes_[best_idx]
            )
        except Exception:
            return None, 0.0

        if best_conf < self._config.confidence_threshold:
            return None, best_conf

        self._pred_buffer.append(best_zone)
        if len(self._pred_buffer) < 3:
            return best_zone, best_conf

        counts = Counter(self._pred_buffer)
        smoothed, cnt = counts.most_common(1)[0]
        if cnt >= len(self._pred_buffer) * 0.5:
            return smoothed, best_conf
        return None, best_conf

    def process_packet(self, packet: FramePacket) -> None:
        """Process an incoming camera FramePacket and emit gaze/selection signals."""
        if not self.active or self.paused:
            return

        now = time.perf_counter()
        dt = min(0.2, now - self._last_frame_time) if self._last_frame_time > 0 else 0.033
        self._last_frame_time = now

        # Blink gating: hold current dwell gently through brief blinks (<400ms)
        if self._config.enable_blink_filter and packet.is_blinking:
            progress = min(1.0, self._dwell_elapsed / max(0.2, self._config.dwell_time))
            self.gaze_updated.emit(self._dwell_zone, self._confidence, progress, True)
            return

        if packet.features is not None:
            self._no_face_frames = 0
            zone, conf = self._predict(packet.features)
            self._current_zone = zone
            self._confidence = conf
        else:
            self._no_face_frames += 1
            if self._no_face_frames > 10:
                self._current_zone = None
                self._confidence = 0.0
                self._pred_buffer.clear()

        in_cooldown = (now - self._last_action_time) < self._config.cooldown

        # Hands-free Rest Mode: only sustained gaze on BM wakes the system back up
        if self.rest_mode:
            wake_dwell = max(1.8, self._config.dwell_time)
            if self._current_zone == "BM" and not in_cooldown:
                self._dwell_zone = "BM"
                self._dwell_elapsed += dt
                progress = min(1.0, self._dwell_elapsed / wake_dwell)
                if progress >= 1.0:
                    self._last_action_time = now
                    self.rest_mode = False
                    self.reset_state()
                    self.gaze_updated.emit("BM", self._confidence, 1.0, False)
                    self.rest_woken.emit()
                    return
                self.gaze_updated.emit("BM", self._confidence, progress, False)
            else:
                self._dwell_zone = None
                self._dwell_elapsed = 0.0
                self.gaze_updated.emit(None, self._confidence, 0.0, False)
            return

        if self._current_zone and not in_cooldown:
            if self._current_zone == self._dwell_zone:
                self._dwell_elapsed += dt
            else:
                self._dwell_zone = self._current_zone
                self._dwell_elapsed = 0.0

            progress = min(1.0, self._dwell_elapsed / max(0.2, self._config.dwell_time))
            if progress >= 1.0:
                selected = self._dwell_zone
                self._last_action_time = now
                self._dwell_zone = None
                self._dwell_elapsed = 0.0
                self._pred_buffer.clear()
                self.gaze_updated.emit(selected, self._confidence, 1.0, False)
                self.zone_selected.emit(selected)
                return

            self.gaze_updated.emit(self._current_zone, self._confidence, progress, False)
        else:
            if not self._current_zone:
                self._dwell_zone = None
                self._dwell_elapsed = 0.0
            self.gaze_updated.emit(self._current_zone, self._confidence, 0.0, False)
