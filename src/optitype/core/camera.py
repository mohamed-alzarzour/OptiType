"""
Camera Discovery & Non-Blocking Tracking Worker — OptiType v8.0
===============================================================
- Fast, cross-platform webcam probing (Linux V4L2 metadata filter, Windows DirectShow first)
- Dedicated QThread worker running capture -> FaceTracker -> FeatureExtractor
  at full camera FPS without ever blocking the PySide6 UI thread.
"""

from __future__ import annotations

import os
import platform
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from optitype.core.features import FeatureExtractor
from optitype.core.tracker import FaceTracker


@dataclass
class CameraInfo:
    index: int
    label: str
    resolution: str
    device_name: str = ""

    @property
    def display_name(self) -> str:
        if self.device_name:
            return f"{self.label} — {self.device_name} ({self.resolution})"
        return f"{self.label} ({self.resolution})"


def _preferred_backends() -> list[int]:
    system = platform.system()
    if system == "Linux":
        return [cv2.CAP_V4L2, cv2.CAP_ANY]
    if system == "Windows":
        # DirectShow opens & fails fast; MSMF can stall 3-5s per empty slot
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def open_camera(cam_idx: int, width: int = 640, height: int = 480) -> cv2.VideoCapture | None:
    """Open camera with cross-platform backend & index fallback."""
    backends = _preferred_backends()

    def _try(idx: int) -> cv2.VideoCapture | None:
        if idx < 0:
            return None
        for backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, _ = cap.read()
                if ret:
                    return cap
            cap.release()
        return None

    cap = _try(cam_idx)
    if cap is not None:
        return cap

    for fallback_idx in range(5):
        if fallback_idx == cam_idx:
            continue
        cap = _try(fallback_idx)
        if cap is not None:
            return cap
    return None


def detect_cameras() -> list[CameraInfo]:
    """Quickly enumerate working webcams on Linux, Windows, or macOS."""
    cams: list[CameraInfo] = []
    system = platform.system()
    candidates: list[tuple[int, str]] = []

    if system == "Linux" and os.path.isdir("/dev"):
        for entry in sorted(os.listdir("/dev")):
            if not entry.startswith("video"):
                continue
            suffix = entry[5:]
            if not suffix.isdigit():
                continue
            idx = int(suffix)
            dev_name = ""
            name_file = f"/sys/class/video4linux/{entry}/name"
            if os.path.exists(name_file):
                try:
                    dev_name = open(name_file, encoding="utf-8", errors="ignore").read().strip()
                except OSError:
                    pass
                if "metadata" in dev_name.lower():
                    continue
            candidates.append((idx, dev_name))
    else:
        candidates = [(i, "") for i in range(5)]

    backend = cv2.CAP_V4L2 if system == "Linux" else (
        cv2.CAP_DSHOW if system == "Windows" else cv2.CAP_ANY
    )
    cam_num = 1
    for idx, dev_name in candidates:
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cams.append(
                    CameraInfo(
                        index=idx,
                        label=f"Camera {cam_num}",
                        resolution=f"{w}x{h}",
                        device_name=dev_name,
                    )
                )
                cam_num += 1
            cap.release()
    return cams


@dataclass
class FramePacket:
    """Data emitted per processed camera frame."""

    timestamp: float
    fps: float
    face_detected: bool
    is_blinking: bool
    features: dict[str, float] | None
    face_rgb: np.ndarray | None
    left_eye_rgb: np.ndarray | None
    right_eye_rgb: np.ndarray | None


class CameraWorker(QThread):
    """Background camera + MediaPipe tracking worker emitting FramePacket signals."""

    frame_ready = Signal(object)  # FramePacket
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, camera_index: int = 0, blink_ear_threshold: float = 0.14) -> None:
        super().__init__()
        self._camera_index = camera_index
        self._blink_ear_threshold = blink_ear_threshold
        self._running = False
        self._want_crops = True

    def set_blink_threshold(self, threshold: float) -> None:
        self._blink_ear_threshold = threshold

    def set_want_crops(self, want: bool) -> None:
        self._want_crops = want

    def stop(self) -> None:
        self._running = False
        if self.isRunning():
            self.wait(3000)

    def run(self) -> None:
        self._running = True
        cap: cv2.VideoCapture | None = None
        tracker: FaceTracker | None = None

        try:
            self.status_changed.emit("Opening camera...")
            cap = open_camera(self._camera_index)
            if cap is None or not cap.isOpened():
                self.error_occurred.emit(
                    f"Unable to open camera (index={self._camera_index}). "
                    "Check Settings → Camera or verify webcam permissions."
                )
                return

            self.status_changed.emit("Initializing Face Landmarker...")
            tracker = FaceTracker(
                max_num_faces=1,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.50,
            )
            extractor = FeatureExtractor()
            fps_hist: deque[float] = deque(maxlen=30)
            prev_t = time.perf_counter()
            self.status_changed.emit("Tracking active")

            while self._running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = tracker.process(rgb)

                now_perf = time.perf_counter()
                dt = now_perf - prev_t
                if dt > 0:
                    fps_hist.append(1.0 / dt)
                prev_t = now_perf
                fps = float(np.mean(fps_hist)) if fps_hist else 0.0

                feat: dict[str, float] | None = None
                face_rgb: np.ndarray | None = None
                left_eye_rgb: np.ndarray | None = None
                right_eye_rgb: np.ndarray | None = None
                is_blinking = False
                face_detected = bool(res.multi_face_landmarks)

                if face_detected and res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0]
                    feat = extractor.extract(lm, fh, fw, transform_matrix=res.transform_matrix)
                    is_blinking = extractor.is_blinking(feat, self._blink_ear_threshold)
                    if self._want_crops:
                        face_rgb = extractor.crop_face(rgb, lm, fh, fw)
                        left_eye_rgb, right_eye_rgb = extractor.get_eye_crops(
                            rgb, lm, fh, fw, target_size=(120, 68)
                        )
                elif self._want_crops:
                    face_rgb = rgb

                packet = FramePacket(
                    timestamp=time.time(),
                    fps=fps,
                    face_detected=face_detected,
                    is_blinking=is_blinking,
                    features=feat,
                    face_rgb=face_rgb,
                    left_eye_rgb=left_eye_rgb,
                    right_eye_rgb=right_eye_rgb,
                )
                self.frame_ready.emit(packet)

        except Exception as exc:
            self.error_occurred.emit(f"Camera tracking error: {exc}")
        finally:
            if tracker is not None:
                tracker.close()
            if cap is not None:
                cap.release()
            self.status_changed.emit("Camera stopped")
