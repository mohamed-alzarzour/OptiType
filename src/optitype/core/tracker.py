"""
MediaPipe Face Landmarker Wrapper — OptiType v8.0
=================================================
Cross-version MediaPipe FaceLandmarker wrapper using:
- RunningMode.VIDEO with monotonic millisecond timestamps for fast 30-60 FPS tracking
- model_asset_buffer (bytes) instead of filesystem paths to avoid Windows Unicode issues
- output_facial_transformation_matrixes=True for 3D head-pose compensation
"""

from __future__ import annotations

import logging
import time
import urllib.request
from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np

from optitype.paths import get_face_landmarker_path, get_user_data_dir

logger = logging.getLogger(__name__)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_FILENAME = "face_landmarker.task"


def _resolve_model_bytes() -> bytes:
    """Locate face_landmarker.task (bundled or cached) and return raw bytes."""
    candidates = [
        get_face_landmarker_path(),
        get_user_data_dir() / _MODEL_FILENAME,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 100_000:
            return path.read_bytes()

    # Download into writable user data dir if missing
    dst: Path = get_user_data_dir() / _MODEL_FILENAME
    dst.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe FaceLandmarker model (~3.6 MB)...")
    urllib.request.urlretrieve(_MODEL_URL, str(dst))
    return dst.read_bytes()


class LandmarkPoint:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = x
        self.y = y
        self.z = z


class FaceLandmarkList:
    def __init__(self, landmarks: list[LandmarkPoint]) -> None:
        self.landmark = landmarks


class FaceTrackingResult:
    def __init__(
        self,
        multi_face_landmarks: list[FaceLandmarkList] | None,
        transform_matrix: np.ndarray | None = None,
    ) -> None:
        self.multi_face_landmarks = multi_face_landmarks
        self.transform_matrix = transform_matrix


class FaceTracker:
    """
    High-performance MediaPipe face + iris tracker.
    Uses mp.tasks FaceLandmarker in VIDEO mode when available, with legacy fallback.
    """

    def __init__(
        self,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.55,
        min_tracking_confidence: float = 0.50,
    ) -> None:
        self._use_tasks = hasattr(mp, "tasks") and hasattr(mp.tasks, "vision")
        self._last_ts_ms = 0
        self._start_perf = time.perf_counter()
        self._landmarker: Any = None
        self._face_mesh: Any = None

        if self._use_tasks:
            model_bytes = _resolve_model_bytes()
            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=True,
                num_faces=max_num_faces,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                running_mode=RunningMode.VIDEO,
            )
            self._landmarker = FaceLandmarker.create_from_options(options)
        else:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=max_num_faces,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def _next_timestamp_ms(self) -> int:
        ts = int((time.perf_counter() - self._start_perf) * 1000)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def process(self, rgb_frame: np.ndarray) -> FaceTrackingResult:
        """Process an RGB uint8 numpy frame and return landmarks + 4x4 pose matrix."""
        if not rgb_frame.flags["C_CONTIGUOUS"]:
            rgb_frame = np.ascontiguousarray(rgb_frame)

        if self._use_tasks:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
            if not result.face_landmarks:
                return FaceTrackingResult(None, None)

            faces = [
                FaceLandmarkList([LandmarkPoint(lm.x, lm.y, lm.z) for lm in flm])
                for flm in result.face_landmarks
            ]
            matrix = None
            if getattr(result, "facial_transformation_matrixes", None):
                matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            return FaceTrackingResult(faces, matrix)

        legacy = self._face_mesh.process(rgb_frame)
        return FaceTrackingResult(legacy.multi_face_landmarks, None)

    def close(self) -> None:
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        if self._face_mesh is not None and hasattr(self._face_mesh, "close"):
            try:
                self._face_mesh.close()
            except Exception:
                pass
            self._face_mesh = None

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
