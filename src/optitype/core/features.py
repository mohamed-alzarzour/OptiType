"""
Feature Extractor — OptiType v8.0
=================================
Extracts 8 geometric eye-gaze features + 3 head-pose angles (11 total)
and computes real-time Eye Aspect Ratio (EAR) blink detection.

Backward compatible with legacy 8-feature datasets (default_dataset.csv).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

BASE_FEATURE_NAMES: list[str] = [
    "left_pupil_x",
    "right_pupil_x",       # Horizontal gaze (iris X in eye)
    "left_vert_ratio",
    "right_vert_ratio",    # Vertical gaze (iris Y between lids)
    "left_ear",
    "right_ear",           # Eye Aspect Ratio (eye openness)
    "left_iris_y_rel",
    "right_iris_y_rel",    # Iris Y relative to eye corners
]

HEAD_POSE_FEATURE_NAMES: list[str] = [
    "head_yaw",            # Normalized left/right head turn (-1..1)
    "head_pitch",          # Normalized up/down head tilt (-1..1)
    "head_roll",           # Normalized head roll (-1..1)
]

ALL_FEATURE_NAMES: list[str] = BASE_FEATURE_NAMES + HEAD_POSE_FEATURE_NAMES

# Kept as alias for modules that default to the 8 core gaze features
FEATURE_NAMES: list[str] = BASE_FEATURE_NAMES

POSITIONS: list[str] = ["TL", "TM", "TR", "BL", "BM", "BR"]


class FeatureExtractor:
    """
    Extracts normalized gaze + head-pose features from 478 MediaPipe landmarks.
    """

    L_IRIS = [469, 470, 471, 472]
    R_IRIS = [474, 475, 476, 477]
    L_INNER, L_OUTER = 133, 33
    R_INNER, R_OUTER = 362, 263

    L_UPPER_LID = [157, 158, 159, 160, 161]
    L_LOWER_LID = [144, 145, 153, 154, 155]
    R_UPPER_LID = [384, 385, 386, 387, 388]
    R_LOWER_LID = [374, 380, 381, 382, 373]

    L_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    R_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

    # Key facial anchors for geometric head-pose fallback
    NOSE_TIP = 1
    FOREHEAD = 10
    CHIN = 152
    LEFT_CHEEK = 234
    RIGHT_CHEEK = 454

    FACE_OVAL = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    ]

    def __init__(self) -> None:
        self._face_box: list[float] | None = None

    @staticmethod
    def _pt(lm: Any, idx: int, w: int, h: int) -> np.ndarray:
        p = lm.landmark[idx]
        return np.array([p.x * w, p.y * h], dtype=np.float64)

    @staticmethod
    def _vert_ratio(
        lm: Any, iris_ids: list[int], upper_ids: list[int], lower_ids: list[int], h: int
    ) -> float:
        iris_y = float(np.mean([lm.landmark[i].y * h for i in iris_ids]))
        upper_y = float(np.mean([lm.landmark[i].y * h for i in upper_ids]))
        lower_y = float(np.mean([lm.landmark[i].y * h for i in lower_ids]))
        d_up = abs(iris_y - upper_y)
        d_lo = abs(lower_y - iris_y)
        total = d_up + d_lo
        if total < 1.0:
            return 0.5
        return max(0.0, min(1.0, d_up / total))

    def _ear(
        self,
        lm: Any,
        upper_ids: list[int],
        lower_ids: list[int],
        inner_idx: int,
        outer_idx: int,
        w: int,
        h: int,
    ) -> float:
        upper_y = float(np.mean([lm.landmark[i].y * h for i in upper_ids]))
        lower_y = float(np.mean([lm.landmark[i].y * h for i in lower_ids]))
        vert_gap = abs(lower_y - upper_y)
        inner = self._pt(lm, inner_idx, w, h)
        outer = self._pt(lm, outer_idx, w, h)
        horiz = float(np.linalg.norm(outer - inner))
        if horiz < 5.0:
            return 0.25
        return vert_gap / horiz

    def _iris_y_rel(
        self, lm: Any, iris_ids: list[int], inner_idx: int, outer_idx: int, w: int, h: int
    ) -> float:
        iris_y = float(np.mean([lm.landmark[i].y * h for i in iris_ids]))
        inner = self._pt(lm, inner_idx, w, h)
        outer = self._pt(lm, outer_idx, w, h)
        corner_mid_y = (inner[1] + outer[1]) / 2.0
        horiz = float(np.linalg.norm(outer - inner))
        if horiz < 5.0:
            return 0.0
        return (iris_y - corner_mid_y) / horiz

    def _head_pose(
        self,
        lm: Any,
        w: int,
        h: int,
        transform_matrix: np.ndarray | None = None,
    ) -> tuple[float, float, float]:
        """
        Compute normalized (yaw, pitch, roll) in approximately [-1, 1].
        Uses MediaPipe's 4x4 facial transformation matrix when available,
        otherwise falls back to landmark geometry.
        """
        if transform_matrix is not None:
            try:
                mat = np.asarray(transform_matrix, dtype=np.float64)
                if mat.shape == (4, 4):
                    R = mat[:3, :3]
                    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
                    if sy > 1e-6:
                        pitch = math.atan2(-R[2, 0], sy)
                        yaw = math.atan2(R[2, 1], R[2, 2])
                        roll = math.atan2(R[1, 0], R[0, 0])
                    else:
                        pitch = math.atan2(-R[2, 0], sy)
                        yaw = math.atan2(-R[1, 2], R[1, 1])
                        roll = 0.0
                    # Normalize radians to [-1, 1] (~±45 degrees -> ±1.0)
                    scale = math.pi / 4.0
                    return (
                        max(-1.0, min(1.0, yaw / scale)),
                        max(-1.0, min(1.0, pitch / scale)),
                        max(-1.0, min(1.0, roll / scale)),
                    )
            except (ValueError, IndexError, TypeError):
                pass

        # Geometric fallback from stable facial landmarks
        nose = self._pt(lm, self.NOSE_TIP, w, h)
        left_c = self._pt(lm, self.LEFT_CHEEK, w, h)
        right_c = self._pt(lm, self.RIGHT_CHEEK, w, h)
        forehead = self._pt(lm, self.FOREHEAD, w, h)
        chin = self._pt(lm, self.CHIN, w, h)
        l_outer = self._pt(lm, self.L_OUTER, w, h)
        r_outer = self._pt(lm, self.R_OUTER, w, h)

        face_w = float(np.linalg.norm(right_c - left_c))
        face_h = float(np.linalg.norm(chin - forehead))
        if face_w < 10.0 or face_h < 10.0:
            return 0.0, 0.0, 0.0

        mid_x = (left_c[0] + right_c[0]) / 2.0
        mid_y = (forehead[1] + chin[1]) / 2.0
        yaw = max(-1.0, min(1.0, ((nose[0] - mid_x) / (face_w * 0.5))))
        pitch = max(-1.0, min(1.0, ((nose[1] - mid_y) / (face_h * 0.5))))
        eye_dx = r_outer[0] - l_outer[0]
        eye_dy = r_outer[1] - l_outer[1]
        roll = max(-1.0, min(1.0, math.atan2(eye_dy, eye_dx) / (math.pi / 4.0)))
        return float(yaw), float(pitch), float(roll)

    def extract(
        self,
        lm: Any,
        h: int,
        w: int,
        transform_matrix: np.ndarray | None = None,
    ) -> dict[str, float] | None:
        """Extract all 11 gaze + head-pose features. Returns dict or None."""
        try:
            if lm is None or len(lm.landmark) < 478:
                return None

            l_iris = np.mean([self._pt(lm, i, w, h) for i in self.L_IRIS], axis=0)
            r_iris = np.mean([self._pt(lm, i, w, h) for i in self.R_IRIS], axis=0)

            l_inner, l_outer = self._pt(lm, self.L_INNER, w, h), self._pt(lm, self.L_OUTER, w, h)
            r_inner, r_outer = self._pt(lm, self.R_INNER, w, h), self._pt(lm, self.R_OUTER, w, h)

            lw = float(np.linalg.norm(l_outer - l_inner))
            rw = float(np.linalg.norm(r_outer - r_inner))
            if lw < 5.0 or rw < 5.0:
                return None

            l_xmin, l_xmax = min(l_inner[0], l_outer[0]), max(l_inner[0], l_outer[0])
            r_xmin, r_xmax = min(r_inner[0], r_outer[0]), max(r_inner[0], r_outer[0])
            lx = max(0.0, min(1.0, float((l_iris[0] - l_xmin) / (l_xmax - l_xmin + 1e-6))))
            rx = max(0.0, min(1.0, float((r_iris[0] - r_xmin) / (r_xmax - r_xmin + 1e-6))))

            l_vr = self._vert_ratio(lm, self.L_IRIS, self.L_UPPER_LID, self.L_LOWER_LID, h)
            r_vr = self._vert_ratio(lm, self.R_IRIS, self.R_UPPER_LID, self.R_LOWER_LID, h)

            l_ear = self._ear(
                lm, self.L_UPPER_LID, self.L_LOWER_LID, self.L_INNER, self.L_OUTER, w, h
            )
            r_ear = self._ear(
                lm, self.R_UPPER_LID, self.R_LOWER_LID, self.R_INNER, self.R_OUTER, w, h
            )

            l_iyr = self._iris_y_rel(lm, self.L_IRIS, self.L_INNER, self.L_OUTER, w, h)
            r_iyr = self._iris_y_rel(lm, self.R_IRIS, self.R_INNER, self.R_OUTER, w, h)

            yaw, pitch, roll = self._head_pose(lm, w, h, transform_matrix=transform_matrix)

            return {
                "left_pupil_x": round(lx, 6),
                "right_pupil_x": round(rx, 6),
                "left_vert_ratio": round(l_vr, 6),
                "right_vert_ratio": round(r_vr, 6),
                "left_ear": round(l_ear, 6),
                "right_ear": round(r_ear, 6),
                "left_iris_y_rel": round(l_iyr, 6),
                "right_iris_y_rel": round(r_iyr, 6),
                "head_yaw": round(yaw, 6),
                "head_pitch": round(pitch, 6),
                "head_roll": round(roll, 6),
            }
        except (IndexError, AttributeError, ValueError, TypeError):
            return None

    @staticmethod
    def is_blinking(feat: dict[str, float] | None, ear_threshold: float = 0.14) -> bool:
        """Return True if mean Eye Aspect Ratio indicates an eye blink or closed eyes."""
        if not feat:
            return False
        mean_ear = (feat.get("left_ear", 0.25) + feat.get("right_ear", 0.25)) * 0.5
        return mean_ear < ear_threshold

    def crop_face(self, frame: np.ndarray, lm: Any, h: int, w: int) -> np.ndarray:
        """Crop frame smoothly to the face bounding box using FACE_OVAL."""
        try:
            xs = [lm.landmark[i].x for i in self.FACE_OVAL]
            ys = [lm.landmark[i].y for i in self.FACE_OVAL]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            fw, fh = x2 - x1, y2 - y1
            x1, x2 = max(0.0, x1 - fw * 0.15), min(1.0, x2 + fw * 0.15)
            y1, y2 = max(0.0, y1 - fh * 0.10), min(1.0, y2 + fh * 0.10)
            box = [x1, y1, x2, y2]
            if self._face_box is not None:
                for i in range(4):
                    box[i] = self._face_box[i] * 0.4 + box[i] * 0.6
            self._face_box = box
            px1, py1 = int(box[0] * w), int(box[1] * h)
            px2, py2 = int(box[2] * w), int(box[3] * h)
            if px2 - px1 < 64 or py2 - py1 < 64:
                return frame
            return frame[py1:py2, px1:px2].copy()
        except (IndexError, AttributeError, ValueError):
            return frame

    def get_eye_crops(
        self, frame: np.ndarray, lm: Any, h: int, w: int, target_size: tuple[int, int] = (120, 68)
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Extract clean zoomed eye crops resized directly to target_size (avoids double-blur)."""
        try:
            def crop_eye(contour_ids: list[int]) -> np.ndarray | None:
                pts = np.array([self._pt(lm, i, w, h) for i in contour_ids])
                x_min, y_min = pts.min(axis=0).astype(int)
                x_max, y_max = pts.max(axis=0).astype(int)
                pad = 10
                x_min, y_min = max(0, x_min - pad), max(0, y_min - pad)
                x_max, y_max = min(w, x_max + pad), min(h, y_max + pad)
                crop = frame[y_min:y_max, x_min:x_max]
                if crop.size == 0:
                    return None
                return cv2.resize(crop, target_size, interpolation=cv2.INTER_CUBIC)

            return crop_eye(self.L_CONTOUR), crop_eye(self.R_CONTOUR)
        except (IndexError, AttributeError, ValueError, cv2.error):
            return None, None
