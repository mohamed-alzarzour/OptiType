"""
MediaPipe Compatibility Module for OptiType
==================================================================
Provides a unified interface for MediaPipe face mesh detection
that works with both the legacy (mp.solutions) and modern (mp.tasks) APIs.

When mp.solutions is available (older MediaPipe), it uses the old API directly.
When only mp.tasks is available (MediaPipe 0.10.30+), it downloads the model
file and wraps the new API to match the legacy interface.

Author: Eye Typing Team
Version: 1.0
"""

import mediapipe as mp
import numpy as np
import os
import logging
import urllib.request

logger = logging.getLogger(__name__)

# Model download URL (Google's official hosted model)
_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
_MODEL_FILENAME = "face_landmarker.task"


def _get_model_path():
    """Get the path to the face landmarker model, downloading if needed."""
    # Look in the bundled assets directory (frozen-aware)
    from paths import APP_DIR
    model_path = os.path.join(APP_DIR, _MODEL_FILENAME)

    if not os.path.exists(model_path):
        logger.info(f"Downloading MediaPipe face landmarker model...")
        logger.info(f"This is a one-time download (~4MB)...")
        try:
            urllib.request.urlretrieve(_MODEL_URL, model_path)
            logger.info(f"Model downloaded: {model_path}")
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            logger.error(f"Please manually download from: {_MODEL_URL}")
            logger.error(f"And place it at: {model_path}")
            raise

    return model_path


# ---------------------------------------------------------------------------
# Check which API is available
# ---------------------------------------------------------------------------
_USE_LEGACY = hasattr(mp, 'solutions') and hasattr(mp.solutions, 'face_mesh')

if _USE_LEGACY:
    logger.info("Using legacy MediaPipe API (mp.solutions.face_mesh)")
else:
    logger.info("Using modern MediaPipe API (mp.tasks.vision.FaceLandmarker)")


# ---------------------------------------------------------------------------
# Landmark wrapper — makes the new API return objects with .x, .y, .z attrs
# ---------------------------------------------------------------------------
class _LandmarkPoint:
    """Mimics the legacy mp landmark object with .x, .y, .z attributes."""
    __slots__ = ('x', 'y', 'z')

    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


class _FaceLandmarkList:
    """Mimics legacy multi_face_landmarks[0] — has a .landmark list."""

    def __init__(self, landmarks_list):
        self.landmark = landmarks_list


class _FaceMeshResult:
    """Mimics legacy FaceMesh.process() result with .multi_face_landmarks."""

    def __init__(self, face_landmarks_list):
        if face_landmarks_list:
            self.multi_face_landmarks = face_landmarks_list
        else:
            self.multi_face_landmarks = None


# ---------------------------------------------------------------------------
# FACEMESH constants (used for drawing)
# ---------------------------------------------------------------------------
if _USE_LEGACY:
    FACEMESH_IRISES = mp.solutions.face_mesh.FACEMESH_IRISES
else:
    # Iris connections: 5 landmarks per iris
    # Left iris: 468-472, Right iris: 473-477
    FACEMESH_IRISES = frozenset([
        (468, 469), (469, 470), (470, 471), (471, 472),
        (473, 474), (474, 475), (475, 476), (476, 477),
    ])


# ---------------------------------------------------------------------------
# Unified FaceMesh class
# ---------------------------------------------------------------------------
class FaceMesh:
    """
    Cross-version MediaPipe FaceMesh wrapper.

    Usage is identical to the legacy mp.solutions.face_mesh.FaceMesh:
        fm = FaceMesh(max_num_faces=1, refine_landmarks=True, ...)
        result = fm.process(rgb_frame)
        if result.multi_face_landmarks:
            landmarks = result.multi_face_landmarks[0]
            x = landmarks.landmark[468].x
    """

    def __init__(
        self,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ):
        self._use_legacy = _USE_LEGACY

        if self._use_legacy:
            # Use the old mp.solutions API directly
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=max_num_faces,
                refine_landmarks=refine_landmarks,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            # Use the new mp.tasks API
            model_path = _get_model_path()
            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=max_num_faces,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                running_mode=RunningMode.IMAGE,
            )
            self._landmarker = FaceLandmarker.create_from_options(options)

    def process(self, rgb_frame):
        """
        Process an RGB frame and return face landmarks.

        Args:
            rgb_frame: numpy array (H, W, 3) in RGB format

        Returns:
            Result object with .multi_face_landmarks (list of face landmarks)
            Each face has .landmark (list of 478 points with .x, .y, .z)
        """
        if self._use_legacy:
            return self._face_mesh.process(rgb_frame)

        # Convert numpy array to mp.Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return _FaceMeshResult(None)

        # Convert new-style landmarks to legacy-compatible format
        all_faces = []
        for face_lms in result.face_landmarks:
            points = [
                _LandmarkPoint(lm.x, lm.y, lm.z)
                for lm in face_lms
            ]
            all_faces.append(_FaceLandmarkList(points))

        return _FaceMeshResult(all_faces)

    def close(self):
        """Release resources."""
        if self._use_legacy:
            if hasattr(self._face_mesh, 'close'):
                self._face_mesh.close()
        else:
            if hasattr(self._landmarker, 'close'):
                self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ---------------------------------------------------------------------------
# Drawing utilities (for gaze_collector.py)
# ---------------------------------------------------------------------------
def draw_face_landmarks(image, landmarks, connections=None,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=None):
    """
    Draw landmarks on image — cross-version compatible.

    For the collector, this just draws iris connections on the frame.
    """
    if _USE_LEGACY:
        mp.solutions.drawing_utils.draw_landmarks(
            image, landmarks, connections,
            landmark_drawing_spec=landmark_drawing_spec,
            connection_drawing_spec=connection_drawing_spec,
        )
    else:
        # Manual drawing for the new API
        import cv2
        if landmarks is None or connections is None:
            return

        h, w = image.shape[:2]
        lm_list = landmarks.landmark

        for conn in connections:
            start_idx, end_idx = conn
            if start_idx >= len(lm_list) or end_idx >= len(lm_list):
                continue
            pt1 = (int(lm_list[start_idx].x * w), int(lm_list[start_idx].y * h))
            pt2 = (int(lm_list[end_idx].x * w), int(lm_list[end_idx].y * h))
            cv2.line(image, pt1, pt2, (0, 255, 0), 1)

        # Draw iris center points
        iris_indices = [468, 469, 470, 471, 472, 473, 474, 475, 476, 477]
        for idx in iris_indices:
            if idx < len(lm_list):
                pt = (int(lm_list[idx].x * w), int(lm_list[idx].y * h))
                cv2.circle(image, pt, 2, (0, 255, 0), -1)
