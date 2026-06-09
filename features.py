"""
Feature Extractor — OptiType
====================================================
Shared module for extracting 8 gaze features from face landmarks.
Used by gaze_collector.py, eye_typer.py, and session_evaluator.py.
"""

import numpy as np

FEATURE_NAMES = [
    'left_pupil_x', 'right_pupil_x',          # Horizontal gaze (iris X in eye)
    'left_vert_ratio', 'right_vert_ratio',      # Vertical gaze (iris Y between lids)
    'left_ear', 'right_ear',                    # Eye Aspect Ratio (eye openness)
    'left_iris_y_rel', 'right_iris_y_rel',      # Iris Y relative to eye corners
]
POSITIONS = ['TL', 'TM', 'TR', 'BL', 'BM', 'BR']


class FeatureExtractor:
    """
    Extracts 8 features for gaze prediction:

    Horizontal (2):
      1. left_pupil_x      — iris X in left eye (0=left, 1=right)
      2. right_pupil_x     — iris X in right eye

    Vertical — iris-based (2):
      3. left_vert_ratio   — eyelid-iris distance ratio (0=up, 0.5=center, 1=down)
      4. right_vert_ratio  — same for right eye

    Vertical — eye shape (2):
      5. left_ear           — Eye Aspect Ratio: lid gap / eye width (eyes close when looking down)
      6. right_ear          — same for right eye

    Vertical — corner-referenced (2):
      7. left_iris_y_rel    — iris Y offset from eye corner midpoint / eye width
      8. right_iris_y_rel   — same for right eye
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

    FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

    def __init__(self):
        self._face_box = None

    def _pt(self, lm, idx, w, h):
        return np.array([lm.landmark[idx].x * w, lm.landmark[idx].y * h])

    def _vert_ratio(self, lm, iris_ids, upper_ids, lower_ids, w, h):
        """
        Vertical gaze ratio: distance from iris to upper lid / total lid gap.
        ~0.3 = looking up, ~0.5 = center, ~0.7 = looking down
        """
        iris_y = np.mean([lm.landmark[i].y * h for i in iris_ids])
        upper_y = np.mean([lm.landmark[i].y * h for i in upper_ids])
        lower_y = np.mean([lm.landmark[i].y * h for i in lower_ids])
        d_up = abs(iris_y - upper_y)
        d_lo = abs(lower_y - iris_y)
        total = d_up + d_lo
        if total < 1:
            return 0.5
        return max(0, min(1, d_up / total))

    def _ear(self, lm, upper_ids, lower_ids, inner_idx, outer_idx, w, h):
        """
        Eye Aspect Ratio: vertical lid opening / horizontal eye width.
        Eyes close when looking down → EAR decreases.
        Uses fixed corner landmarks as the width reference.
        """
        upper_y = np.mean([lm.landmark[i].y * h for i in upper_ids])
        lower_y = np.mean([lm.landmark[i].y * h for i in lower_ids])
        vert_gap = abs(lower_y - upper_y)

        inner = self._pt(lm, inner_idx, w, h)
        outer = self._pt(lm, outer_idx, w, h)
        horiz = np.linalg.norm(outer - inner)
        if horiz < 5:
            return 0.25  # fallback
        return vert_gap / horiz

    def _iris_y_rel(self, lm, iris_ids, inner_idx, outer_idx, w, h):
        """
        Iris Y position relative to eye corner midpoint, normalized by eye width.
        Eye corners are anatomically fixed — they don't move with gaze.
        Positive = iris below corner line, negative = iris above.
        """
        iris_y = np.mean([lm.landmark[i].y * h for i in iris_ids])
        inner = self._pt(lm, inner_idx, w, h)
        outer = self._pt(lm, outer_idx, w, h)
        corner_mid_y = (inner[1] + outer[1]) / 2.0
        horiz = np.linalg.norm(outer - inner)
        if horiz < 5:
            return 0.0  # fallback
        return (iris_y - corner_mid_y) / horiz

    def extract(self, lm, h, w):
        """Extract 8 gaze features. Returns dict or None."""
        try:
            pt = lambda i: self._pt(lm, i, w, h)
            l_iris = np.mean([pt(i) for i in self.L_IRIS], axis=0)
            r_iris = np.mean([pt(i) for i in self.R_IRIS], axis=0)

            l_inner, l_outer = pt(self.L_INNER), pt(self.L_OUTER)
            r_inner, r_outer = pt(self.R_INNER), pt(self.R_OUTER)

            lw = np.linalg.norm(l_outer - l_inner)
            rw = np.linalg.norm(r_outer - r_inner)
            if lw < 5 or rw < 5:
                return None

            # ── Horizontal: iris X in eye (existing) ──
            l_xmin, l_xmax = min(l_inner[0], l_outer[0]), max(l_inner[0], l_outer[0])
            r_xmin, r_xmax = min(r_inner[0], r_outer[0]), max(r_inner[0], r_outer[0])
            lx = max(0, min(1, (l_iris[0] - l_xmin) / (l_xmax - l_xmin + 1e-6)))
            rx = max(0, min(1, (r_iris[0] - r_xmin) / (r_xmax - r_xmin + 1e-6)))

            # ── Vertical: iris between lids (existing) ──
            l_vr = self._vert_ratio(lm, self.L_IRIS, self.L_UPPER_LID, self.L_LOWER_LID, w, h)
            r_vr = self._vert_ratio(lm, self.R_IRIS, self.R_UPPER_LID, self.R_LOWER_LID, w, h)

            # ── Eye Aspect Ratio: eye openness (NEW) ──
            l_ear = self._ear(lm, self.L_UPPER_LID, self.L_LOWER_LID,
                              self.L_INNER, self.L_OUTER, w, h)
            r_ear = self._ear(lm, self.R_UPPER_LID, self.R_LOWER_LID,
                              self.R_INNER, self.R_OUTER, w, h)

            # ── Iris Y relative to eye corners (NEW) ──
            l_iyr = self._iris_y_rel(lm, self.L_IRIS, self.L_INNER, self.L_OUTER, w, h)
            r_iyr = self._iris_y_rel(lm, self.R_IRIS, self.R_INNER, self.R_OUTER, w, h)

            return {
                'left_pupil_x': round(lx, 6),
                'right_pupil_x': round(rx, 6),
                'left_vert_ratio': round(l_vr, 6),
                'right_vert_ratio': round(r_vr, 6),
                'left_ear': round(l_ear, 6),
                'right_ear': round(r_ear, 6),
                'left_iris_y_rel': round(l_iyr, 6),
                'right_iris_y_rel': round(r_iyr, 6),
            }
        except:
            return None

    def crop_face(self, frame, lm, h, w):
        """Crop frame to face-only using FACE_OVAL landmarks."""
        try:
            xs = [lm.landmark[i].x for i in self.FACE_OVAL]
            ys = [lm.landmark[i].y for i in self.FACE_OVAL]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            fw, fh = x2 - x1, y2 - y1
            x1, x2 = max(0, x1 - fw * 0.15), min(1, x2 + fw * 0.15)
            y1, y2 = max(0, y1 - fh * 0.10), min(1, y2 + fh * 0.10)
            box = [x1, y1, x2, y2]
            if self._face_box:
                for i in range(4):
                    box[i] = self._face_box[i] * 0.4 + box[i] * 0.6
            self._face_box = box
            px1, py1 = int(box[0] * w), int(box[1] * h)
            px2, py2 = int(box[2] * w), int(box[3] * h)
            if px2 - px1 < 80 or py2 - py1 < 80:
                return frame
            return frame[py1:py2, px1:px2].copy()
        except:
            return frame

    def get_eye_crops(self, frame, lm, h, w, scale=4):
        """Get zoomed views of each eye."""
        try:
            pt = lambda i: self._pt(lm, i, w, h)

            def crop_eye(contour_ids):
                pts = np.array([pt(i) for i in contour_ids])
                x_min, y_min = pts.min(axis=0).astype(int)
                x_max, y_max = pts.max(axis=0).astype(int)
                pad = 8
                x_min, y_min = max(0, x_min - pad), max(0, y_min - pad)
                x_max, y_max = min(w, x_max + pad), min(h, y_max + pad)
                crop = frame[y_min:y_max, x_min:x_max]
                if crop.size == 0:
                    return None
                cw, ch = crop.shape[1] * scale, crop.shape[0] * scale
                return cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_CUBIC)

            import cv2
            left = crop_eye(self.L_CONTOUR)
            right = crop_eye(self.R_CONTOUR)
            return left, right
        except:
            return None, None
