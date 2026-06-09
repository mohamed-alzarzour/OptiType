"""
Eye Typer — Gaze-Based Typing
====================================
Fullscreen. Zero margins. Zones fill the entire screen edge-to-edge.
Text overlay at top. Camera + status at bottom corners.
"""

import os
import platform
if platform.system() == 'Linux':
    for _d in ['/usr/share/fonts', '/usr/share/fonts/truetype']:
        if os.path.isdir(_d):
            os.environ['QT_QPA_FONTDIR'] = _d
            break
    os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')
os.environ.setdefault('QT_LOGGING_RULES', '*.debug=false;qt.qpa.*=false')
os.environ.setdefault('OPENCV_LOG_LEVEL', 'SILENT')

import cv2
import numpy as np
import pickle
import platform
import time
from collections import deque, Counter

from ui_theme import (Canvas, BG_DARK, BG, PANEL, CARD, CARD_HOVER, SURFACE,
                      BORDER, BORDER_LT, TEXT, TEXT_SEC, DIM, MUTED,
                      ACCENT, ACCENT_DIM, GREEN, GREEN_DIM, YELLOW, RED, WHITE, BLACK,
                      make_fullscreen)
from features import FeatureExtractor

WIN = 'OptiType'  # Reuse main app window name to avoid flicker

ZONE_ORDER = ['TL', 'TM', 'TR', 'BL', 'BM', 'BR']

CHAR_GROUPS = {
    'TM': ['E', 'T', 'A', 'O', 'I'],
    'TL': ['N', 'S', 'R', 'H', 'L'],
    'TR': ['D', 'C', 'U', 'M', 'F'],
    'BM': ['P', 'G', 'W', 'Y', 'B'],
    'BL': ['V', 'K', 'X', 'J', 'Q'],
    'BR': ['Z', 'SPC', 'DEL', '.', ','],
}

CHAR_ACTION = {'SPC': ' ', 'DEL': '<BS>'}


class EyeTyper:

    @staticmethod
    def _open_camera(cam_idx):
        """Try to open camera with fallback across backends and indices."""
        backends = (
            [cv2.CAP_V4L2, cv2.CAP_ANY]
            if platform.system() == 'Linux'
            else [cv2.CAP_ANY]
        )

        # Try the requested index first
        for backend in backends:
            cap = cv2.VideoCapture(cam_idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap
            cap.release()

        # Auto-scan indices 0-3 as fallback
        for idx in range(4):
            if idx == cam_idx:
                continue
            for backend in backends:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    return cap
                cap.release()

        return None

    def __init__(self, model_path, config=None):
        config = config or {}
        self.DWELL_TIME = config.get('dwell_time', 1.8)
        self.CONFIDENCE_THRESHOLD = config.get('confidence_threshold', 0.4)
        self.SMOOTH_WINDOW = config.get('smooth_window', 7)
        self.COOLDOWN = config.get('cooldown', 1.2)

        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.model_name = data.get('model_name', 'SVM')
        self.model_acc = data.get('accuracy', 0)
        self.features_list = data.get('features', [])

        cam_idx = config.get('camera_index', 0)
        self.cap = self._open_camera(cam_idx)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(
                f"Camera failed (index={cam_idx}). "
                "Check Settings → Camera to select a working camera."
            )

        from mediapipe_compat import FaceMesh
        self.mesh = FaceMesh(max_num_faces=1, refine_landmarks=True,
                             min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.ext = FeatureExtractor()

        self.typed_text = ""
        self.mode = 'GROUP'
        self.selected_group = None
        self.current_gaze = None
        self.confidence = 0.0
        self.dwell_zone = None
        self.dwell_start = 0
        self.dwell_progress = 0
        self.last_action_time = 0
        self.fps_hist = deque(maxlen=30)
        self.no_face_count = 0
        self.prediction_buffer = deque(maxlen=self.SMOOTH_WINDOW)
        self.paused = False

    def predict_gaze(self, feat):
        X = np.array([[feat[f] for f in self.features_list]])
        proba = self.model.predict_proba(X)[0]
        best_idx = np.argmax(proba)
        best_conf = proba[best_idx]
        best_zone = self.model.classes_[best_idx]

        if best_conf < self.CONFIDENCE_THRESHOLD:
            self.confidence = best_conf
            return None
        self.confidence = best_conf
        self.prediction_buffer.append(best_zone)

        if len(self.prediction_buffer) < 3:
            return best_zone
        counts = Counter(self.prediction_buffer)
        smoothed, count = counts.most_common(1)[0]
        return smoothed if count >= len(self.prediction_buffer) * 0.5 else None

    def handle_selection(self, zone):
        if self.mode == 'GROUP':
            self.selected_group = zone
            self.mode = 'CHAR'
            self.prediction_buffer.clear()
        elif self.mode == 'CHAR':
            chars = CHAR_GROUPS[self.selected_group]
            zone_idx = ZONE_ORDER.index(zone)
            if zone_idx < len(chars):
                ch = chars[zone_idx]
                if ch == 'DEL':
                    self.typed_text = self.typed_text[:-1]
                elif ch == 'SPC':
                    self.typed_text += ' '
                else:
                    self.typed_text += ch
            self.mode = 'GROUP'
            self.selected_group = None
            self.prediction_buffer.clear()
        self.last_action_time = time.time()

    def draw(self, W, H, face_frame, eye_left=None, eye_right=None):
        c = Canvas(W, H, BG_DARK)

        # ── Layout: 3 columns × 2 rows with text bar in the middle ──
        text_bar_h = 44
        cell_w = W // 3
        row_h = (H - text_bar_h) // 2  # Each row of zones

        # Bottom-left zone area (for overlaying camera/status)
        bl_x = 0
        bl_y = row_h + text_bar_h
        bl_w = cell_w
        bl_h = row_h

        # Draw zones
        for idx, zone in enumerate(ZONE_ORDER):
            col_i, row_i = idx % 3, idx // 3
            x = col_i * cell_w
            if row_i == 0:
                y = 0
            else:
                y = row_h + text_bar_h
            w = cell_w - 1
            h = row_h - 1

            hovered = self.current_gaze == zone

            # Cell background
            bg = CARD_HOVER if hovered else CARD
            c.rect(x, y, w, h, bg)

            # Dwell fill (rises from bottom)
            if hovered and self.dwell_progress > 0.02:
                fill_h = int(h * self.dwell_progress)
                oy = y + h - fill_h
                fill_col = ACCENT_DIM if self.mode == 'GROUP' else GREEN_DIM
                c.rect(x, oy, w, fill_h, fill_col)

            # Border
            if hovered:
                b_col = ACCENT if self.mode == 'GROUP' else GREEN
                c.rect(x, y, w, h, b_col, thickness=3)
            else:
                c.rect(x, y, w, h, BORDER, thickness=1)

            # Zone label (top-left corner of cell)
            c.text(x + 8, y + 4, zone, DIM, size=13)

            # Content
            if self.mode == 'GROUP':
                self._draw_group(c, x, y, w, h, zone, hovered)
            else:
                self._draw_char(c, x, y, w, h, zone, idx, hovered)

        # ── Grid lines (1px) ──
        c.line(cell_w, 0, cell_w, row_h, BORDER, 1)
        c.line(cell_w * 2, 0, cell_w * 2, row_h, BORDER, 1)
        c.line(cell_w, row_h + text_bar_h, cell_w, H, BORDER, 1)
        c.line(cell_w * 2, row_h + text_bar_h, cell_w * 2, H, BORDER, 1)

        # ── MIDDLE: TEXT OUTPUT BAR (between top and bottom zones) ──
        bar_y = row_h
        c.rect(0, bar_y, W, text_bar_h, PANEL)
        c.gradient_h(0, bar_y, W, 1, ACCENT, GREEN)
        c.gradient_h(0, bar_y + text_bar_h - 1, W, 1, ACCENT, GREEN)

        display = self.typed_text[-80:] + "|"
        c.text(6, bar_y + 4, "OUTPUT", MUTED, size=10)
        c.text(6, bar_y + 18, display, WHITE, size=20, bold=True)

        if self.mode == 'GROUP':
            mode_t = "SELECT GROUP"
            mode_c = ACCENT
        else:
            mode_t = f"SELECT CHAR [{self.selected_group}]"
            mode_c = GREEN
        tw, _ = c.text_size(mode_t, size=14, bold=True)
        c.text(W - tw - 6, bar_y + 6, mode_t, mode_c, size=14, bold=True)

        cnt_t = f"{len(self.typed_text)} chars"
        cnw, _ = c.text_size(cnt_t, size=11)
        c.text(W - cnw - 6, bar_y + 28, cnt_t, DIM, size=11)

        # ── Bottom-left overlay: Camera + Eyes + Status (inside BL zone) ──
        # Images row: face, left eye, right eye — flush to bottom-left
        img_h = 68
        img_y = bl_y + bl_h - img_h - 42  # leave room for dwell bar + hint below

        # Face camera
        if face_frame is not None:
            try:
                cam_w = int(img_h * 1.33)
                cam = cv2.resize(face_frame, (cam_w, img_h))
                c.blit(cam, 0, img_y)
                c.rect(0, img_y, cam_w, img_h, BORDER, thickness=1)
                c.text(2, img_y + 2, "FACE", MUTED, size=8)
                next_x = cam_w + 2
            except:
                next_x = 0
        else:
            next_x = 0

        # Left eye
        if eye_left is not None:
            try:
                ew = int(img_h * 1.6)
                el = cv2.resize(eye_left, (ew, img_h))
                c.blit(el, next_x, img_y)
                c.rect(next_x, img_y, ew, img_h, BORDER, thickness=1)
                c.text(next_x + 2, img_y + 2, "L", MUTED, size=8)
                next_x += ew + 2
            except:
                pass

        # Right eye
        if eye_right is not None:
            try:
                ew = int(img_h * 1.6)
                er = cv2.resize(eye_right, (ew, img_h))
                c.blit(er, next_x, img_y)
                c.rect(next_x, img_y, ew, img_h, BORDER, thickness=1)
                c.text(next_x + 2, img_y + 2, "R", MUTED, size=8)
            except:
                pass

        # Dwell progress bar (below images, inside BL)
        dwell_y = img_y + img_h + 4
        dwell_bar_w = min(280, bl_w - 80)
        c.text(4, dwell_y, "DWELL", MUTED, size=10)
        c.progress_bar(50, dwell_y + 2, dwell_bar_w, 10, self.dwell_progress, 1.0,
                       ACCENT if self.mode == 'GROUP' else GREEN)
        pct_t = f"{self.dwell_progress:.0%}"
        c.text(50 + dwell_bar_w + 6, dwell_y, pct_t, TEXT_SEC, size=11)

        # Face status dot (after dwell %)
        face_ok = self.current_gaze is not None
        fc = GREEN if face_ok else RED
        dot_x = 50 + dwell_bar_w + 50
        c.circle(dot_x, dwell_y + 7, 4, fc)
        c.text(dot_x + 8, dwell_y, "OK" if face_ok else "NO", fc, size=10)

        # ── Bottom-right corner: Status (flush) ──
        sy = H - 20
        gz = self.current_gaze or "--"
        gz_t = f"GAZE: {gz}"
        gw, _ = c.text_size(gz_t, size=13, bold=True)
        c.text(W - gw - 6, sy - 40, gz_t, ACCENT, size=13, bold=True)

        conf_col = GREEN if self.confidence > 0.6 else YELLOW if self.confidence > 0.4 else RED
        cf_t = f"CONF: {self.confidence:.0%}"
        cfw, _ = c.text_size(cf_t, size=12)
        c.text(W - cfw - 6, sy - 22, cf_t, conf_col, size=12)

        fps = np.mean(self.fps_hist) if self.fps_hist else 0
        st_t = f"DWELL: {self.DWELL_TIME:.1f}s  |  FPS: {fps:.0f}"
        stw, _ = c.text_size(st_t, size=11)
        c.text(W - stw - 6, sy - 4, st_t, MUTED, size=11)

        # Controls hint (very bottom-center, stays here)
        hint = "ESC: Back  |  C: Clear  |  +/-: Speed"
        hw, _ = c.text_size(hint, size=10)
        c.text((W - hw) // 2, H - 12, hint, MUTED, size=10)

        return c.get_image()

    def _draw_group(self, c, x, y, w, h, zone, hovered):
        """Draw letter group inside cell."""
        chars = CHAR_GROUPS[zone]
        cx = x + w // 2
        cy = y + h // 2

        # Row 1: first 3 chars
        # Row 2: remaining chars
        per_row = 3
        rows = []
        for i in range(0, len(chars), per_row):
            rows.append(chars[i:i+per_row])

        total_rows = len(rows)
        row_h = min(60, h // (total_rows + 1))
        start_y = cy - (total_rows * row_h) // 2

        for ri, row in enumerate(rows):
            ry = start_y + ri * row_h + row_h // 2
            col_w = w // (len(row) + 1)
            for ci, ch in enumerate(row):
                chx = x + col_w * (ci + 1)
                col = WHITE if hovered else TEXT_SEC
                sz = 28 if len(ch) <= 1 else 14
                tw, th = c.text_size(ch, size=sz, bold=True)
                c.text(chx - tw // 2, ry - th // 2, ch, col, size=sz, bold=(len(ch) <= 1))

    def _draw_char(self, c, x, y, w, h, zone, idx, hovered):
        """Draw single character for selection."""
        chars = CHAR_GROUPS[self.selected_group]
        cx = x + w // 2
        cy = y + h // 2

        if idx < len(chars):
            ch = chars[idx]
            col = WHITE if hovered else TEXT_SEC
            if len(ch) <= 1:
                sz = 64
            else:
                sz = 24
            tw, th = c.text_size(ch, size=sz, bold=True)
            c.text(cx - tw // 2, cy - th // 2, ch, col, size=sz, bold=True)
        else:
            tw, th = c.text_size("BACK", size=22, bold=True)
            c.text(cx - tw // 2, cy - th // 2, "BACK", YELLOW, size=22, bold=True)

    def run(self):
        W, H = make_fullscreen(WIN)
        prev_t = time.time()

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = self.mesh.process(rgb)

                feat = None
                face_frame = None
                eye_left = None
                eye_right = None
                if res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0]
                    feat = self.ext.extract(lm, fh, fw)
                    face_frame = self.ext.crop_face(frame, lm, fh, fw)
                    eye_left, eye_right = self.ext.get_eye_crops(frame, lm, fh, fw, scale=3)
                    self.no_face_count = 0
                else:
                    self.no_face_count += 1

                if not self.paused:
                    if feat is not None:
                        self.current_gaze = self.predict_gaze(feat)
                    elif self.no_face_count > 10:
                        self.current_gaze = None
                        self.prediction_buffer.clear()

                    now = time.time()
                    if self.current_gaze and (now - self.last_action_time > self.COOLDOWN):
                        if self.current_gaze == self.dwell_zone:
                            elapsed = now - self.dwell_start
                            self.dwell_progress = min(1.0, elapsed / self.DWELL_TIME)
                            if self.dwell_progress >= 1.0:
                                self.handle_selection(self.dwell_zone)
                                self.dwell_zone = None
                                self.dwell_progress = 0
                        else:
                            self.dwell_zone = self.current_gaze
                            self.dwell_start = now
                            self.dwell_progress = 0
                    else:
                        if not self.current_gaze:
                            self.dwell_zone = None
                            self.dwell_progress = 0
                else:
                    # While paused, clear dwell so it doesn't carry over
                    self.dwell_zone = None
                    self.dwell_progress = 0
                    self.current_gaze = None
                    now = time.time()

                if now - prev_t > 0:
                    self.fps_hist.append(1.0 / (now - prev_t))
                prev_t = now

                display = self.draw(W, H, face_frame, eye_left, eye_right)

                # Pause overlay
                if self.paused:
                    overlay = display.copy()
                    cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
                    display = cv2.addWeighted(display, 0.3, overlay, 0.7, 0)
                    c_p = Canvas(W, H, (0, 0, 0))
                    c_p.cv_img = display
                    pt = "PAUSED"
                    pw2, ph2 = c_p.text_size(pt, size=36, bold=True)
                    c_p.text((W - pw2) // 2, H // 2 - 40, pt, ACCENT, size=36, bold=True)
                    hint = "Press SPACE to resume"
                    hw2, _ = c_p.text_size(hint, size=14)
                    c_p.text((W - hw2) // 2, H // 2 + 10, hint, DIM, size=14)
                    display = c_p.get_image()

                cv2.imshow(WIN, display)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                elif key == 32:  # SPACE — toggle pause
                    self.paused = not self.paused
                elif key in (ord('c'), ord('C')):
                    self.typed_text = ""
                elif key == 8:
                    self.typed_text = self.typed_text[:-1]
                elif key in (ord('+'), ord('=')):
                    self.DWELL_TIME = max(0.3, self.DWELL_TIME - 0.1)
                elif key == ord('-'):
                    self.DWELL_TIME = min(3.0, self.DWELL_TIME + 0.1)
        finally:
            self.cap.release()
            # Don't destroy windows — let the caller manage them
            if self.typed_text:
                print(f"\n  Final text: \"{self.typed_text}\"")
