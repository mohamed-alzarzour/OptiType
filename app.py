#!/usr/bin/env python3
"""
OptiType — Eye-Based Typing System
=====================================================
Fullscreen. Zero margins. PIL text rendering.

Usage:  python app.py
"""

import os
import sys
import platform

# ── Platform-safe env setup (must happen before cv2 import) ──
if platform.system() == 'Linux':
    for _d in ['/usr/share/fonts', '/usr/share/fonts/truetype']:
        if os.path.isdir(_d):
            os.environ['QT_QPA_FONTDIR'] = _d
            break
    os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

# Suppress cosmetic warnings from Qt, OpenCV, MediaPipe, TensorFlow
os.environ.setdefault('QT_LOGGING_RULES',
                      '*.debug=false;qt.qpa.*=false;qt.text.*=false')
os.environ.setdefault('OPENCV_LOG_LEVEL', 'SILENT')
os.environ.setdefault('QT_FONT_DPI', '96')          # Prevent negative font sizes
os.environ.setdefault('GLOG_minloglevel', '2')       # Silence MediaPipe/abseil INFO/WARN
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')   # Silence TFLite INFO/WARN/ERROR
os.environ.setdefault('ABSL_MIN_LOG_LEVEL', '2')     # Silence abseil warnings

import cv2
import json
import time
import shutil
import numpy as np
import threading
from datetime import datetime

from paths import APP_DIR, USER_DATA_DIR, ensure_user_dirs
from ui_theme import (Canvas, BG_DARK, BG, PANEL, CARD, CARD_HOVER, SURFACE,
                      BORDER, BORDER_LT, TEXT, TEXT_SEC, DIM, MUTED,
                      ACCENT, ACCENT_DIM, GREEN, GREEN_DIM, YELLOW, RED, RED_DIM,
                      WHITE, BLACK, make_fullscreen, get_screen_size, show_confirm)

CONFIG_FILE = os.path.join(USER_DATA_DIR, 'config.json')
WIN = 'OptiType'

DEFAULT_CONFIG = {
    'camera_index': -1,
    'dwell_time': 1.8,
    'confidence_threshold': 0.4,
    'smooth_window': 7,
    'cooldown': 1.2,
    # Improve Accuracy settings (independent from Default Creator)
    'ia_rounds': 3,
    'ia_sec_per_visit': 8,
    'ia_countdown': 2.0,
    'ia_move_interval': 0.5,
    'ia_sample_interval': 0.10,
    'ia_zone_size': 6,
    'ia_randomize_order': True,
    'ia_show_symbols': True,
}


def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r') as f:
            cfg = json.load(f)
        for k, v in DEFAULT_CONFIG.items():
            cfg.setdefault(k, v)
        return cfg
    return dict(DEFAULT_CONFIG)


def save_config(cfg):
    with open(CONFIG_FILE, 'w') as f:
        json.dump(cfg, f, indent=2)


# ==============================================================================
# Background Loading System
# ==============================================================================
_bg_state = {
    'cameras_ready': False,
    'cameras': [],
    'model_data': None,
    'history': None,
    'model_ready': False,
    'status': 'Starting...',
}
_bg_lock = threading.Lock()


def _bg_detect_cameras():
    """Background: detect cameras without blocking UI."""
    with _bg_lock:
        _bg_state['status'] = 'Detecting cameras...'
    cams = detect_cameras(force=True)
    with _bg_lock:
        _bg_state['cameras'] = cams
        _bg_state['cameras_ready'] = True
        _bg_state['status'] = 'Cameras ready'


def _bg_load_model():
    """Background: load model and history."""
    with _bg_lock:
        _bg_state['status'] = 'Loading model...'
    import train_model
    dm = os.path.join(USER_DATA_DIR, 'models', 'default_model.pkl')
    if not os.path.exists(dm):
        train_model.train_default_model()
    cm = os.path.join(USER_DATA_DIR, 'models', 'current_model.pkl')
    if not os.path.exists(cm) and os.path.exists(dm):
        shutil.copy2(dm, cm)
    model_data = train_model.load_model()
    history = train_model.load_history()
    with _bg_lock:
        _bg_state['model_data'] = model_data
        _bg_state['history'] = history
        _bg_state['model_ready'] = True
        _bg_state['status'] = 'Ready'


def refresh_model_cache():
    """Reload model/history from disk into cache (called after training)."""
    import train_model
    model_data = train_model.load_model()
    history = train_model.load_history()
    with _bg_lock:
        _bg_state['model_data'] = model_data
        _bg_state['history'] = history


_cached_cameras = None

def detect_cameras(force=False):
    """Detect available cameras. Results are cached permanently until force=True."""
    global _cached_cameras
    if not force and _cached_cameras is not None:
        return _cached_cameras

    cams = []
    indices = list(range(10))
    if platform.system() == 'Linux':
        indices = []
        for entry in sorted(os.listdir('/dev')):
            if entry.startswith('video'):
                idx = int(entry.replace('video', ''))
                sys_path = f'/sys/class/video4linux/{entry}'
                if os.path.exists(sys_path):
                    try:
                        with open(f'{sys_path}/name') as f:
                            nm = f.read().strip()
                        if 'metadata' in nm.lower():
                            continue
                    except:
                        pass
                indices.append(idx)
    cam_num = 1
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2 if platform.system() == 'Linux' else cv2.CAP_ANY)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cams.append({
                    'index': idx,
                    'label': f'Camera {cam_num}',
                    'resolution': f'{w}x{h}',
                })
                cam_num += 1
            cap.release()

    _cached_cameras = cams
    return cams


def _camera_label(cam_idx):
    """Get friendly label for a camera index."""
    cams = detect_cameras()
    for cam in cams:
        if cam['index'] == cam_idx:
            return f"{cam['label']} ({cam['resolution']})"
    return f"Camera {cam_idx}" if cam_idx >= 0 else "Not set"


def choose_camera_terminal():
    print("\n  Detecting cameras...")
    cams = detect_cameras(force=True)
    if not cams:
        print("  No cameras found!")
        return -1
    if len(cams) == 1:
        print(f"  Using {cams[0]['label']} ({cams[0]['resolution']})")
        return cams[0]['index']
    print(f"\n  Found {len(cams)} cameras:")
    for i, cam in enumerate(cams):
        print(f"    [{i+1}] {cam['label']} — {cam['resolution']}")
    while True:
        try:
            choice = int(input(f"\n  Select (1-{len(cams)}): "))
            if 1 <= choice <= len(cams):
                return cams[choice - 1]['index']
        except (ValueError, EOFError):
            pass


# ==============================================================================
# Error display (visible even without console)
# ==============================================================================
def _show_error_screen(error_msg):
    """Show error on screen so the user can see it in frozen builds."""
    W, H = make_fullscreen(WIN)
    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, RED, YELLOW)

        c.text(20, 20, "⚠  ERROR", RED, size=24, bold=True)
        c.text(20, 58, "OptiType encountered an error:", DIM, size=14)

        # Word-wrap the error message
        max_chars = max(40, W // 10)
        lines = []
        for i in range(0, len(error_msg), max_chars):
            lines.append(error_msg[i:i + max_chars])

        y = 95
        for line in lines[:8]:  # Max 8 lines
            c.text(20, y, line, TEXT, size=14)
            y += 22

        c.text(20, y + 20, "Press any key to return to menu...", MUTED, size=13)
        c.gradient_h(0, H - 2, W, 2, RED, YELLOW)

        cv2.imshow(WIN, c.get_image())
        if cv2.waitKey(1) & 0xFF != 255:
            break


def _run_with_spinner(title, subtitle, func, *args, **kwargs):
    """Run func() in background thread while showing animated spinner on main thread.

    OpenCV GUI (imshow/waitKey) MUST run on the main thread.
    The heavy work (training, evaluation) runs in a daemon thread.
    """
    result_box = [None]
    error_box = [None]
    done = threading.Event()

    def _worker():
        try:
            result_box[0] = func(*args, **kwargs)
        except Exception as e:
            error_box[0] = e
        finally:
            done.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    # Spinner animation on main thread
    W, H = get_screen_size()
    cx, cy = W // 2, H // 2 + 30
    radius = 28
    n_dots = 10
    frame = 0

    while not done.is_set():
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        # Title (centered)
        tw, _ = c.text_size(title, size=22, bold=True)
        c.text((W - tw) // 2, H // 2 - 50, title, ACCENT, size=22, bold=True)

        if subtitle:
            sw, _ = c.text_size(subtitle, size=14)
            c.text((W - sw) // 2, H // 2 - 20, subtitle, DIM, size=14)

        # Rotating dots
        img = c.get_image()
        angle_offset = frame * 8

        for i in range(n_dots):
            angle_deg = angle_offset + i * (360 / n_dots)
            angle_rad = np.radians(angle_deg)
            dx = int(cx + radius * np.cos(angle_rad))
            dy = int(cy + radius * np.sin(angle_rad))

            alpha = 1.0 - (i / n_dots) * 0.8
            dot_size = max(2, int(5 * alpha))

            frac = i / n_dots
            r = int(ACCENT[0] * (1 - frac) + GREEN[0] * frac)
            g = int(ACCENT[1] * (1 - frac) + GREEN[1] * frac)
            b = int(ACCENT[2] * (1 - frac) + GREEN[2] * frac)

            cv2.circle(img, (dx, dy), dot_size, (r, g, b), -1, cv2.LINE_AA)

        c.gradient_h(0, H - 2, W, 2, ACCENT, GREEN)
        cv2.imshow(WIN, img)
        cv2.waitKey(40)
        frame += 1

    t.join(timeout=5)

    if error_box[0]:
        raise error_box[0]
    return result_box[0]


# ==============================================================================
# Robust camera open (shared)
# ==============================================================================
def _open_camera_robust(cam_idx):
    """Try to open camera with fallback across backends and indices."""
    backends = (
        [cv2.CAP_V4L2, cv2.CAP_ANY]
        if platform.system() == 'Linux'
        else [cv2.CAP_ANY]
    )
    for backend in backends:
        cap = cv2.VideoCapture(cam_idx, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        cap.release()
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


# ==============================================================================
# Main Menu
# ==============================================================================
def show_main_menu(config):
    W, H = make_fullscreen(WIN)

    items = [
        ("Start OptiType", "Launch gaze typing interface"),
        ("Improve Accuracy", "Collect new data & retrain model"),
        ("Training History", "Manage data sessions"),
        ("Settings", "Camera, timing, thresholds"),
    ]
    selected = 0

    while True:
        # Refresh model data each frame (so settings changes show immediately)
        with _bg_lock:
            model_data = _bg_state['model_data']
            history = _bg_state['history']
            model_ready = _bg_state['model_ready']

        c = Canvas(W, H, BG_DARK)

        # ── Top accent line (flush to top edge) ──
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        # ── Title (flush to top-left corner) ──
        c.text(0, 8, "  OPTITYPE", ACCENT, size=24, bold=True)
        c.text(0, 38, "  Eye-Based Typing System", TEXT, size=18, bold=True)

        c.text(12, 68, "Gaze-Based Text Input", DIM, size=13)

        # ── Left panel: Menu items ──
        panel_w = W // 2 - 10
        item_h = 62
        item_gap = 6
        total_items_h = len(items) * (item_h + item_gap) - item_gap
        items_y = max(100, (H - total_items_h) // 2)

        for i, (label, desc) in enumerate(items):
            y = items_y + i * (item_h + item_gap)
            is_sel = i == selected

            # Card (flush to left edge)
            bg = CARD_HOVER if is_sel else CARD
            c.rect(0, y, panel_w, item_h, bg)
            if is_sel:
                c.rect(0, y, 4, item_h, ACCENT)  # Left accent bar
                c.rect(0, y, panel_w, item_h, ACCENT, thickness=1)
            else:
                c.rect(panel_w, y, 1, item_h, BORDER)  # Right edge line

            # Number
            num_x = 14
            c.text(num_x, y + 12, str(i + 1), ACCENT if is_sel else MUTED, size=22, bold=True)

            # Label
            c.text(48, y + 10, label, WHITE if is_sel else TEXT, size=18, bold=is_sel)

            # Description
            c.text(48, y + 36, desc, DIM, size=12)

        # ── Right panel: Model status (aligned with left panel) ──
        rx = W // 2 + 10
        rw = W // 2 - 10
        ry = items_y
        panel_h = total_items_h

        c.rect(rx, ry, rw, panel_h, CARD)
        c.rect(rx, ry, rw, panel_h, BORDER, thickness=1)

        # Header
        c.text(rx + 16, ry + 10, "MODEL STATUS", ACCENT, size=14, bold=True)
        c.line(rx + 16, ry + 34, rx + rw - 16, ry + 34, BORDER, 1)

        iy = ry + 48
        row_h = 36
        panel_bottom = ry + panel_h - 10  # don't draw past this

        if model_data:
            # Algorithm
            if iy + row_h <= panel_bottom:
                c.text(rx + 16, iy, "Algorithm", DIM, size=12)
                mn = model_data.get('model_name', 'N/A')
                tw, _ = c.text_size(mn, size=14, bold=True)
                c.text(rx + rw - tw - 16, iy, mn, TEXT, size=14, bold=True)
                iy += row_h

            # Accuracy
            if iy + 40 <= panel_bottom:
                acc = model_data.get('accuracy', 0)
                ac = GREEN if acc > 0.9 else YELLOW if acc > 0.7 else RED
                c.text(rx + 16, iy, "Accuracy", DIM, size=12)
                at = f"{acc:.1%}"
                aw, _ = c.text_size(at, size=18, bold=True)
                c.text(rx + rw - aw - 16, iy - 4, at, ac, size=18, bold=True)
                iy += 10
                c.progress_bar(rx + 16, iy + 10, rw - 32, 6, acc, 1.0, ac)
                iy += 30

            # Samples
            if iy + row_h <= panel_bottom:
                c.text(rx + 16, iy, "Samples", DIM, size=12)
                st = f"{model_data.get('n_samples', 0):,}"
                sw, _ = c.text_size(st, size=14)
                c.text(rx + rw - sw - 16, iy, st, TEXT, size=14)
                iy += row_h

            # Sessions
            if iy + row_h <= panel_bottom:
                n_sess = len([e for e in history.get('entries', []) if e.get('active', True)])
                c.text(rx + 16, iy, "User Sessions", DIM, size=12)
                ss = str(n_sess)
                ssw, _ = c.text_size(ss, size=14)
                c.text(rx + rw - ssw - 16, iy, ss, TEXT, size=14)
                iy += row_h

            # Last trained
            if iy + row_h <= panel_bottom:
                trained = model_data.get('trained_at', '')
                if trained:
                    try:
                        dt = datetime.fromisoformat(trained)
                        c.text(rx + 16, iy, "Last Trained", DIM, size=12)
                        ds = dt.strftime('%b %d, %Y  %H:%M')
                        dw, _ = c.text_size(ds, size=12)
                        c.text(rx + rw - dw - 16, iy, ds, DIM, size=12)
                    except:
                        pass
                iy += row_h

            # Base model
            if iy + row_h <= panel_bottom:
                bs = history.get('base_samples', 0)
                ba = history.get('base_accuracy', 0)
                c.text(rx + 16, iy, "Base Model", DIM, size=12)
                bt = f"{bs:,} samples / {ba:.1%}"
                bw, _ = c.text_size(bt, size=12)
                c.text(rx + rw - bw - 16, iy, bt, MUTED, size=12)
        else:
            c.text(rx + rw // 2 - 60, ry + panel_h // 2, "No model yet", YELLOW, size=16)

        # ── Bottom bar (flush to bottom edge) ──
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        hint = "UP/DOWN: Navigate  |  ENTER: Select  |  1-4: Quick  |  ESC: Exit"
        hw, _ = c.text_size(hint, size=12)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        # Camera status (bottom-left, flush)
        cam_idx = config.get('camera_index', -1)
        with _bg_lock:
            cam_ready = _bg_state['cameras_ready']
        cam_col = GREEN if cam_idx >= 0 else (YELLOW if not cam_ready else RED)
        c.circle(12, H - 16, 4, cam_col)
        if cam_idx >= 0:
            c.text(20, H - 24, _camera_label(cam_idx), cam_col, size=11)
        elif not cam_ready:
            c.text(20, H - 24, "Detecting cameras...", YELLOW, size=11)
        else:
            c.text(20, H - 24, "No camera", RED, size=11)

        # Loading indicator (bottom-right)
        if not model_ready:
            with _bg_lock:
                status = _bg_state['status']
            sw, _ = c.text_size(status, size=11)
            c.text(W - sw - 12, H - 24, status, YELLOW, size=11)

        cv2.imshow(WIN, c.get_image())

        key = cv2.waitKey(25) & 0xFF
        if key == 27:
            return -1
        elif key in (13, 10):
            return selected + 1
        elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
            return key - ord('0')
        elif key in (82, 0):
            selected = (selected - 1) % len(items)
        elif key in (84, 1):
            selected = (selected + 1) % len(items)


# ==============================================================================
# Improve Accuracy
# ==============================================================================
def run_improve_accuracy(config):
    import train_model
    import session_evaluator
    from features import FeatureExtractor, FEATURE_NAMES, POSITIONS
    from mediapipe_compat import FaceMesh

    cam_idx = config.get('camera_index', 0)
    cap = _open_camera_robust(cam_idx)
    if not cap or not cap.isOpened():
        _show_error_screen(f"Camera failed (index={cam_idx}). Check Settings → Camera.")
        return

    mesh = FaceMesh(max_num_faces=1, refine_landmarks=True)
    ext = FeatureExtractor()

    W, H = make_fullscreen(WIN)
    samples = {p: [] for p in POSITIONS}
    import random

    # Read IA-specific settings from config
    rounds = config.get('ia_rounds', 3)
    sec_per_visit = config.get('ia_sec_per_visit', 8)
    countdown = config.get('ia_countdown', 2.0)
    move_interval = config.get('ia_move_interval', 0.5)
    min_samp = config.get('ia_sample_interval', 0.10)
    zone_div = config.get('ia_zone_size', 6)
    randomize = config.get('ia_randomize_order', True)
    show_syms = config.get('ia_show_symbols', True)

    FOCUS_SYMBOLS = list('ABCDEFGHJKLMNPQRSTUVWXYZ123456789')

    # Zone layout
    zone_w = W // zone_div
    zone_h = H // zone_div
    pad = 4
    zone_bounds = {
        'TL': (pad,              pad,              zone_w,            zone_h),
        'TM': (W // 2 - zone_w // 2, pad,          W // 2 + zone_w // 2, zone_h),
        'TR': (W - zone_w,       pad,              W - pad,           zone_h),
        'BL': (pad,              H - zone_h,       zone_w,            H - pad),
        'BM': (W // 2 - zone_w // 2, H - zone_h,  W // 2 + zone_w // 2, H - pad),
        'BR': (W - zone_w,       H - zone_h,       W - pad,           H - pad),
    }
    cx_screen, cy_screen = W // 2, H // 2

    from default_model_creator.creator import _outer_edge_point

    # Build round-based schedule
    schedule = []
    for r in range(rounds):
        order = list(POSITIONS)
        if randomize:
            random.shuffle(order)
        schedule.extend(order)
    total_visits = len(schedule)

    # Info strip
    info_top = zone_h + 10
    info_bot = H - zone_h - 10
    info_h = info_bot - info_top

    paused = False
    pause_start = 0
    last_sample_time = 0

    for vi, pos in enumerate(schedule):
        x1, y1, x2, y2 = zone_bounds[pos]
        tx, ty = _outer_edge_point(x1, y1, x2, y2, cx_screen, cy_screen)
        last_move = 0
        start = time.time()
        paused_total = 0
        focus_sym = random.choice(FOCUS_SYMBOLS)
        current_round = vi // len(POSITIONS) + 1

        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)

            now = time.time()
            if paused:
                elapsed = pause_start - start - paused_total
            else:
                elapsed = now - start - paused_total

            collecting = elapsed > countdown and not paused
            remain = max(0, sec_per_visit + countdown - elapsed)

            if collecting and (elapsed - last_move) > move_interval:
                tx, ty = _outer_edge_point(x1, y1, x2, y2, cx_screen, cy_screen)
                focus_sym = random.choice(FOCUS_SYMBOLS)
                last_move = elapsed

            # Sample with throttling
            if collecting and res.multi_face_landmarks and (now - last_sample_time) >= min_samp:
                lm = res.multi_face_landmarks[0]
                feat = ext.extract(lm, fh, fw)
                if feat:
                    samples[pos].append(feat)
                    last_sample_time = now

            c = Canvas(W, H, BG_DARK)
            c.rect(x1, y1, x2 - x1, y2 - y1, BORDER, thickness=1)
            zw_t, _ = c.text_size(pos, size=14, bold=True)
            c.text((x1 + x2) // 2 - zw_t // 2, y1 + 6, pos, DIM, size=14, bold=True)

            # Target dot + optional focus symbol
            if not paused:
                pulse = int(16 * (1 + 0.3 * np.sin(elapsed * 4)))
                dot_col = GREEN if collecting else YELLOW
                c.circle(tx, ty, pulse + 10, dot_col, 1)
                c.circle(tx, ty, pulse, dot_col)
                if show_syms:
                    sym_w, sym_h = c.text_size(focus_sym, size=18, bold=True)
                    c.text(tx - sym_w // 2, ty - sym_h // 2, focus_sym, BG_DARK, size=18, bold=True)
                else:
                    c.circle(tx, ty, 4, WHITE)

            # Center info strip
            center_y = info_top + info_h // 2
            c.text(W // 2 - 90, info_top + 8, "IMPROVE ACCURACY", ACCENT, size=16, bold=True)

            overall = (vi * (sec_per_visit + countdown) + elapsed) / (total_visits * (sec_per_visit + countdown))
            c.progress_bar(W // 4, info_top + 34, W // 2, 6, overall, 1.0, ACCENT)

            pos_t = f"Position: {pos}"
            pw_t, _ = c.text_size(pos_t, size=22, bold=True)
            c.text((W - pw_t) // 2, center_y - 30, pos_t, WHITE, size=22, bold=True)

            ctr_t = f"Round {current_round}/{rounds}  \u2022  Visit {vi + 1}/{total_visits}"
            cw_t, _ = c.text_size(ctr_t, size=14)
            c.text((W - cw_t) // 2, center_y, ctr_t, DIM, size=14)

            if paused:
                st = "PAUSED \u2014 press SPACE to resume"
                sc = YELLOW
            elif collecting:
                n = sum(len(v) for v in samples.values())
                st = f"Collecting... {n} total samples"
                sc = GREEN
            else:
                st = "Get ready \u2014 look at the target"
                sc = YELLOW
            sw, _ = c.text_size(st, size=15)
            c.text((W - sw) // 2, center_y + 28, st, sc, size=15)

            rt = f"{remain:.1f}s remaining"
            rw_t, _ = c.text_size(rt, size=13)
            c.text((W - rw_t) // 2, center_y + 54, rt, DIM, size=13)



            c.text(W // 2 - 80, info_bot - 10, "SPACE: Pause  |  ESC: Cancel", MUTED, size=10)

            cv2.imshow(WIN, c.get_image())
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                cap.release()
                return
            elif key == 32:
                if paused:
                    paused_total += time.time() - pause_start
                    paused = False
                else:
                    pause_start = time.time()
                    paused = True
            if not paused and elapsed > sec_per_visit + countdown:
                break

    cap.release()

    # ── Processing Data (fast — no spinner needed) ──
    import pandas as pd
    rows = []
    for pos, feats in samples.items():
        for feat in feats:
            row = {'position': pos, 'timestamp': datetime.now().isoformat()}
            row.update(feat)
            rows.append(row)
    if not rows:
        return

    sname = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    spath = os.path.join(USER_DATA_DIR, 'data', 'user_sessions', sname)
    os.makedirs(os.path.dirname(spath), exist_ok=True)
    pd.DataFrame(rows).to_csv(spath, index=False)

    # ── Evaluating Quality (animated spinner) ──
    report = _run_with_spinner(
        "Evaluating quality...", f"{len(rows)} samples collected",
        session_evaluator.evaluate_session, spath)
    show_quality_report(report, sname, spath)


def show_quality_report(report, sname, spath):
    import train_model

    W, H = make_fullscreen(WIN)
    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        pw, ph = 540, 420
        px, py = (W - pw) // 2, (H - ph) // 2

        c.rounded_rect(px, py, pw, ph, CARD, radius=10)
        c.rounded_rect(px, py, pw, ph, BORDER, radius=10, thickness=1)

        c.text(px + pw // 2 - 100, py + 12, "SESSION QUALITY REPORT", ACCENT, size=15, bold=True)
        c.line(px + 16, py + 38, px + pw - 16, py + 38, BORDER, 1)

        y = py + 50
        lx = px + 20
        rx = px + pw - 20

        c.text(lx, y, "Samples", DIM, size=13)
        st = str(report['samples'])
        sw, _ = c.text_size(st, size=14, bold=True)
        c.text(rx - sw, y, st, TEXT, size=14, bold=True)
        y += 28

        pos_str = "  ".join([f"{p}:{report['per_position'].get(p, 0)}" for p in ['TL','TM','TR','BL','BM','BR']])
        c.text(lx, y, pos_str, MUTED, size=11)
        y += 32

        cons = report['consistency']
        cc = GREEN if cons > 0.7 else YELLOW if cons > 0.5 else RED
        cl = "Good" if cons > 0.7 else "Fair" if cons > 0.5 else "Poor"
        c.text(lx, y, "Consistency", DIM, size=13)
        ct = f"{cons:.0%} {cl}"
        cw, _ = c.text_size(ct, size=14, bold=True)
        c.text(rx - cw, y, ct, cc, size=14, bold=True)
        y += 8
        c.progress_bar(lx, y + 14, pw - 40, 6, cons, 1.0, cc)
        y += 32

        op = report['outlier_pct']
        oc = GREEN if op < 5 else YELLOW if op < 15 else RED
        c.text(lx, y, "Outliers", DIM, size=13)
        ot = f"{report['outlier_count']}/{report['samples']} ({op:.1f}%)"
        ow, _ = c.text_size(ot, size=13)
        c.text(rx - ow, y, ot, oc, size=13)
        y += 36

        c.line(lx, y, rx, y, BORDER, 1)
        y += 10
        c.text(lx, y, "IMPACT ON MODEL", ACCENT, size=13, bold=True)
        y += 28

        ab = report['accuracy_before']
        aa = report['accuracy_after']
        delta = report['accuracy_delta']
        dc = GREEN if delta > 0 else YELLOW if delta == 0 else RED
        ds = f"+{delta:.1%}" if delta > 0 else f"{delta:.1%}"

        c.text(lx, y, f"Current: {ab:.1%}", DIM, size=13)
        pt = f"Predicted: {aa:.1%} ({ds})"
        pw2, _ = c.text_size(pt, size=14, bold=True)
        c.text(rx - pw2, y, pt, dc, size=14, bold=True)
        y += 40

        c.line(lx, y, rx, y, BORDER, 1)
        y += 12
        rec = report['recommendation']
        if rec == 'KEEP':
            c.text(lx, y, "RECOMMENDATION:  KEEP", GREEN, size=14, bold=True)
        else:
            c.text(lx, y, "RECOMMENDATION:  DELETE", RED, size=14, bold=True)
        y += 22
        c.text(lx, y, report['reason'], DIM, size=11)

        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        hint = "[K] Keep & Train    [D] Delete    [ESC] Cancel"
        hw, _ = c.text_size(hint, size=12)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key in (ord('k'), ord('K')):
            try:
                _keep_session(sname, spath, report)
            except Exception as e:
                _show_error_screen(f"Training failed: {e}")
            return
        elif key in (ord('d'), ord('D'), 27):
            if os.path.exists(spath):
                os.remove(spath)
            return


def _keep_session(sname, spath, report):
    import train_model

    # Save history (fast — no spinner needed)
    history = train_model.load_history()
    eid = len(history.get('entries', [])) + 1
    history.setdefault('entries', []).append({
        'id': eid, 'date': datetime.now().isoformat(),
        'session_file': sname, 'samples_added': report['samples'],
        'outliers_removed': report['outlier_count'],
        'consistency_score': report['consistency'],
        'accuracy_before': report['accuracy_before'],
        'accuracy_after': report['accuracy_after'],
        'active': True,
    })
    train_model.save_history(history)

    # Training (heavy — animated spinner)
    m, a, n, name, results = _run_with_spinner(
        "Training model...", "Building prediction model from all data",
        train_model.retrain_current)
    if m:
        print(f"  Best: {name} — {a:.1%} ({n} samples)")


# ==============================================================================
# Training History
# ==============================================================================
def show_training_history():
    import train_model
    W, H = make_fullscreen(WIN)
    selected = 0

    while True:
        history = train_model.load_history()
        entries = history.get('entries', [])
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        c.text(0, 6, "  TRAINING HISTORY", ACCENT, size=16, bold=True)
        et = f"{len(entries)} sessions"
        ew, _ = c.text_size(et, size=13)
        c.text(W - ew - 8, 8, et, DIM, size=13)

        bs = history.get('base_samples', 0)
        ba = history.get('base_accuracy', 0)
        c.text(12, 30, f"Base: {bs:,} samples, {ba:.1%}", DIM, size=11)

        if not entries:
            c.text(W // 2 - 80, H // 2, "No sessions yet", DIM, size=16)
        else:
            y = 52
            cols = [8, 40, 200, 330, 430, 570]
            hdrs = ["#", "Date", "Samples", "Quality", "Accuracy", "Status"]
            for ci, h in enumerate(hdrs):
                c.text(cols[ci], y, h, MUTED, size=11)
            c.line(8, y + 18, W - 8, y + 18, BORDER, 1)
            y += 24

            rh = 28
            max_r = (H - 160) // rh
            s0 = max(0, selected - max_r + 1) if selected >= max_r else 0

            for i in range(s0, min(len(entries), s0 + max_r)):
                e = entries[i]
                sel = i == selected
                act = e.get('active', True)
                col = TEXT if act else DIM

                if sel:
                    c.rect(0, y - 2, W, rh, CARD_HOVER)
                    c.rect(0, y - 2, 3, rh, ACCENT)

                c.text(cols[0], y + 2, str(e.get('id', i + 1)), col, size=12)
                try:
                    dt = datetime.fromisoformat(e['date'])
                    c.text(cols[1], y + 2, dt.strftime('%b %d %H:%M'), col, size=12)
                except:
                    c.text(cols[1], y + 2, str(e.get('date', ''))[:16], col, size=12)

                c.text(cols[2], y + 2, str(e.get('samples_added', 0)), col, size=12)

                cons = e.get('consistency_score', 0)
                cc = GREEN if cons > 0.7 else YELLOW if cons > 0.5 else RED
                c.text(cols[3], y + 2, f"{cons:.0%}", cc if act else DIM, size=12)

                ab = e.get('accuracy_before', 0)
                aa = e.get('accuracy_after', 0)
                d = aa - ab
                ds = f"{d:+.1%}" if d != 0 else "0%"
                c.text(cols[4], y + 2, f"{ab:.1%} -> {ds}", col, size=12)

                sc = GREEN if act else RED
                c.text(cols[5], y + 2, "Active" if act else "Removed", sc, size=12)


                y += rh

            # Accuracy comparison
            y = H - 80
            c.line(8, y, W - 8, y, BORDER, 1)
            y += 8
            c.text(8, y, "Base", DIM, size=11)
            c.progress_bar(60, y + 2, W // 3, 8, ba, 1.0, DIM)
            c.text(60 + W // 3 + 8, y, f"{ba:.1%}", DIM, size=11)
            y += 20
            md = train_model.load_model()
            if md:
                ca = md.get('accuracy', 0)
                cc = GREEN if ca >= ba else RED
                c.text(8, y, "Now", cc, size=11)
                c.progress_bar(60, y + 2, W // 3, 8, ca, 1.0, cc)
                c.text(60 + W // 3 + 8, y, f"{ca:.1%}", cc, size=11)

        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        hint = "UP/DOWN: Select  |  [D] Delete/Restore  |  ESC: Back"
        hw, _ = c.text_size(hint, size=11)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=11)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:
            return
        elif key in (82, 0) and entries:
            selected = (selected - 1) % len(entries)
        elif key in (84, 1) and entries:
            selected = (selected + 1) % len(entries)
        elif key in (ord('d'), ord('D')) and entries:
            e = entries[selected]
            e['active'] = not e.get('active', True)
            train_model.save_history(history)
            print(f"  #{e['id']}: {'Restored' if e['active'] else 'Removed'}")
            train_model.retrain_current()
            print("  Model retrained.")


# ==============================================================================
# Settings
# ==============================================================================
def show_settings(config):
    W, H = make_fullscreen(WIN)
    selected = 0

    import train_model as tm
    import time as _time
    model_keys = tm.MODEL_ORDER
    model_names = {k: tm.MODEL_CONFIGS[k]['name'] for k in model_keys}

    # Load accuracies from saved model (all_results cache)
    md = tm.load_model()
    model_accuracies = {}
    if md and 'all_results' in md:
        for r in md['all_results']:
            model_accuracies[r['key']] = r['accuracy']

    # If no cached results, train all models once to get accuracies
    if not model_accuracies:
        splash = Canvas(W, H, BG_DARK)
        splash.text(W // 2 - 80, H // 2 - 10, "Evaluating models...", ACCENT, size=16, bold=True)
        splash.text(W // 2 - 60, H // 2 + 16, "This may take a moment", DIM, size=12)
        cv2.imshow(WIN, splash.get_image())
        cv2.waitKey(1)

        data = tm.assemble_dataset()
        if len(data) >= 30:
            results = tm.train_all_models(data)
            for r in results:
                model_accuracies[r['key']] = r['accuracy']

    # Detect current model
    current_model_name = md.get('model_name', 'SVM (RBF)') if md else 'SVM (RBF)'
    current_model_key = 'SVM'
    for k, cfg in tm.MODEL_CONFIGS.items():
        if cfg['name'] == current_model_name:
            current_model_key = k
            break
    config.setdefault('model_key', current_model_key)

    # Snapshot of original config for dirty detection
    original = dict(config)

    def _fmt_model(v):
        name = model_names.get(v, v)
        acc = model_accuracies.get(v)
        if acc is not None:
            return f"{name}  ({acc:.1%})"
        return name

    settings = [
        (None,                     'CAMERA',              None,                                'section'),
        ('camera_index', 'Camera', lambda v: _camera_label(v)),
        ('_refresh_cameras',       'Refresh Cameras',     None,                                'action'),

        (None,                     'MODEL',               None,                                'section'),
        ('model_key', 'Model', _fmt_model),
        ('confidence_threshold', 'Confidence', lambda v: f"{v:.0%}"),

        (None,                     'TYPING',              None,                                'section'),
        ('dwell_time', 'Dwell Time', lambda v: f"{v:.1f}s"),
        ('smooth_window', 'Smoothing', lambda v: f"{v} frames"),
        ('cooldown', 'Cooldown', lambda v: f"{v:.1f}s"),

        (None,                     'IMPROVE ACCURACY',    None,                                'section'),
        ('ia_rounds',          'Rounds',            lambda v: f"{v}"),
        ('ia_sec_per_visit',   'Sec per Visit',     lambda v: f"{v}s"),
        ('ia_countdown',       'Countdown',         lambda v: f"{v:.1f}s"),
        ('ia_move_interval',   'Target Move Speed', lambda v: f"{v:.1f}s"),
        ('ia_sample_interval', 'Sample Interval',   lambda v: f"{int(v*1000)}ms"),
        ('ia_zone_size',       'Zone Size',         lambda v: f"1/{v} (~{100//v}%)"),
        ('ia_randomize_order', 'Randomize Order',   lambda v: "Yes" if v else "No"),
        ('ia_show_symbols',    'Show Symbols',      lambda v: "Yes" if v else "No"),
    ]

    # Selectable indices (skip section headers, include action items)
    selectable = [i for i in range(len(settings))
                  if not (len(settings[i]) == 4 and settings[i][3] == 'section')]
    selected_idx = 0
    total_selectable = len(selectable) + 3  # +3 for Edit Dataset + Reset + About Us
    saved_flash = 0
    scroll_offset = 0
    cam_refresh_flash = 0

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)
        c.text(0, 6, "  SETTINGS", ACCENT, size=16, bold=True)

        cw = min(520, W - 40)
        cx = (W - cw) // 2
        ch = 46
        section_h = 28
        gap = 4

        # Calculate total content height
        th = 0
        for s in settings:
            th += section_h + gap if (len(s) == 4 and s[3] == 'section') else ch + gap
        th += 3 * (ch + 10) + 20  # 3 buttons + spacing

        # Viewport: area between header (y=30) and bottom bar (y=H-32)
        viewport_top = 30
        viewport_bot = H - 38
        viewport_h = viewport_bot - viewport_top

        # Calculate the Y position of the selected item within total content
        sel_y = 0
        for i, s in enumerate(settings):
            is_section = (len(s) == 4 and s[3] == 'section')
            item_h = section_h + gap if is_section else ch + gap
            # Check if this is the selected item
            if not is_section:
                sel_list_idx = [j for j in range(len(selectable)) if selectable[j] == i]
                if sel_list_idx and sel_list_idx[0] == selected_idx:
                    break
            # Check if selected_idx points to a button
            if selected_idx >= len(selectable):
                # Will be after all settings
                pass
            sel_y += item_h
        # For button selections
        if selected_idx >= len(selectable):
            sel_y = th - 3 * (ch + 10) + (selected_idx - len(selectable)) * (ch + 10)

        # Auto-scroll to keep selected item visible (with padding)
        scroll_pad = ch + 20
        if sel_y - scroll_offset < scroll_pad:
            scroll_offset = max(0, sel_y - scroll_pad)
        elif sel_y - scroll_offset > viewport_h - scroll_pad - ch:
            scroll_offset = sel_y - viewport_h + scroll_pad + ch

        scroll_offset = max(0, min(scroll_offset, max(0, th - viewport_h)))

        # Start position with scroll offset
        sy = viewport_top - scroll_offset

        current_selected = selectable[selected_idx] if selected_idx < len(selectable) else -1
        y_pos = sy

        for i, s in enumerate(settings):
            if len(s) == 4 and s[3] == 'section':
                y_pos += 6
                if viewport_top - 20 < y_pos + 22 < viewport_bot + 10:
                    c.text(cx + 8, y_pos + 4, s[1], ACCENT, size=13, bold=True)
                    c.line(cx + 8, y_pos + 22, cx + cw - 8, y_pos + 22, BORDER, 1)
                y_pos += section_h + gap
                continue

            # Check if this is an action item (e.g., Refresh Cameras)
            is_action = len(s) == 4 and s[3] == 'action'

            skey, label = s[0], s[1]
            sel = (i == current_selected)

            # Only draw if visible
            if viewport_top - ch < y_pos < viewport_bot:
                if is_action:
                    # Render as a centered action button
                    c.rounded_rect(cx, y_pos, cw, ch, CARD_HOVER if sel else CARD, radius=6)
                    c.rounded_rect(cx, y_pos, cw, ch, YELLOW if sel else BORDER, radius=6, thickness=2 if sel else 1)
                    tw2, _ = c.text_size(label, size=13)
                    c.text(cx + (cw - tw2) // 2, y_pos + 13, label, YELLOW if sel else DIM, size=13)
                    if sel:
                        c.text(cx + (cw - tw2) // 2 - 30, y_pos + 14, "ENTER", MUTED, size=9)
                    # Show refresh flash inside this row
                    if skey == '_refresh_cameras' and cam_refresh_flash and _time.time() - cam_refresh_flash < 1.5:
                        n_cams = len(detect_cameras())
                        ft = f"{n_cams} found"
                        fw2, _ = c.text_size(ft, size=11)
                        c.text(cx + cw - fw2 - 16, y_pos + 14, ft, GREEN, size=11, bold=True)
                else:
                    # Regular setting row
                    fmt = s[2]
                    val = config.get(skey, DEFAULT_CONFIG.get(skey))
                    changed = val != original.get(skey)

                    c.rounded_rect(cx, y_pos, cw, ch, CARD_HOVER if sel else CARD, radius=6)
                    if sel:
                        c.rounded_rect(cx, y_pos, cw, ch, ACCENT, radius=6, thickness=1)
                    else:
                        c.rounded_rect(cx, y_pos, cw, ch, BORDER, radius=6, thickness=1)

                    c.text(cx + 16, y_pos + 13, label, WHITE if sel else TEXT, size=14)
                    if changed:
                        c.circle(cx + cw - 8, y_pos + 8, 4, YELLOW)

                    vt = fmt(val)
                    vw, _ = c.text_size(vt, size=14, bold=True)
                    c.text(cx + cw - vw - 16, y_pos + 13, vt, ACCENT, size=14, bold=True)

                    if sel:
                        c.text(cx + cw - vw - 56, y_pos + 15, "\u25c0 \u25b6", DIM, size=11)

            y_pos += ch + gap

        # ── Action Buttons ──
        btn_gap = 10
        ey = y_pos + btn_gap + 4
        esel = selected_idx == len(selectable)
        if viewport_top - ch < ey < viewport_bot:
            c.rounded_rect(cx, ey, cw, ch, CARD_HOVER if esel else CARD, radius=6)
            c.rounded_rect(cx, ey, cw, ch, ACCENT if esel else BORDER, radius=6, thickness=2 if esel else 1)
            et = "Edit Default Dataset"
            ew2, _ = c.text_size(et, size=14)
            c.text(cx + (cw - ew2) // 2, ey + 13, et, ACCENT if esel else DIM, size=14)

        # Reset button
        ry = ey + ch + btn_gap
        rsel = selected_idx == len(selectable) + 1
        if viewport_top - ch < ry < viewport_bot:
            c.rounded_rect(cx, ry, cw, ch, CARD_HOVER if rsel else CARD, radius=6)
            c.rounded_rect(cx, ry, cw, ch, RED if rsel else BORDER, radius=6, thickness=2 if rsel else 1)
            rt = "Reset ALL to Default"
            rw2, _ = c.text_size(rt, size=14)
            c.text(cx + (cw - rw2) // 2, ry + 13, rt, RED if rsel else DIM, size=14)

        # About Us button
        ay = ry + ch + btn_gap
        asel = selected_idx == len(selectable) + 2
        if viewport_top - ch < ay < viewport_bot:
            c.rounded_rect(cx, ay, cw, ch, CARD_HOVER if asel else CARD, radius=6)
            c.rounded_rect(cx, ay, cw, ch, DIM if asel else BORDER, radius=6, thickness=2 if asel else 1)
            abt = "About Us"
            abw, _ = c.text_size(abt, size=14)
            c.text(cx + (cw - abw) // 2, ay + 13, abt, TEXT if asel else DIM, size=14)

        # Scroll indicators
        if scroll_offset > 0:
            c.text(cx + cw // 2 - 8, viewport_top + 2, "\u25b2", ACCENT, size=12)
        if th > viewport_h and scroll_offset < th - viewport_h - 5:
            c.text(cx + cw // 2 - 8, viewport_bot - 16, "\u25bc", ACCENT, size=12)

        # Mask above header and below bottom bar
        c.rect(0, 0, W, viewport_top, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)
        c.text(0, 6, "  SETTINGS", ACCENT, size=16, bold=True)

        # Bottom bar
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)

        if saved_flash and _time.time() - saved_flash < 1.5:
            c.text(W // 2 - 20, H - 54, "\u2713 Saved!", GREEN, size=14, bold=True)

        dirty = any(config.get(s[0]) != original.get(s[0]) for s in settings if not (len(s) == 4 and s[3] in ('section', 'action')))
        if dirty:
            hint = "\u25c0\u25b6: Change  |  S: Save & Apply  |  ESC: Discard  |  \u2022 = unsaved"
        else:
            hint = "\u25c0\u25b6: Change  |  S: Save  |  ESC: Back"
        hw, _ = c.text_size(hint, size=12)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:  # ESC
            if dirty:
                if show_confirm("Unsaved Changes",
                                "Discard changes? Press S to save first."):
                    config.update(original)
                    return config
                else:
                    W, H = make_fullscreen(WIN)
                    continue
            else:
                return config
        # ── Arrow keys FIRST (key 83 = RIGHT arrow = ord('S'), so arrows must win) ──
        elif key in (82, 0):  # UP
            selected_idx = (selected_idx - 1) % total_selectable
        elif key in (84, 1):  # DOWN
            selected_idx = (selected_idx + 1) % total_selectable
        elif key in (81, 2):  # LEFT
            if selected_idx < len(selectable):
                real_idx = selectable[selected_idx]
                _adjust(config, settings, real_idx, -1)
        elif key in (83, 3):  # RIGHT
            if selected_idx < len(selectable):
                real_idx = selectable[selected_idx]
                _adjust(config, settings, real_idx, +1)
        # ── Save: only lowercase 's' (115) to avoid conflict with RIGHT arrow (83) ──
        elif key == 115:  # ord('s') = 115
            model_changed = config.get('model_key') != original.get('model_key')
            if model_changed:
                new_key = config['model_key']
                md_switch = tm.switch_model(new_key)
                if md_switch:
                    print(f"  Switched to {md_switch['model_name']} — {md_switch['accuracy']:.1%}")
                else:
                    print("  Switch failed — model not found (retrain first)")
                    config['model_key'] = original.get('model_key', 'SVM')
            save_config(config)
            original = dict(config)
            saved_flash = _time.time()
        elif key in (13, 10) and selected_idx == len(selectable):
            # Edit Default Dataset — launch the Default Model Creator
            print("\n  Launching Default Model Creator...")
            from default_model_creator import creator as _creator
            cam_idx = config.get('camera_index', -1)
            _creator.run_with_camera(cam_idx)
            print("  Returned to Settings.")
            refresh_model_cache()
            W, H = make_fullscreen(WIN)
        elif key in (13, 10) and selected_idx == len(selectable) + 1:
            # Reset ALL settings
            if show_confirm("Reset Settings",
                            "Reset ALL settings to default values?"):
                config = dict(DEFAULT_CONFIG)
                save_config(config)
                original = dict(config)
            W, H = make_fullscreen(WIN)
        elif key in (13, 10) and selected_idx == len(selectable) + 2:
            # About Us
            _show_about()
            W, H = make_fullscreen(WIN)
        elif key in (13, 10) and selected_idx < len(selectable):
            # Handle action items (e.g., Refresh Cameras)
            real_idx = selectable[selected_idx]
            s = settings[real_idx]
            if len(s) == 4 and s[3] == 'action' and s[0] == '_refresh_cameras':
                import threading
                def _refresh():
                    detect_cameras(force=True)
                t = threading.Thread(target=_refresh, daemon=True)
                t.start()
                t.join(timeout=10)
                cam_refresh_flash = _time.time()


def _adjust(config, settings, sel, d):
    """Instantly cycle setting values \u2014 no model retrain, just config change."""
    if sel >= len(settings): return
    s = settings[sel]
    if len(s) == 4 and s[3] == 'section': return  # skip section headers
    if len(s) == 4 and s[3] == 'action': return   # skip action items
    import train_model as tm
    k = s[0]
    v = config.get(k, DEFAULT_CONFIG.get(k))
    if k == 'camera_index':
        cams = detect_cameras()
        if cams:
            ids = [x['index'] for x in cams]
            try:
                i = ids.index(v)
            except ValueError:
                i = 0
            config[k] = ids[(i + d) % len(ids)]
    elif k == 'model_key':
        keys = tm.MODEL_ORDER
        try:
            i = keys.index(v)
        except ValueError:
            i = 0
        config[k] = keys[(i + d) % len(keys)]
    elif k == 'dwell_time':
        config[k] = max(0.5, min(5.0, round(v + d * 0.1, 1)))
    elif k == 'confidence_threshold':
        config[k] = max(0.1, min(0.9, round(v + d * 0.05, 2)))
    elif k == 'smooth_window':
        config[k] = max(3, min(15, v + d))
    elif k == 'cooldown':
        config[k] = max(0.3, min(3.0, round(v + d * 0.1, 1)))
    # ── Improve Accuracy settings ──
    elif k == 'ia_rounds':
        config[k] = max(1, min(10, v + d))
    elif k == 'ia_sec_per_visit':
        config[k] = max(3, min(30, v + d))
    elif k == 'ia_countdown':
        config[k] = max(0.5, min(5.0, round(v + d * 0.5, 1)))
    elif k == 'ia_move_interval':
        config[k] = max(0.1, min(3.0, round(v + d * 0.1, 1)))
    elif k == 'ia_sample_interval':
        config[k] = max(0.02, min(0.5, round(v + d * 0.01, 2)))
    elif k == 'ia_zone_size':
        config[k] = max(3, min(10, v + d))
    elif k == 'ia_randomize_order':
        config[k] = not v
    elif k == 'ia_show_symbols':
        config[k] = not v


# ==============================================================================
# About Us
# ==============================================================================
def _show_about():
    """Show About Us screen with project info, developer info, and social links."""
    import webbrowser

    W, H = make_fullscreen(WIN)

    # Brand colors in BGR (OpenCV format)
    CLR_FACEBOOK  = (180, 120, 24)     # #1877F2 → BGR
    CLR_INSTAGRAM = (80, 55, 225)      # #E1306C → pinkish-red BGR
    CLR_GITHUB    = (200, 140, 180)    # light purple BGR
    CLR_LINKEDIN  = (180, 130, 10)     # #0A66C2 → BGR

    SOCIAL_LINKS = [
        ('LinkedIn',  CLR_LINKEDIN,  'https://www.linkedin.com/in/mohamed-alzarzour'),
        ('GitHub',    CLR_GITHUB,    'https://github.com/mohamed-alzarzour'),
        ('Facebook',  CLR_FACEBOOK,  'https://www.facebook.com/moha5o'),
        ('Instagram', CLR_INSTAGRAM, 'https://www.instagram.com/moha5o'),
    ]

    selected = 0
    link_opened_flash = 0

    # Load logo if available
    logo_img = None
    if os.path.exists(LOGO_PATH):
        logo_img = cv2.imread(LOGO_PATH, cv2.IMREAD_UNCHANGED)
        if logo_img is not None:
            logo_img = cv2.resize(logo_img, (80, 80), interpolation=cv2.INTER_AREA)

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        # ── Header with logo ──
        cy = 20
        if logo_img is not None:
            # Blend logo
            img = c.get_image()
            lx = (W - 80) // 2
            ly = cy
            x1, y1 = max(0, lx), max(0, ly)
            x2, y2 = min(W, lx + 80), min(H, ly + 80)
            sx1, sy1 = x1 - lx, y1 - ly
            roi = img[y1:y2, x1:x2]
            src = logo_img[sy1:sy1+(y2-y1), sx1:sx1+(x2-x1)]
            if src.shape[2] == 4:
                a = src[:, :, 3:4] / 255.0
                blended = (roi * (1 - a) + src[:, :, :3] * a).astype(np.uint8)
            else:
                blended = src[:, :, :3]
            img[y1:y2, x1:x2] = blended
            c.cv_img = img
            cy += 90
        else:
            cy += 10

        # ── Title ──
        t1 = "OPTITYPE"
        tw1, _ = c.text_size(t1, size=24, bold=True)
        c.text((W - tw1) // 2, cy, t1, ACCENT, size=24, bold=True)
        cy += 28

        t1b = "Eye-Based Typing System"
        tw1b, _ = c.text_size(t1b, size=16)
        c.text((W - tw1b) // 2, cy, t1b, TEXT, size=16)
        cy += 24

        # ── Project Description ──
        desc_lines = [
            "An assistive technology system that enables hands-free text input",
            "through real-time eye gaze tracking. Built with computer vision",
            "and machine learning, it uses facial landmark detection to map",
            "eye movements to on-screen keyboard positions, providing an",
            "accessible communication interface for users with motor disabilities.",
        ]
        for line in desc_lines:
            lw, _ = c.text_size(line, size=12)
            c.text((W - lw) // 2, cy, line, DIM, size=12)
            cy += 18
        cy += 10

        # ── Divider ──
        c.gradient_h(W // 4, cy, W // 2, 1, ACCENT, GREEN)
        cy += 16

        # ── Developer ──
        dt = "Developed by"
        dw, _ = c.text_size(dt, size=12)
        c.text((W - dw) // 2, cy, dt, DIM, size=12)
        cy += 22

        dev = "MOHAMED ALZARZOUR"
        devw, _ = c.text_size(dev, size=18, bold=True)
        c.text((W - devw) // 2, cy, dev, WHITE, size=18, bold=True)
        cy += 32

        # ── Tech Stack ──
        tech = "Python  |  OpenCV  |  MediaPipe  |  scikit-learn"
        techw, _ = c.text_size(tech, size=11)
        c.text((W - techw) // 2, cy, tech, MUTED, size=11)
        cy += 28

        # ── Social Links ──
        c.gradient_h(W // 4, cy, W // 2, 1, ACCENT, GREEN)
        cy += 16

        st = "CONNECT"
        stw, _ = c.text_size(st, size=12, bold=True)
        c.text((W - stw) // 2, cy, st, ACCENT, size=12, bold=True)
        cy += 22

        btn_w = 140
        btn_h = 36
        btn_gap = 8
        total_btn_w = len(SOCIAL_LINKS) * btn_w + (len(SOCIAL_LINKS) - 1) * btn_gap
        bx_start = (W - total_btn_w) // 2

        for i, (label, brand_col, url) in enumerate(SOCIAL_LINKS):
            bx = bx_start + i * (btn_w + btn_gap)
            by = cy
            sel = i == selected

            # Dim brand color for unselected state
            dim_col = tuple(max(0, v // 3) for v in brand_col)

            bg = CARD_HOVER if sel else CARD
            c.rounded_rect(bx, by, btn_w, btn_h, bg, radius=6)
            if sel:
                c.rounded_rect(bx, by, btn_w, btn_h, brand_col, radius=6, thickness=2)
            else:
                c.rounded_rect(bx, by, btn_w, btn_h, dim_col, radius=6, thickness=1)

            text_col = brand_col if sel else DIM
            lw, _ = c.text_size(label, size=12, bold=sel)
            c.text(bx + (btn_w - lw) // 2, by + 10, label, text_col, size=12, bold=sel)

        cy += btn_h + 16

        # ── Link opened flash ──
        import time as _t
        if link_opened_flash and _t.time() - link_opened_flash < 2.0:
            ot = "\u2713 Link opened in browser"
            ow, _ = c.text_size(ot, size=12)
            c.text((W - ow) // 2, cy, ot, GREEN, size=12)

        # ── Bottom bar ──
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        hint = "\u25c0\u25b6: Select  |  ENTER: Open Link  |  ESC: Back"
        hw, _ = c.text_size(hint, size=12)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:  # ESC
            return
        elif key in (81, 2):  # LEFT
            selected = (selected - 1) % len(SOCIAL_LINKS)
        elif key in (83, 3):  # RIGHT
            selected = (selected + 1) % len(SOCIAL_LINKS)
        elif key in (13, 10):  # ENTER — open link
            url = SOCIAL_LINKS[selected][2]
            try:
                webbrowser.open(url)
                link_opened_flash = _t.time()
            except Exception:
                pass

# ==============================================================================
# Window Icon
# ==============================================================================
LOGO_PATH = os.path.join(APP_DIR, 'assets', 'logo.png')


def _set_window_icon(win_name):
    """Set window icon on Linux using _NET_WM_ICON via xprop (standard X11 protocol)."""
    if platform.system() != 'Linux' or not os.path.exists(LOGO_PATH):
        return

    def _do_icon():
        try:
            import subprocess
            time.sleep(0.5)  # Wait for window to be created

            # Load and prepare icon data
            icon = cv2.imread(LOGO_PATH, cv2.IMREAD_UNCHANGED)
            if icon is None:
                return
            icon = cv2.resize(icon, (64, 64), interpolation=cv2.INTER_AREA)

            # Convert BGR(A) to ARGB uint32 for _NET_WM_ICON
            if icon.shape[2] == 4:
                b, g, r, a = cv2.split(icon)
            else:
                b, g, r = cv2.split(icon)
                a = np.full_like(b, 255)

            h, w = icon.shape[:2]
            # _NET_WM_ICON format: width, height, then w*h ARGB pixels
            pixels = []
            pixels.append(w)
            pixels.append(h)
            for y in range(h):
                for x in range(w):
                    val = (int(a[y, x]) << 24) | (int(r[y, x]) << 16) | \
                          (int(g[y, x]) << 8) | int(b[y, x])
                    pixels.append(val)

            # Find window ID
            result = subprocess.run(
                ['xdotool', 'search', '--name', win_name],
                capture_output=True, text=True, timeout=3)
            wids = result.stdout.strip().split('\n')
            if not wids or not wids[0]:
                return

            # Set icon for all matching windows
            icon_data = ','.join(str(p) for p in pixels)
            for wid in wids:
                wid = wid.strip()
                if wid:
                    subprocess.run(
                        ['xprop', '-id', wid, '-f', '_NET_WM_ICON', '32c',
                         '-set', '_NET_WM_ICON', icon_data],
                        capture_output=True, timeout=3)
        except Exception:
            pass  # Icon is cosmetic — fail silently

    threading.Thread(target=_do_icon, daemon=True).start()


# ==============================================================================
# Animated Intro
# ==============================================================================
def _show_intro(win_name, duration=5.0):
    """
    Play a cinematic 5-second animated intro in the same fullscreen window.
    Features: scanning grid, iris ring, orbiting particles, logo glow,
    typewriter text, gradient sweeps, and cinematic fade.
    """
    import math

    W, H = make_fullscreen(win_name)
    _set_window_icon(win_name)

    # Load logo
    logo_img = None
    if os.path.exists(LOGO_PATH):
        logo_img = cv2.imread(LOGO_PATH, cv2.IMREAD_UNCHANGED)
        if logo_img is not None:
            logo_img = cv2.resize(logo_img, (120, 120), interpolation=cv2.INTER_AREA)

    cx, cy_c = W // 2, H // 2 - 30  # center point for the eye/logo

    fps = 60
    total_frames = int(duration * fps)
    start = time.time()

    # Pre-generate particle data for orbiting effect
    n_orbit = 16
    orbit_angles = [i * 2 * math.pi / n_orbit for i in range(n_orbit)]
    orbit_speeds = [0.6 + 0.4 * math.sin(i * 1.3) for i in range(n_orbit)]
    orbit_radii = [110 + 30 * math.sin(i * 0.7) for i in range(n_orbit)]

    # Scanning grid line positions
    n_scan_h = 12
    n_scan_v = 8

    for frame in range(total_frames):
        t = frame / total_frames  # 0.0 → 1.0
        elapsed = time.time() - start

        img = np.zeros((H, W, 3), dtype=np.uint8)

        # ── Phase 1: Scanning grid (0.0 → 0.35) ──
        if t < 0.4:
            grid_t = min(1.0, t / 0.3)
            grid_alpha = grid_t * 0.15
            if t > 0.25:
                grid_alpha *= max(0, 1.0 - (t - 0.25) / 0.15)

            # Horizontal scan lines
            for i in range(n_scan_h):
                y = int(H * i / n_scan_h)
                sweep = int(W * min(1.0, grid_t * 1.5 - i * 0.05))
                if sweep > 0:
                    col = int(40 * grid_alpha / 0.15)
                    cv2.line(img, (0, y), (sweep, y), (col, col, col), 1)

            # Vertical scan lines
            for i in range(n_scan_v):
                x = int(W * i / n_scan_v)
                sweep = int(H * min(1.0, grid_t * 1.5 - i * 0.04))
                if sweep > 0:
                    col = int(30 * grid_alpha / 0.15)
                    cv2.line(img, (x, 0), (x, sweep), (col, col, col), 1)

            # Scanning beam (bright horizontal line sweeping down)
            beam_y = int(H * (t / 0.35) % 1.0)
            beam_brightness = int(100 * grid_alpha / 0.15)
            b = max(0, min(255, int(beam_brightness * 0.7)))
            g = max(0, min(255, int(beam_brightness * 0.3)))
            cv2.line(img, (0, beam_y), (W, beam_y), (b, g, 0), 1)

        # ── Phase 2: Iris ring materializes (0.08 → 0.5) ──
        if 0.08 < t < 0.65:
            iris_t = min(1.0, (t - 0.08) / 0.35)
            ease = 1.0 - (1.0 - iris_t) ** 3  # cubic ease-out

            # Main iris ring
            ring_r = int(80 * ease)
            ring_alpha = ease
            if t > 0.5:
                ring_alpha *= max(0, 1.0 - (t - 0.5) / 0.15)

            ring_col = tuple(int(v * ring_alpha * 0.6) for v in ACCENT)
            if ring_r > 5:
                cv2.circle(img, (cx, cy_c), ring_r, ring_col, 2, cv2.LINE_AA)
                # Inner ring
                cv2.circle(img, (cx, cy_c), int(ring_r * 0.6), ring_col, 1, cv2.LINE_AA)

            # Expanding ripple rings
            for rip in range(3):
                rip_delay = rip * 0.08
                if t > 0.15 + rip_delay:
                    rip_t = min(1.0, (t - 0.15 - rip_delay) / 0.4)
                    rip_r = int((100 + rip * 40) * rip_t)
                    rip_alpha = max(0, (1.0 - rip_t) * 0.3)
                    if t > 0.45:
                        rip_alpha *= max(0, 1.0 - (t - 0.45) / 0.2)
                    rip_col = tuple(int(v * rip_alpha) for v in GREEN)
                    if rip_r > 0:
                        cv2.circle(img, (cx, cy_c), rip_r, rip_col, 1, cv2.LINE_AA)

        # ── Phase 3: Orbiting particles with trails (0.12 → 0.7) ──
        if 0.12 < t < 0.75:
            orb_t = min(1.0, (t - 0.12) / 0.2)
            orb_alpha = orb_t
            if t > 0.6:
                orb_alpha *= max(0, 1.0 - (t - 0.6) / 0.15)

            for i in range(n_orbit):
                angle = orbit_angles[i] + elapsed * orbit_speeds[i] * 3
                r = orbit_radii[i] * orb_t
                px = int(cx + math.cos(angle) * r)
                py = int(cy_c + math.sin(angle) * r * 0.7)  # elliptical

                # Trail (3 fading dots behind the particle)
                for trail in range(3):
                    trail_angle = angle - trail * 0.15
                    trail_r = r * (1 - trail * 0.02)
                    tx = int(cx + math.cos(trail_angle) * trail_r)
                    ty = int(cy_c + math.sin(trail_angle) * trail_r * 0.7)
                    trail_a = orb_alpha * (0.3 - trail * 0.08)
                    trail_col = tuple(max(0, int(v * trail_a)) for v in ACCENT)
                    if 0 <= tx < W and 0 <= ty < H:
                        cv2.circle(img, (tx, ty), 1, trail_col, -1, cv2.LINE_AA)

                # Main particle
                size = 2 + int(math.sin(elapsed * 3 + i) * 1)
                p_col = tuple(max(0, int(v * orb_alpha * 0.7)) for v in ACCENT)
                if 0 <= px < W and 0 <= py < H:
                    cv2.circle(img, (px, py), size, p_col, -1, cv2.LINE_AA)

        # ── Phase 4: Logo reveal with glow (0.2 → 0.75) ──
        if t > 0.2 and logo_img is not None:
            logo_t = min(1.0, (t - 0.2) / 0.3)
            ease = 1.0 - (1.0 - logo_t) ** 3
            alpha = ease
            if t > 0.8:
                # Don't fade logo — it stays until final fade
                pass

            scale = 0.7 + 0.3 * ease
            lh, lw = logo_img.shape[:2]
            new_w = int(lw * scale)
            new_h = int(lh * scale)
            resized = cv2.resize(logo_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            lx = cx - new_w // 2
            ly = cy_c - new_h // 2

            # Glow effect behind logo
            glow_r = int(70 * ease)
            glow_alpha = alpha * 0.15
            for gr in range(glow_r, 0, -4):
                ga = glow_alpha * (gr / glow_r) * 0.5
                glow_col = tuple(max(0, int(v * ga)) for v in ACCENT)
                cv2.circle(img, (cx, cy_c), gr, glow_col, 2, cv2.LINE_AA)

            # Clip and blend logo
            x1 = max(0, lx)
            y1 = max(0, ly)
            x2 = min(W, lx + new_w)
            y2 = min(H, ly + new_h)
            sx1, sy1 = x1 - lx, y1 - ly

            roi = img[y1:y2, x1:x2]
            src = resized[sy1:sy1+(y2-y1), sx1:sx1+(x2-x1)]
            if src.shape[2] == 4:
                a = (src[:, :, 3:4] / 255.0) * alpha
                blended = (roi * (1 - a) + src[:, :, :3] * a).astype(np.uint8)
            else:
                blended = (roi * (1 - alpha) + src * alpha).astype(np.uint8)
            img[y1:y2, x1:x2] = blended

        # ── Phase 5: Typewriter title reveal (0.35 → persists until fade) ──
        if t > 0.35:
            title1 = "OPTITYPE"
            title2 = "Eye-Based Typing System"
            ty_base = cy_c + 80

            # Character-by-character reveal
            char_t = min(1.0, (t - 0.35) / 0.25)
            n_chars1 = int(len(title1) * min(1.0, char_t * 2))
            n_chars2 = int(len(title2) * max(0, min(1.0, (char_t - 0.4) * 2.5)))

            revealed1 = title1[:n_chars1]
            revealed2 = title2[:n_chars2]

            # Slide up
            offset = int(20 * max(0, 1.0 - char_t * 2))

            # Alpha — fade in during typewriter, Phase 9 handles fade-out
            text_alpha = min(1.0, char_t * 2)

            a_col = tuple(max(0, int(v * text_alpha)) for v in ACCENT)
            t_col = tuple(max(0, int(v * text_alpha)) for v in TEXT)

            # Measure full title for centering
            fw1, _ = Canvas(1, 1, BG_DARK).text_size(title1, size=28, bold=True)
            fw2, _ = Canvas(1, 1, BG_DARK).text_size(title2, size=28, bold=True)

            c_tmp = Canvas(W, H, (0, 0, 0))
            c_tmp.cv_img = img

            if revealed1:
                c_tmp.text((W - fw1) // 2, ty_base + offset, revealed1, a_col, size=28, bold=True)

                # Cursor blink at end of text (only during typewriter)
                if n_chars1 < len(title1) and int(elapsed * 8) % 2:
                    rw, _ = c_tmp.text_size(revealed1, size=28, bold=True)
                    cursor_x = (W - fw1) // 2 + rw + 2
                    cv2.line(img, (cursor_x, ty_base + offset),
                             (cursor_x, ty_base + offset + 28), a_col, 2)

            if revealed2:
                c_tmp.text((W - fw2) // 2, ty_base + 36 + offset, revealed2, t_col, size=28, bold=True)

            img = c_tmp.get_image()

        # ── Phase 6: Gradient accent lines sweep (0.3 → 0.55) ──
        if t > 0.3:
            line_t = min(1.0, (t - 0.3) / 0.2)
            line_ease = 1.0 - (1.0 - line_t) ** 2
            line_w_px = int(W * line_ease)
            if line_w_px > 1:
                # Top line sweeps left to right
                for px in range(line_w_px):
                    ratio = px / max(1, line_w_px)
                    b = int(ACCENT[0] * (1 - ratio) + GREEN[0] * ratio)
                    g = int(ACCENT[1] * (1 - ratio) + GREEN[1] * ratio)
                    r = int(ACCENT[2] * (1 - ratio) + GREEN[2] * ratio)
                    img[0:2, px] = (b, g, r)
                # Bottom line sweeps right to left
                for px in range(line_w_px):
                    src_x = W - 1 - px
                    if 0 <= src_x < W:
                        ratio = px / max(1, line_w_px)
                        b = int(ACCENT[0] * (1 - ratio) + GREEN[0] * ratio)
                        g = int(ACCENT[1] * (1 - ratio) + GREEN[1] * ratio)
                        r = int(ACCENT[2] * (1 - ratio) + GREEN[2] * ratio)
                        img[H-2:H, src_x] = (b, g, r)

        # ── Phase 7: Subtitle fade in (0.55 → 0.75, Phase 9 handles fade-out) ──
        if t > 0.55:
            sub_t = min(1.0, (t - 0.55) / 0.15)

            c_sub = Canvas(W, H, (0, 0, 0))
            c_sub.cv_img = img

            d_col = tuple(max(0, int(v * sub_t)) for v in DIM)
            sub = "Gaze-Based Text Input"
            sw, _ = c_sub.text_size(sub, size=14)
            c_sub.text((W - sw) // 2, cy_c + 155, sub, d_col, size=14)

            # Developer credit
            if t > 0.62:
                dev_t = min(1.0, (t - 0.62) / 0.12)
                dev_col = tuple(max(0, int(v * dev_t * 0.5)) for v in DIM)
                dev = "by Mohamed Alzarzour"
                dw, _ = c_sub.text_size(dev, size=11)
                c_sub.text((W - dw) // 2, cy_c + 178, dev, dev_col, size=11)

            img = c_sub.get_image()

        # ── Phase 8: Ambient floating dots (throughout) ──
        if 0.1 < t < 0.88:
            dot_alpha = min(1.0, (t - 0.1) / 0.1)
            if t > 0.78:
                dot_alpha *= max(0, 1.0 - (t - 0.78) / 0.1)
            for d in range(20):
                dx = int((W * 0.15) + (d * 137.5 + elapsed * (20 + d * 3)) % (W * 0.7))
                dy = int((H * 0.1) + (d * 223.7 + elapsed * (10 + d * 2)) % (H * 0.8))
                dr = 1 + int(math.sin(elapsed * 1.5 + d * 0.8) > 0.3)
                da = dot_alpha * (0.15 + 0.1 * math.sin(elapsed * 2 + d))
                dot_col = tuple(max(0, int(v * da)) for v in ACCENT)
                if 0 <= dx < W and 0 <= dy < H:
                    cv2.circle(img, (dx, dy), dr, dot_col, -1, cv2.LINE_AA)

        # ── Phase 9: Cinematic fade to black (0.88 → 1.0) ──
        if t > 0.88:
            fade_t = (t - 0.88) / 0.12
            img = (img * (1.0 - fade_t)).astype(np.uint8)

        cv2.imshow(WIN, img)
        key = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF
        if key == 27 or key == 32:  # ESC or SPACE to skip
            break

    pass  # Window reused


# ==============================================================================
# Main
# ==============================================================================
def main():
    print("\n" + "=" * 50)
    print("  OptiType — Eye-Based Typing System")
    print("=" * 50)

    # Ensure writable data directories exist (seeds defaults on first frozen run)
    ensure_user_dirs()

    # ═══ ANIMATED INTRO — plays in the same fullscreen window ═══
    _show_intro(WIN)

    # Load config (fast — just JSON)
    config = load_config()

    # Set window icon (runs in background thread)
    _set_window_icon(WIN)

    # ═══ Start background threads ═══
    t_cam = threading.Thread(target=_bg_detect_cameras, daemon=True)
    t_model = threading.Thread(target=_bg_load_model, daemon=True)
    t_cam.start()
    t_model.start()

    # If no camera set, wait for detection then auto-select
    if config['camera_index'] < 0:
        t_cam.join(timeout=15)
        with _bg_lock:
            cams = _bg_state['cameras']
        if not cams:
            print("  No cameras found!")
            sys.exit(1)
        if len(cams) == 1:
            config['camera_index'] = cams[0]['index']
            print(f"  Auto-selected: {cams[0]['label']} ({cams[0]['resolution']})")
        else:
            # Multiple cameras — ask in terminal
            print(f"\n  Found {len(cams)} cameras:")
            for i, cam in enumerate(cams):
                print(f"    [{i+1}] {cam['label']} — {cam['resolution']}")
            while True:
                try:
                    choice = int(input(f"\n  Select (1-{len(cams)}): "))
                    if 1 <= choice <= len(cams):
                        config['camera_index'] = cams[choice - 1]['index']
                        break
                except (ValueError, EOFError):
                    pass
        save_config(config)

    # Wait for model (usually done by now)
    t_model.join(timeout=20)

    cm = os.path.join(USER_DATA_DIR, 'models', 'current_model.pkl')

    # ═══ Main loop — UI is already responsive ═══
    while True:
        choice = show_main_menu(config)
        if choice == -1:
            break
        elif choice == 1:
            from eye_typer import EyeTyper
            try:
                EyeTyper(cm, config).run()
            except Exception as e:
                import traceback
                err_msg = f"{type(e).__name__}: {e}"
                traceback.print_exc()  # Log to console (if available)
                # Show error on screen so user can see it
                _show_error_screen(str(err_msg))
            refresh_model_cache()
        elif choice == 2:
            try:
                run_improve_accuracy(config)
            except Exception as e:
                import traceback; traceback.print_exc()
                _show_error_screen(f"{type(e).__name__}: {e}")
            refresh_model_cache()
        elif choice == 3:
            try:
                show_training_history()
            except Exception as e:
                import traceback; traceback.print_exc()
                _show_error_screen(f"{type(e).__name__}: {e}")
            refresh_model_cache()
        elif choice == 4:
            try:
                config = show_settings(config)
            except Exception as e:
                import traceback; traceback.print_exc()
                _show_error_screen(f"{type(e).__name__}: {e}")
            refresh_model_cache()

    cv2.destroyAllWindows()
    print("\n  Goodbye!")


if __name__ == '__main__':
    main()
