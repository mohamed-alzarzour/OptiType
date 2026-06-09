#!/usr/bin/env python3
"""
Default Model Creator — OptiType
=========================================================
Collect data from multiple users, evaluate quality, and build
the default model + dataset for the main application.

Usage:  python creator.py
"""

import os
import sys
import platform

# ── Add parent directory to path so we can import shared modules ──
if getattr(sys, 'frozen', False):
    _app_dir = sys._MEIPASS
else:
    _app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _app_dir not in sys.path:
    sys.path.insert(0, _app_dir)

# Platform-safe env setup (must happen before cv2 import)
if platform.system() == 'Linux':
    for _d in ['/usr/share/fonts', '/usr/share/fonts/truetype']:
        if os.path.isdir(_d):
            os.environ['QT_QPA_FONTDIR'] = _d
            break
    os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')
os.environ.setdefault('QT_LOGGING_RULES', '*.debug=false;qt.qpa.*=false')
os.environ.setdefault('OPENCV_LOG_LEVEL', 'SILENT')

import cv2
import json
import time
import random
import shutil
import numpy as np
import pandas as pd
from datetime import datetime

from paths import APP_DIR, USER_DATA_DIR
from ui_theme import (Canvas, BG_DARK, BG, PANEL, CARD, CARD_HOVER, SURFACE,
                      BORDER, BORDER_LT, TEXT, TEXT_SEC, DIM, MUTED,
                      ACCENT, ACCENT_DIM, GREEN, GREEN_DIM, YELLOW, RED, RED_DIM,
                      WHITE, BLACK, make_fullscreen, get_screen_size, show_confirm)
from features import FeatureExtractor, FEATURE_NAMES, POSITIONS

# ── Paths (all writable → USER_DATA_DIR) ──
CREATOR_DIR = os.path.join(USER_DATA_DIR, 'default_model_creator')
DATA_DIR = os.path.join(CREATOR_DIR, 'collected_data')
USERS_FILE = os.path.join(CREATOR_DIR, 'users.json')
WIN = 'OptiType'

# Main app output paths
MAIN_DATA_DIR = os.path.join(USER_DATA_DIR, 'data')
MAIN_DEFAULT_CSV = os.path.join(MAIN_DATA_DIR, 'default_dataset.csv')
MAIN_MODEL_DIR = os.path.join(USER_DATA_DIR, 'models')
MAIN_DEFAULT_MODEL = os.path.join(MAIN_MODEL_DIR, 'default_model.pkl')
MAIN_CURRENT_MODEL = os.path.join(MAIN_MODEL_DIR, 'current_model.pkl')
MAIN_HISTORY = os.path.join(MAIN_MODEL_DIR, 'history.json')

# Collection defaults
DEFAULT_CREATOR_CONFIG = {
    'camera_index': -1,
    'rounds': 3,                # Number of full cycles through all positions
    'sec_per_visit': 8,         # Seconds per position visit
    'countdown': 2.0,
    'move_interval': 0.5,
    'min_sample_interval': 0.10,
    'zone_size': 6,             # 1/N of screen (6 = ~17%)
    'randomize_order': True,    # Shuffle position order each round
    'show_symbols': True,       # Show focus symbols inside target circle
    'test_split': 0.20,         # Train/test split ratio
    'cv_folds': 5,              # Cross-validation folds
}
CREATOR_CONFIG_FILE = os.path.join(CREATOR_DIR, 'creator_config.json')

import threading

def _run_with_spinner(title, subtitle, func, *args, **kwargs):
    """Run func() in background thread while showing spinner on main thread."""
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

    W, H = get_screen_size()
    cx, cy = W // 2, H // 2 + 30
    radius = 28
    n_dots = 10
    frame = 0

    while not done.is_set():
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)
        tw, _ = c.text_size(title, size=22, bold=True)
        c.text((W - tw) // 2, H // 2 - 50, title, ACCENT, size=22, bold=True)
        if subtitle:
            sw, _ = c.text_size(subtitle, size=14)
            c.text((W - sw) // 2, H // 2 - 20, subtitle, DIM, size=14)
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


def load_creator_config():
    if os.path.exists(CREATOR_CONFIG_FILE):
        with open(CREATOR_CONFIG_FILE, 'r') as f:
            saved = json.load(f)
        cfg = dict(DEFAULT_CREATOR_CONFIG)
        cfg.update(saved)
        return cfg
    return dict(DEFAULT_CREATOR_CONFIG)


def save_creator_config(cfg):
    os.makedirs(CREATOR_DIR, exist_ok=True)
    with open(CREATOR_CONFIG_FILE, 'w') as f:
        json.dump(cfg, f, indent=2)


# ==============================================================================
# User Registry
# ==============================================================================
def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {"users": []}


def save_users(data):
    os.makedirs(CREATOR_DIR, exist_ok=True)
    with open(USERS_FILE, 'w') as f:
        json.dump(data, f, indent=2)


def _safe_username(name):
    """Convert a display name to a safe directory name."""
    return "".join(c if c.isalnum() else '_' for c in name.lower()).strip('_')


def _get_user_dir(name):
    """Get the subdirectory for a user's session files."""
    return os.path.join(DATA_DIR, _safe_username(name))


def _migrate_to_sessions():
    """
    Auto-migrate old flat-CSV users.json to session-based format.
    Old format: user has 'data_file' string pointing to a flat CSV.
    New format: user has 'sessions' list, each with its own file.
    """
    if not os.path.exists(USERS_FILE):
        return

    data = load_users()
    users = data.get('users', [])
    migrated = False

    for u in users:
        if 'sessions' in u:
            continue  # Already migrated
        if 'data_file' not in u:
            u['sessions'] = []
            migrated = True
            continue

        # Old format — migrate
        old_file = u['data_file']
        old_path = os.path.join(DATA_DIR, old_file)
        user_dir = _get_user_dir(u['name'])
        os.makedirs(user_dir, exist_ok=True)

        session = {
            'file': f"session_original.csv",
            'samples': u.get('samples', 0),
            'per_position': u.get('per_position', {}),
            'consistency': u.get('consistency', 0),
            'outlier_pct': u.get('outlier_pct', 0),
            'outlier_count': u.get('outlier_count', 0),
            'collected_at': u.get('collected_at', ''),
            'accepted': u.get('accepted', False),
        }

        # Move the flat CSV into the user's subdirectory
        new_path = os.path.join(user_dir, session['file'])
        if os.path.exists(old_path) and not os.path.exists(new_path):
            shutil.move(old_path, new_path)
            print(f"  Migrated: {old_file} → {_safe_username(u['name'])}/{session['file']}")

        u['sessions'] = [session]
        # Derive user-level accepted from sessions
        u['accepted'] = session['accepted']
        # Clean up old keys
        for old_key in ('data_file', 'samples', 'per_position', 'consistency',
                        'outlier_pct', 'outlier_count', 'collected_at', 'note'):
            u.pop(old_key, None)

        migrated = True

    if migrated:
        save_users(data)
        print("  Migration to session-based format complete.")


# ==============================================================================
# Camera Detection (simplified — reuse from app logic)
# ==============================================================================
_cached_cameras = None

def detect_cameras(force=False):
    """Detect cameras. Cached permanently unless force=True."""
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
                cams.append({'index': idx, 'label': f'Camera {cam_num}', 'resolution': f'{w}x{h}'})
                cam_num += 1
            cap.release()

    _cached_cameras = cams
    return cams


def choose_camera():
    print("\n  Detecting cameras...")
    cams = detect_cameras()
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
# Data Collection (same layout as app.py)
# ==============================================================================
def _outer_edge_point(x1, y1, x2, y2, cx_screen, cy_screen):
    """Generate a point biased toward the OUTER screen edges."""
    zw, zh = x2 - x1, y2 - y1
    zone_cx, zone_cy = (x1 + x2) // 2, (y1 + y2) // 2
    near_top = zone_cy < cy_screen
    near_left = zone_cx < cx_screen
    near_right = zone_cx > cx_screen

    r = random.random()
    if r < 0.35:
        tx = random.randint(x1, x2)
        if near_top:
            ty = random.randint(y1, y1 + max(1, zh // 5))
        else:
            ty = random.randint(y2 - max(1, zh // 5), y2)
    elif r < 0.60:
        ty = random.randint(y1, y2)
        if near_left:
            tx = random.randint(x1, x1 + max(1, zw // 5))
        elif near_right:
            tx = random.randint(x2 - max(1, zw // 5), x2)
        else:
            tx = random.randint(x1, x2)
    elif r < 0.75:
        if near_top:
            ty = random.randint(y1, y1 + max(1, zh // 4))
        else:
            ty = random.randint(y2 - max(1, zh // 4), y2)
        if near_left:
            tx = random.randint(x1, x1 + max(1, zw // 4))
        elif near_right:
            tx = random.randint(x2 - max(1, zw // 4), x2)
        else:
            tx = random.randint(x1, x2)
    elif r < 0.85:
        tx = random.randint(x1, x2)
        ty = random.randint(y1, y2)
    else:
        tx = random.randint(x1 + zw // 4, x2 - max(1, zw // 4))
        ty = random.randint(y1 + zh // 4, y2 - max(1, zh // 4))
    return tx, ty


def collect_data(cam_idx, user_name, cfg=None):
    """Collect gaze data for one user using round-based random position order.
    Returns (csv_path, sample_count, per_position, filename) or None."""
    from mediapipe_compat import FaceMesh
    if cfg is None:
        cfg = load_creator_config()

    rounds = cfg.get('rounds', 3)
    sec_per_visit = cfg.get('sec_per_visit', 8)
    countdown = cfg.get('countdown', 2.0)
    move_int = cfg.get('move_interval', 0.5)
    min_samp = cfg.get('min_sample_interval', 0.10)
    zone_div = cfg.get('zone_size', 6)
    randomize = cfg.get('randomize_order', True)
    show_syms = cfg.get('show_symbols', True)

    FOCUS_SYMBOLS = list('ABCDEFGHJKLMNPQRSTUVWXYZ123456789')

    cap = cv2.VideoCapture(cam_idx,
        cv2.CAP_V4L2 if platform.system() == 'Linux' else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("  Camera error!")
        return None

    mesh = FaceMesh(max_num_faces=1, refine_landmarks=True)
    ext = FeatureExtractor()

    W, H = make_fullscreen(WIN)
    samples = {p: [] for p in POSITIONS}

    # Zones based on config zone_size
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
    info_top = zone_h + 10
    info_bot = H - zone_h - 10
    info_h = info_bot - info_top

    paused = False
    pause_start = 0
    last_sample_time = 0

    # Build visit schedule: rounds × positions
    schedule = []
    for r in range(rounds):
        order = list(POSITIONS)
        if randomize:
            random.shuffle(order)
        schedule.extend(order)

    total_visits = len(schedule)
    total_time = total_visits * (sec_per_visit + countdown)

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
            if not ret:
                break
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

            if collecting and (elapsed - last_move) > move_int:
                tx, ty = _outer_edge_point(x1, y1, x2, y2, cx_screen, cy_screen)
                focus_sym = random.choice(FOCUS_SYMBOLS)
                last_move = elapsed

            # Sample throttling
            if collecting and res.multi_face_landmarks and (now - last_sample_time) >= min_samp:
                lm = res.multi_face_landmarks[0]
                feat = ext.extract(lm, fh, fw)
                if feat:
                    samples[pos].append(feat)
                    last_sample_time = now

            c = Canvas(W, H, BG_DARK)

            # Zone boundary
            c.rect(x1, y1, x2 - x1, y2 - y1, BORDER, thickness=1)
            zw_t, _ = c.text_size(pos, size=14, bold=True)
            c.text((x1 + x2) // 2 - zw_t // 2, y1 + 6, pos, DIM, size=14, bold=True)

            # Target dot + focus symbol (hidden when paused)
            if not paused:
                pulse = int(16 * (1 + 0.3 * np.sin(elapsed * 4)))
                dot_col = GREEN if collecting else YELLOW
                # Outer ring
                c.circle(tx, ty, pulse + 10, dot_col, 1)
                # Filled circle
                c.circle(tx, ty, pulse, dot_col)
                # Focus symbol inside the circle
                if show_syms:
                    sym_w, sym_h = c.text_size(focus_sym, size=18, bold=True)
                    c.text(tx - sym_w // 2, ty - sym_h // 2, focus_sym, BG_DARK, size=18, bold=True)
                else:
                    c.circle(tx, ty, 4, WHITE)

            # Center info strip
            center_y = info_top + info_h // 2

            c.text(W // 2 - 90, info_top + 8, "DEFAULT MODEL CREATOR", ACCENT, size=16, bold=True)

            # Overall progress
            overall = (vi * (sec_per_visit + countdown) + elapsed) / total_time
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
                n = len(samples[pos])
                st = f"Collecting... {n} samples"
                sc = GREEN
            else:
                st = "Get ready \u2014 look at the target"
                sc = YELLOW
            sw, _ = c.text_size(st, size=15)
            c.text((W - sw) // 2, center_y + 28, st, sc, size=15)

            rt = f"{remain:.1f}s remaining"
            rw_t, _ = c.text_size(rt, size=13)
            c.text((W - rw_t) // 2, center_y + 54, rt, DIM, size=13)

            # User info at bottom-left
            ut = f"User: {user_name}"
            c.text(12, H - zone_h - 24, ut, DIM, size=13)

            c.text(W // 2 - 80, info_bot - 10, "SPACE: Pause  |  ESC: Cancel", MUTED, size=10)

            cv2.imshow(WIN, c.get_image())
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                cap.release()
                pass  # reuse window
                return None
            elif key == 32:  # Space key
                if paused:
                    paused_total += time.time() - pause_start
                    paused = False
                else:
                    pause_start = time.time()
                    paused = True
            if not paused and elapsed > sec_per_visit + countdown:
                break

    cap.release()
    pass  # reuse window

    # Build CSV rows
    rows = []
    for pos, feats in samples.items():
        for feat in feats:
            row = {'position': pos, 'timestamp': datetime.now().isoformat()}
            row.update(feat)
            rows.append(row)

    if not rows:
        return None

    # Save CSV into user's subdirectory
    user_dir = _get_user_dir(user_name)
    os.makedirs(user_dir, exist_ok=True)
    fname = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    fpath = os.path.join(user_dir, fname)
    df = pd.DataFrame(rows)
    df.to_csv(fpath, index=False)

    per_pos = df['position'].value_counts().to_dict()
    return fpath, len(rows), per_pos, fname


# ==============================================================================
# Quality Evaluation
# ==============================================================================
def evaluate_user_data(csv_path):
    """Evaluate a user's collected data quality using composite metrics.

    Returns dict with:
        samples, per_position,
        quality_score (0-1 composite),
        separation (Fisher ratio — do positions differ?),
        tightness (low intra-position variance?),
        balance (equal samples per position?),
        outlier_pct,
        breakdown (dict of individual scores),
        recommendation: 'ACCEPT' or 'REJECT',
        reason: explanation text
    """
    df = pd.read_csv(csv_path)
    df = df[df['position'].isin(POSITIONS)]
    df = df.dropna(subset=FEATURE_NAMES)

    result = {
        'samples': len(df),
        'per_position': df['position'].value_counts().to_dict(),
    }

    if len(df) < 12:
        result.update({
            'quality_score': 0, 'separation': 0, 'tightness': 0,
            'balance': 0, 'outlier_pct': 0, 'outlier_count': 0,
            'breakdown': {}, 'recommendation': 'REJECT',
            'reason': 'Too few samples',
        })
        return result

    X = df[FEATURE_NAMES].values
    y = df['position'].values
    positions_present = sorted(df['position'].unique())

    # ── 1. Inter-Position Separation (Fisher Ratio) ──
    # Measures: do the positions have distinguishable feature distributions?
    # High = features differ between positions (user actually looked at different spots)
    # Low  = positions overlap (user looked at roughly the same spot)
    fisher_ratios = []
    for fi, feat in enumerate(FEATURE_NAMES):
        groups = [df[df['position'] == p][feat].values for p in positions_present]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            continue
        grand_mean = np.mean(X[:, fi])
        between_var = np.mean([(np.mean(g) - grand_mean) ** 2 for g in groups])
        within_var = np.mean([np.var(g) for g in groups])
        if within_var > 1e-8:
            fisher_ratios.append(between_var / within_var)
        else:
            fisher_ratios.append(10.0)  # perfect separation

    avg_fisher = np.mean(fisher_ratios) if fisher_ratios else 0
    # Map Fisher ratio to 0-1 score: 0=no separation, 1=excellent
    # Fisher > 2.0 is very good, < 0.3 is poor
    separation_score = min(1.0, max(0.0, avg_fisher / 2.0))

    # ── 2. Intra-Position Tightness ──
    # Measures: are samples within each position clustered tightly?
    # High = consistent data, Low = noisy/scattered
    cv_per_position = []
    for p in positions_present:
        grp = df[df['position'] == p][FEATURE_NAMES].values
        if len(grp) < 3:
            continue
        stds = np.std(grp, axis=0)
        means = np.abs(np.mean(grp, axis=0))
        # Coefficient of variation per feature
        for s, m in zip(stds, means):
            if m > 1e-6:
                cv_per_position.append(s / m)

    avg_cv = np.mean(cv_per_position) if cv_per_position else 1.0
    # Map: CV < 0.1 = very tight (score=1), CV > 0.5 = loose (score=0)
    tightness_score = min(1.0, max(0.0, 1.0 - (avg_cv - 0.05) / 0.45))

    # ── 3. Position Balance ──
    # Measures: are all positions equally represented?
    counts = [len(df[df['position'] == p]) for p in positions_present]
    if counts and max(counts) > 0:
        min_ratio = min(counts) / max(counts)
        balance_score = min_ratio  # 1.0 = perfectly balanced
    else:
        balance_score = 0

    # ── 4. Outlier Ratio ──
    outlier_mask = pd.Series(False, index=df.index)
    for pos in positions_present:
        grp = df[df['position'] == pos]
        if len(grp) < 4:
            continue
        for feat in FEATURE_NAMES:
            mean = grp[feat].mean()
            std = grp[feat].std()
            if std > 0.001:
                mask = (grp[feat] - mean).abs() > 2.5 * std
                outlier_mask.loc[mask[mask].index] = True

    outlier_count = int(outlier_mask.sum())
    outlier_pct = round(outlier_count / len(df) * 100, 1) if len(df) > 0 else 0
    # Map: 0% outliers = score 1.0, >15% = score 0
    outlier_score = min(1.0, max(0.0, 1.0 - outlier_pct / 15.0))

    # ── Composite Quality Score ──
    quality = (
        0.40 * separation_score +
        0.30 * tightness_score +
        0.15 * balance_score +
        0.15 * outlier_score
    )

    result['quality_score'] = round(quality, 3)
    result['separation'] = round(separation_score, 3)
    result['tightness'] = round(tightness_score, 3)
    result['balance'] = round(balance_score, 3)
    result['outlier_count'] = outlier_count
    result['outlier_pct'] = outlier_pct
    result['consistency'] = round(quality, 3)  # backward compatibility
    result['breakdown'] = {
        'separation': round(separation_score, 3),
        'tightness': round(tightness_score, 3),
        'balance': round(balance_score, 3),
        'outlier': round(outlier_score, 3),
    }

    # ── Recommendation ──
    if quality < 0.40 or separation_score < 0.20:
        result['recommendation'] = 'REJECT'
        reasons = []
        if separation_score < 0.20:
            reasons.append(f"positions not distinct (sep={separation_score:.0%})")
        if tightness_score < 0.30:
            reasons.append(f"noisy data (tight={tightness_score:.0%})")
        if balance_score < 0.50:
            reasons.append(f"unbalanced ({min(counts)}-{max(counts)} samples)")
        if outlier_pct > 15:
            reasons.append(f"too many outliers ({outlier_pct:.0f}%)")
        result['reason'] = "Issues: " + ", ".join(reasons) if reasons else "Low overall quality"
    else:
        result['recommendation'] = 'ACCEPT'
        result['reason'] = f"Quality: {quality:.0%} (sep={separation_score:.0%}, tight={tightness_score:.0%})"

    return result


# ==============================================================================
# Screens
# ==============================================================================

def show_quality_report(report, user_name):
    """Show quality report after data collection. Returns 'accept' or 'reject'."""
    W, H = make_fullscreen(WIN)
    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        pw, ph = 560, 400
        px, py = (W - pw) // 2, (H - ph) // 2

        c.rounded_rect(px, py, pw, ph, CARD, radius=10)
        c.rounded_rect(px, py, pw, ph, BORDER, radius=10, thickness=1)

        c.text(px + pw // 2 - 120, py + 12, f"QUALITY REPORT: {user_name}", ACCENT, size=15, bold=True)
        c.line(px + 16, py + 38, px + pw - 16, py + 38, BORDER, 1)

        y = py + 50
        lx = px + 20
        rx = px + pw - 20

        # Samples
        c.text(lx, y, "Total Samples", DIM, size=13)
        st = str(report['samples'])
        sw, _ = c.text_size(st, size=14, bold=True)
        c.text(rx - sw, y, st, TEXT, size=14, bold=True)
        y += 28

        # Per position
        pos_str = "  ".join([f"{p}:{report['per_position'].get(p, 0)}" for p in POSITIONS])
        c.text(lx, y, pos_str, MUTED, size=11)
        y += 32

        # Consistency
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

        # Outliers
        op = report['outlier_pct']
        oc = GREEN if op < 5 else YELLOW if op < 15 else RED
        c.text(lx, y, "Outliers", DIM, size=13)
        ot = f"{report['outlier_count']}/{report['samples']} ({op:.1f}%)"
        ow, _ = c.text_size(ot, size=13)
        c.text(rx - ow, y, ot, oc, size=13)
        y += 36

        c.line(lx, y, rx, y, BORDER, 1)
        y += 12

        # Recommendation
        rec = report['recommendation']
        if rec == 'ACCEPT':
            c.text(lx, y, "RECOMMENDATION:  ACCEPT", GREEN, size=14, bold=True)
        else:
            c.text(lx, y, "RECOMMENDATION:  REJECT", RED, size=14, bold=True)
        y += 22
        c.text(lx, y, report['reason'], DIM, size=11)

        # Controls
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        hint = "[A] Accept    [R] Reject    [ESC] Cancel (delete data)"
        hw, _ = c.text_size(hint, size=12)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key in (ord('a'), ord('A')):
            pass  # reuse window
            return 'accept'
        elif key in (ord('r'), ord('R')):
            pass  # reuse window
            return 'reject'
        elif key == 27:
            pass  # reuse window
            return 'cancel'


def show_users_screen():
    """View all users with expandable sessions, allow toggle/delete/re-evaluate."""
    W, H = make_fullscreen(WIN)
    selected = 0
    expanded_user = -1  # index of expanded user, -1 = none

    while True:
        users_data = load_users()
        users = users_data.get('users', [])

        # Build flat list of visible items: user headers + session rows if expanded
        items = []
        for ui, u in enumerate(users):
            sessions = u.get('sessions', [])
            total_samp = sum(s.get('samples', 0) for s in sessions)
            acc_sessions = sum(1 for s in sessions if s.get('accepted', False))
            items.append({
                'type': 'user', 'ui': ui, 'name': u['name'],
                'sessions_count': len(sessions), 'total_samples': total_samp,
                'accepted_sessions': acc_sessions,
                'user_accepted': u.get('accepted', False),
                'expanded': ui == expanded_user,
            })
            if ui == expanded_user:
                for si, s in enumerate(sessions):
                    items.append({
                        'type': 'session', 'ui': ui, 'si': si,
                        'file': s.get('file', ''),
                        'samples': s.get('samples', 0),
                        'consistency': s.get('consistency', 0),
                        'outlier_pct': s.get('outlier_pct', 0),
                        'accepted': s.get('accepted', False),
                        'collected_at': s.get('collected_at', ''),
                    })

        if selected >= len(items):
            selected = max(0, len(items) - 1)

        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        c.text(0, 6, "  USER LIST", ACCENT, size=16, bold=True)
        total_users = len(users)
        total_sessions = sum(len(u.get('sessions', [])) for u in users)
        total_samples = sum(
            sum(s.get('samples', 0) for s in u.get('sessions', []))
            for u in users
        )
        st = f"{total_users} users  |  {total_sessions} sessions  |  {total_samples:,} samples"
        sw, _ = c.text_size(st, size=12)
        c.text(W - sw - 12, 8, st, DIM, size=12)

        if not items:
            c.text(W // 2 - 80, H // 2, "No users yet", DIM, size=16)
            c.text(W // 2 - 120, H // 2 + 30, "Press ESC to go back, add users first", MUTED, size=12)
        else:
            y = 40
            rh_user = 38
            rh_session = 30
            max_y = H - 80

            # Scrolling offset
            visible_start = 0
            if selected > 0:
                # Calculate how many rows fit
                total_row_h = 0
                for i in range(selected):
                    total_row_h += rh_user if items[i]['type'] == 'user' else rh_session
                if total_row_h > max_y - 70:
                    visible_start = max(0, selected - 3)

            for idx in range(visible_start, len(items)):
                it = items[idx]
                sel = idx == selected
                rh = rh_user if it['type'] == 'user' else rh_session

                if y + rh > max_y:
                    # Show "more" indicator
                    remaining = len(items) - idx
                    c.text(W // 2 - 40, y + 4, f"+{remaining} more...", MUTED, size=11)
                    break

                if it['type'] == 'user':
                    # ── User header row ──
                    bg = CARD_HOVER if sel else CARD
                    c.rect(0, y, W, rh, bg)
                    if sel:
                        c.rect(0, y, 4, rh, ACCENT)

                    # Expand/collapse indicator
                    arrow = "▼" if it['expanded'] else "▶"
                    c.text(12, y + 10, arrow, ACCENT if sel else DIM, size=13)

                    # Name
                    c.text(30, y + 8, it['name'], WHITE if sel else TEXT, size=15, bold=True)

                    # Stats
                    sess_t = f"{it['sessions_count']} session{'s' if it['sessions_count'] != 1 else ''}"
                    c.text(240, y + 10, sess_t, DIM, size=12)
                    samp_t = f"{it['total_samples']:,} samples"
                    c.text(360, y + 10, samp_t, DIM, size=12)

                    # Accepted sessions count
                    if it['accepted_sessions'] > 0:
                        ac_t = f"{it['accepted_sessions']}/{it['sessions_count']} accepted"
                        c.text(500, y + 10, ac_t, GREEN, size=12)
                    else:
                        c.text(500, y + 10, "none accepted", RED, size=12)

                    # User status
                    u_acc = it['user_accepted']
                    sc = GREEN if u_acc else RED
                    st = "✓" if u_acc else "✗"
                    c.text(W - 30, y + 10, st, sc, size=14, bold=True)

                    c.line(0, y + rh - 1, W, y + rh - 1, BORDER, 1)

                else:
                    # ── Session row (indented) ──
                    bg = SURFACE if sel else BG_DARK
                    c.rect(20, y, W - 20, rh, bg)
                    if sel:
                        c.rect(20, y, 3, rh, GREEN)

                    # Session index
                    si_label = f"Session {it['si'] + 1}"
                    c.text(36, y + 6, si_label, WHITE if sel else TEXT, size=13, bold=sel)

                    # Samples
                    c.text(180, y + 6, f"{it['samples']:,} samples", DIM, size=12)

                    # Consistency
                    cons = it['consistency']
                    cc = GREEN if cons > 0.7 else YELLOW if cons > 0.5 else RED
                    c.text(310, y + 6, f"{cons:.0%}", cc, size=12)

                    # Outliers
                    op = it['outlier_pct']
                    oc = GREEN if op < 5 else YELLOW if op < 15 else RED
                    c.text(380, y + 6, f"{op:.1f}% outliers", oc, size=12)

                    # Date
                    date_str = it['collected_at'][:10] if it['collected_at'] else "—"
                    c.text(500, y + 6, date_str, MUTED, size=11)

                    # Accepted status
                    s_acc = it['accepted']
                    sc = GREEN if s_acc else RED
                    s_icon = "✓" if s_acc else "✗"
                    c.text(W - 30, y + 6, s_icon, sc, size=13, bold=True)

                y += rh

        # Bottom bar
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        if items and selected < len(items):
            cur = items[selected]
            if cur['type'] == 'user':
                hint = "ENTER: Expand  |  [D] Delete User  |  ↑↓: Navigate  |  ESC: Back"
            else:
                hint = "[T] Toggle Accept  |  [D] Delete Session  |  [E] Re-evaluate  |  ↑↓: Navigate  |  ESC: Back"
        else:
            hint = "ESC: Back"
        hw, _ = c.text_size(hint, size=11)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=11)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:
            pass  # reuse window
            return
        elif key in (82, 0) and items:
            selected = (selected - 1) % len(items)
        elif key in (84, 1) and items:
            selected = (selected + 1) % len(items)
        elif key in (13, 10) and items and items[selected]['type'] == 'user':
            # Toggle expand/collapse
            ui = items[selected]['ui']
            if expanded_user == ui:
                expanded_user = -1
            else:
                expanded_user = ui
        elif key in (ord('t'), ord('T')) and items and items[selected]['type'] == 'session':
            # Toggle session accept/reject
            it = items[selected]
            ui, si = it['ui'], it['si']
            sess = users[ui]['sessions'][si]
            sess['accepted'] = not sess.get('accepted', False)
            # Update user-level accepted
            users[ui]['accepted'] = any(
                s.get('accepted', False) for s in users[ui].get('sessions', [])
            )
            save_users(users_data)
            status = "Accepted" if sess['accepted'] else "Rejected"
            print(f"  {users[ui]['name']} Session {si+1}: {status}")
        elif key in (ord('d'), ord('D')) and items:
            it = items[selected]
            pass  # reuse window
            if it['type'] == 'user':
                ui = it['ui']
                u = users[ui]
                if show_confirm("Delete User",
                                f"Delete {u['name']} and ALL {len(u.get('sessions', []))} sessions?"):
                    user_dir = _get_user_dir(u['name'])
                    if os.path.isdir(user_dir):
                        shutil.rmtree(user_dir)
                    users.pop(ui)
                    save_users(users_data)
                    expanded_user = -1
                    selected = max(0, selected - 1)
                    print(f"  Deleted {u['name']} and all sessions")
            else:
                ui, si = it['ui'], it['si']
                u = users[ui]
                sess = u['sessions'][si]
                if show_confirm("Delete Session",
                                f"Delete Session {si+1} of {u['name']}? ({sess.get('samples', 0)} samples)"):
                    fpath = os.path.join(_get_user_dir(u['name']), sess.get('file', ''))
                    if os.path.exists(fpath):
                        os.remove(fpath)
                    u['sessions'].pop(si)
                    # Update user-level accepted
                    u['accepted'] = any(
                        s.get('accepted', False) for s in u.get('sessions', [])
                    )
                    # Remove user entirely if no sessions left
                    if not u['sessions']:
                        user_dir = _get_user_dir(u['name'])
                        if os.path.isdir(user_dir):
                            shutil.rmtree(user_dir)
                        users.pop(ui)
                        expanded_user = -1
                    save_users(users_data)
                    selected = max(0, selected - 1)
                    print(f"  Deleted session {si+1}")
            W, H = make_fullscreen(WIN)
        elif key in (ord('e'), ord('E')) and items and items[selected]['type'] == 'session':
            it = items[selected]
            ui, si = it['ui'], it['si']
            u = users[ui]
            sess = u['sessions'][si]
            fpath = os.path.join(_get_user_dir(u['name']), sess.get('file', ''))
            if os.path.exists(fpath):
                print(f"  Re-evaluating {u['name']} Session {si+1}...")
                report = evaluate_user_data(fpath)
                sess['consistency'] = report['consistency']
                sess['outlier_pct'] = report['outlier_pct']
                sess['outlier_count'] = report['outlier_count']
                sess['samples'] = report['samples']
                sess['per_position'] = report['per_position']
                sess['accepted'] = report['recommendation'] == 'ACCEPT'
                u['accepted'] = any(
                    s.get('accepted', False) for s in u.get('sessions', [])
                )
                save_users(users_data)
                print(f"  Session {si+1}: {report['recommendation']} ({report['consistency']:.0%})")


def _show_training_summary(accepted):
    """Show training summary confirmation screen.
    Returns True to proceed with training, False to go back."""
    W, H = make_fullscreen(WIN)

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        pw, ph = 560, 440
        px, py = (W - pw) // 2, (H - ph) // 2

        c.rounded_rect(px, py, pw, ph, CARD, radius=10)
        c.rounded_rect(px, py, pw, ph, ACCENT, radius=10, thickness=2)

        y = py + 14
        lx = px + 24
        rx = px + pw - 24

        c.text(px + pw // 2 - 90, y, "TRAINING SUMMARY", ACCENT, size=17, bold=True)
        y += 32
        c.line(px + 16, y, px + pw - 16, y, BORDER, 1)
        y += 14

        # ── Accepted users detail ──
        c.text(lx, y, "ACCEPTED SESSIONS", GREEN, size=12, bold=True)
        y += 22

        total_samples = 0
        total_sessions = 0
        for i, u in enumerate(accepted):
            name = u.get('name', 'Unknown')
            sessions = u.get('sessions', [])
            acc_sess = [s for s in sessions if s.get('accepted', False)]
            samp = sum(s.get('samples', 0) for s in acc_sess)
            total_samples += samp
            total_sessions += len(acc_sess)

            if i < 6:  # Show first 6 users
                cc = GREEN if len(acc_sess) > 0 else YELLOW
                c.text(lx + 10, y, f"{i+1}. {name}", TEXT, size=12)
                info = f"{samp:,} samples  |  {len(acc_sess)} session{'s' if len(acc_sess) != 1 else ''}"
                iw, _ = c.text_size(info, size=11)
                c.text(rx - iw, y, info, cc, size=11)
                y += 20

        if len(accepted) > 6:
            c.text(lx + 10, y, f"+{len(accepted) - 6} more users...", MUTED, size=10)
            y += 20

        y += 6
        c.line(lx, y, rx, y, BORDER, 1)
        y += 12

        # ── Training info ──
        c.text(lx, y, "TRAINING INFO", ACCENT, size=12, bold=True)
        y += 22
        c.text(lx + 10, y, f"Users:       {len(accepted)}", TEXT, size=13)
        y += 22
        c.text(lx + 10, y, f"Sessions:    {total_sessions}", TEXT, size=13)
        y += 22
        c.text(lx + 10, y, f"Samples:     {total_samples:,}", TEXT, size=13)
        y += 22
        c.text(lx + 10, y, f"Positions:   {len(POSITIONS)}", TEXT, size=13)
        y += 22
        c.text(lx + 10, y, f"Features:    {len(FEATURE_NAMES)}", TEXT, size=13)
        y += 28

        # ── Output ──
        c.text(lx, y, "OUTPUT", DIM, size=11, bold=True)
        y += 18
        c.text(lx + 10, y, "data/default_dataset.csv", MUTED, size=11)
        y += 16
        c.text(lx + 10, y, "models/ (5 models + default + current)", MUTED, size=11)

        # Bottom bar
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        hint = "[C] Create Model & Dataset    [ESC] Go Back"
        hw, _ = c.text_size(hint, size=12)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:
            pass  # reuse window
            return False
        elif key in (ord('c'), ord('C'), 13, 10):
            pass  # reuse window
            return True


def show_create_model_screen():
    """Create default model from accepted users, save to main app."""
    import train_model

    users_data = load_users()
    users = users_data.get('users', [])
    accepted = [u for u in users if u.get('accepted', False)]

    if not accepted:
        print("  No accepted users! Accept at least one user first.")
        return

    W, H = make_fullscreen(WIN)

    # Load existing model info (if any)
    import train_model
    history = train_model.load_history()
    has_model = os.path.exists(MAIN_DEFAULT_MODEL)
    existing_results = None
    if has_model:
        try:
            existing_results = train_model.load_all_results()
        except Exception:
            existing_results = None

    btn_selected = 0  # 0=Replace Model, 1=Cancel

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        pw, ph = 600, 500
        px, py = (W - pw) // 2, (H - ph) // 2

        c.rounded_rect(px, py, pw, ph, CARD, radius=10)
        border_col = GREEN if has_model else BORDER
        c.rounded_rect(px, py, pw, ph, border_col, radius=10, thickness=2 if has_model else 1)

        y = py + 14
        lx = px + 24
        rx = px + pw - 24

        if has_model:
            c.text(px + pw // 2 - 100, y, "CURRENT MODEL INFO", GREEN, size=17, bold=True)
        else:
            c.text(px + pw // 2 - 80, y, "NO MODEL FOUND", YELLOW, size=17, bold=True)
        y += 32
        c.line(px + 16, y, px + pw - 16, y, BORDER, 1)
        y += 12

        # ── Existing model performance ──
        if has_model and existing_results:
            best = existing_results[0]
            model_name = best.get('name', best.get('short', 'Unknown'))
            ho_acc = best.get('holdout_accuracy', best.get('accuracy', 0))
            cv_acc = best.get('cv_accuracy', best.get('accuracy', 0))

            c.text(lx, y, f"Best Model:  {model_name}", GREEN, size=14, bold=True)
            y += 24
            c.text(lx, y, f"Holdout:  {ho_acc:.1%}", GREEN, size=13, bold=True)
            cv_t = f"CV: {cv_acc:.1%}"
            cvw, _ = c.text_size(cv_t, size=12)
            c.text(rx - cvw, y, cv_t, DIM, size=12)
            y += 6
            c.progress_bar(lx, y + 14, pw - 48, 6, ho_acc, 1.0, GREEN)
            y += 28

            # All models comparison
            c.line(lx, y, rx, y, BORDER, 1)
            y += 8
            c.text(lx, y, "ALL MODELS", ACCENT, size=11, bold=True)
            y += 18
            for r in existing_results:
                is_best = r['key'] == best['key']
                col = GREEN if is_best else TEXT
                tag = " *" if is_best else ""
                ho = r.get('holdout_accuracy', r['accuracy'])
                c.text(lx + 8, y, f"{r['name']}{tag}", col, size=12, bold=is_best)
                at = f"{ho:.1%}"
                aw, _ = c.text_size(at, size=12, bold=is_best)
                c.text(rx - aw, y, at, col, size=12, bold=is_best)
                y += 4
                c.progress_bar(lx + 8, y + 10, pw - 64, 3, ho, 1.0,
                               GREEN if is_best else BORDER)
                y += 18
            y += 4

        elif has_model:
            # Model exists but no detailed results cached
            base_acc = history.get('base_accuracy', 0)
            base_samp = history.get('base_samples', 0)
            c.text(lx, y, f"Accuracy:  {base_acc:.1%}", GREEN, size=14, bold=True)
            y += 6
            c.progress_bar(lx, y + 14, pw - 48, 6, base_acc, 1.0, GREEN)
            y += 28
            c.text(lx, y, f"Samples: {base_samp:,}", DIM, size=12)
            y += 28

        else:
            c.text(lx, y, "No default model has been created yet.", DIM, size=13)
            y += 22
            c.text(lx, y, "Accept users and collect data, then create a model.", DIM, size=12)
            y += 28

        # ── Accepted users summary ──
        c.line(lx, y, rx, y, BORDER, 1)
        y += 8
        c.text(lx, y, "DATA AVAILABLE", ACCENT, size=11, bold=True)
        y += 18

        total_samples = 0
        total_sessions = 0
        for u in accepted:
            sessions = u.get('sessions', [])
            acc_sess = [s for s in sessions if s.get('accepted', False)]
            samp = sum(s.get('samples', 0) for s in acc_sess)
            total_samples += samp
            total_sessions += len(acc_sess)

        c.text(lx + 8, y, f"Users: {len(accepted)}     Sessions: {total_sessions}     Samples: {total_samples:,}", TEXT, size=12)
        y += 20

        for i, u in enumerate(accepted[:4]):  # Show first 4 users
            name = u.get('name', 'Unknown')
            sessions = u.get('sessions', [])
            acc_sess = [s for s in sessions if s.get('accepted', False)]
            samp = sum(s.get('samples', 0) for s in acc_sess)
            c.text(lx + 8, y, f"{name}", DIM, size=11)
            info = f"{samp:,} samp  |  {len(acc_sess)} sess"
            iw, _ = c.text_size(info, size=11)
            c.text(rx - iw, y, info, DIM, size=11)
            y += 16
        if len(accepted) > 4:
            c.text(lx + 8, y, f"+{len(accepted) - 4} more users...", MUTED, size=10)

        # ── Action buttons ──
        btn_y = py + ph - 60
        n_btns = 3
        btn_gap_inner = 8
        btn_w = (pw - 48 - btn_gap_inner * (n_btns - 1)) // n_btns
        btn_h = 36
        replace_label = "Replace Model" if has_model else "Create Model"
        btn_labels = [replace_label, "Insights", "Cancel"]
        btn_colors = [GREEN, ACCENT, DIM]

        for bi, (label, bc) in enumerate(zip(btn_labels, btn_colors)):
            bx = px + 24 + bi * (btn_w + btn_gap_inner)
            sel = bi == btn_selected
            c.rounded_rect(bx, btn_y, btn_w, btn_h,
                           CARD_HOVER if sel else CARD, radius=6)
            c.rounded_rect(bx, btn_y, btn_w, btn_h,
                           bc if sel else BORDER, radius=6,
                           thickness=2 if sel else 1)
            tw, _ = c.text_size(label, size=12, bold=True)
            c.text(bx + (btn_w - tw) // 2, btn_y + 10,
                   label, bc if sel else DIM, size=12, bold=sel)

        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        c.text(W // 2 - 80, H - 24,
               "\u25c0\u25b6: Select  |  ENTER: Confirm", DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:
            pass  # reuse window
            return
        elif key in (81, 2):  # LEFT
            btn_selected = (btn_selected - 1) % n_btns
        elif key in (83, 3):  # RIGHT
            btn_selected = (btn_selected + 1) % n_btns
        elif key in (13, 10):  # ENTER
            if btn_selected == 0:
                # Replace/Create Model → show summary first
                pass  # reuse window
                proceed = _show_training_summary(accepted)
                if proceed:
                    break
                else:
                    W, H = make_fullscreen(WIN)
            elif btn_selected == 1:
                # Insights — show insights for current model's data
                if has_model and os.path.exists(MAIN_DEFAULT_CSV):
                    pass  # reuse window
                    import training_insights
                    data = pd.read_csv(MAIN_DEFAULT_CSV)
                    res = existing_results or []
                    training_insights.show_insights_screen(data, res, 0.20)
                    W, H = make_fullscreen(WIN)
                # If no model, do nothing
            else:
                # Cancel
                pass  # reuse window
                return

    # ── Build the model ──
    print("\n  Merging accepted session data...")
    dfs = []
    for u in accepted:
        user_dir = _get_user_dir(u['name'])
        for s in u.get('sessions', []):
            if not s.get('accepted', False):
                continue
            fpath = os.path.join(user_dir, s.get('file', ''))
            if os.path.exists(fpath):
                df = pd.read_csv(fpath)
                dfs.append(df)
                print(f"    + {u['name']} / {s['file']}: {len(df)} rows")

    if not dfs:
        print("  No data files found!")
        return

    merged = pd.concat(dfs, ignore_index=True)
    merged = merged[merged['position'].isin(POSITIONS)]
    merged = merged.dropna(subset=FEATURE_NAMES)
    print(f"  Merged: {len(merged)} samples")

    # Clean
    cleaned = train_model.clean_data(merged)
    print(f"  After cleaning: {len(cleaned)} samples (removed {len(merged) - len(cleaned)} outliers)")

    # Train ALL models
    cfg = load_creator_config()
    test_split = cfg.get('test_split', 0.20)
    _show_loading_sub = f"{len(cleaned)} samples \u2022 {int(test_split*100)}% test split"
    print(f"  Training all models (test_split={int(test_split*100)}%)...")
    results = _run_with_spinner(
        "Training models...", _show_loading_sub,
        train_model.train_all_models, cleaned, clean=False, test_split=test_split)

    if not results:
        print("  Training failed!")
        return

    best = results[0]
    model = best['model']
    accuracy = best['accuracy']
    n_samples = best['n_samples']
    model_name = best['name']

    print(f"\n  Model comparison:")
    for r in results:
        tag = " ★ BEST" if r['key'] == best['key'] else ""
        cv_a = r.get('cv_accuracy', r['accuracy'])
        ho_a = r.get('holdout_accuracy', r['accuracy'])
        print(f"    {r['name']}: holdout={ho_a:.1%}  cv={cv_a:.1%}{tag}")

    # Save default dataset (keep only the standard columns, no user names)
    os.makedirs(MAIN_DATA_DIR, exist_ok=True)
    save_cols = ['position', 'timestamp'] + FEATURE_NAMES
    cleaned[save_cols].to_csv(MAIN_DEFAULT_CSV, index=False)
    print(f"  Saved: data/default_dataset.csv ({len(cleaned)} rows)")

    # Save models — all 5 individually + best as default/current
    import shutil
    os.makedirs(MAIN_MODEL_DIR, exist_ok=True)
    train_model.save_all_models(results)
    best_path = train_model._model_path(best['key'])
    shutil.copy2(best_path, MAIN_DEFAULT_MODEL)
    shutil.copy2(best_path, MAIN_CURRENT_MODEL)
    print(f"  Saved: all 5 models + default_model.pkl + current_model.pkl")

    # Update history
    history = train_model.load_history()
    history['base_samples'] = n_samples
    history['base_accuracy'] = round(accuracy, 4)
    train_model.save_history(history)
    print(f"  Updated: models/history.json")

    # Show result screen with full comparison + Insights buttons
    W, H = make_fullscreen(WIN)
    btn_selected = 0  # 0=Continue, 1=View Insights, 2=Save PDF
    n_buttons = 3
    pdf_flash = 0

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        pw, ph = 580, 490
        px, py = (W - pw) // 2, (H - ph) // 2
        c.rounded_rect(px, py, pw, ph, CARD, radius=10)
        c.rounded_rect(px, py, pw, ph, GREEN, radius=10, thickness=2)

        c.text(px + pw // 2 - 90, py + 14, "MODEL CREATED!", GREEN, size=20, bold=True)
        c.line(px + 16, py + 44, px + pw - 16, py + 44, BORDER, 1)

        y = py + 56
        lx = px + 24
        rx = px + pw - 24

        c.text(lx, y, f"Best: {model_name}", GREEN, size=16, bold=True)
        y += 28
        ho_acc = best.get('holdout_accuracy', accuracy)
        cv_acc = best.get('cv_accuracy', accuracy)
        c.text(lx, y, f"Holdout:  {ho_acc:.1%}", GREEN, size=15, bold=True)
        cv_t = f"CV: {cv_acc:.1%}"
        cvw, _ = c.text_size(cv_t, size=13)
        c.text(rx - cvw, y, cv_t, DIM, size=13)
        y += 6
        c.progress_bar(lx, y + 14, pw - 48, 7, ho_acc, 1.0, GREEN)
        y += 30

        c.text(lx, y, f"Samples: {n_samples:,}   |   Users: {len(accepted)}   |   Positions: {len(POSITIONS)}", DIM, size=12)
        y += 28

        # Comparison table
        c.line(lx, y, rx, y, BORDER, 1)
        y += 10
        c.text(lx, y, "ALL MODELS", ACCENT, size=12, bold=True)
        y += 22

        for r in results:
            is_best = r['key'] == best['key']
            col = GREEN if is_best else TEXT
            tag = " \u2605" if is_best else ""
            ho = r.get('holdout_accuracy', r['accuracy'])
            cv_a = r.get('cv_accuracy', r['accuracy'])
            c.text(lx + 8, y, f"{r['name']}{tag}", col, size=13, bold=is_best)
            at = f"{ho:.1%} / {cv_a:.1%}"
            aw, _ = c.text_size(at, size=13, bold=is_best)
            c.text(rx - aw, y, at, col, size=13, bold=is_best)
            y += 4
            c.progress_bar(lx + 8, y + 12, pw - 64, 4, ho, 1.0,
                           GREEN if is_best else BORDER)
            y += 22

        y += 8
        c.text(lx, y, "Default model is now ready in the main app!", DIM, size=11)

        # ── Action Buttons ──
        btn_y = py + ph - 70
        btn_w = (pw - 48 - 16) // 3  # 3 buttons with gaps
        btn_h = 36
        btn_labels = ["Continue", "Insights", "Save PDF"]
        btn_colors = [GREEN, ACCENT, ACCENT]

        for bi, (label, bc) in enumerate(zip(btn_labels, btn_colors)):
            bx = px + 24 + bi * (btn_w + 8)
            sel = bi == btn_selected
            c.rounded_rect(bx, btn_y, btn_w, btn_h,
                           CARD_HOVER if sel else CARD, radius=6)
            c.rounded_rect(bx, btn_y, btn_w, btn_h,
                           bc if sel else BORDER, radius=6,
                           thickness=2 if sel else 1)
            tw, _ = c.text_size(label, size=12, bold=True)
            c.text(bx + (btn_w - tw) // 2, btn_y + 10,
                   label, bc if sel else DIM, size=12, bold=sel)

        # PDF saved flash
        if pdf_flash and time.time() - pdf_flash < 2.0:
            c.text(px + pw // 2 - 40, py + ph - 24, "\u2713 PDF Saved!",
                   GREEN, size=12, bold=True)

        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        c.text(W // 2 - 100, H - 24,
               "\u25c0\u25b6: Select  |  ENTER: Confirm", DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:  # ESC
            pass  # reuse window
            return
        elif key in (81, 2):  # LEFT
            btn_selected = (btn_selected - 1) % n_buttons
        elif key in (83, 3):  # RIGHT
            btn_selected = (btn_selected + 1) % n_buttons
        elif key in (13, 10):  # ENTER
            if btn_selected == 0:
                # Continue
                pass  # reuse window
                return
            elif btn_selected == 1:
                # View Insights
                pass  # reuse window
                import training_insights
                test_split = cfg.get('test_split', 0.20) if cfg else 0.20
                training_insights.show_insights_screen(
                    cleaned, results, test_split)
                W, H = make_fullscreen(WIN)
            elif btn_selected == 2:
                # Save PDF Report — let user choose location
                import training_insights
                test_split = cfg.get('test_split', 0.20) if cfg else 0.20
                charts = training_insights.generate_all_insights(
                    cleaned, results, test_split)
                from datetime import datetime as _dt
                default_fname = f"training_report_{_dt.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                # Native file dialog
                pdf_path = None
                try:
                    import tkinter as _tk
                    from tkinter import filedialog as _fd
                    _root = _tk.Tk()
                    _root.withdraw()
                    _root.attributes('-topmost', True)
                    pdf_path = _fd.asksaveasfilename(
                        title="Save Training Report",
                        defaultextension=".pdf",
                        filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
                        initialfile=default_fname,
                        initialdir=os.path.expanduser('~'),
                    )
                    _root.destroy()
                except Exception:
                    pass
                if not pdf_path:
                    # User cancelled — skip save
                    continue
                training_insights.export_pdf_report(
                    charts, results, cleaned, pdf_path)
                print(f"  \u2705 Report saved: {pdf_path}")
                pdf_flash = time.time()


# ==============================================================================
# User Selection (New or Existing)
# ==============================================================================
def _show_user_select(existing_users):
    """
    Show a visual screen to select an existing user or create a new one.
    Returns (name, is_new) or (None, False) if cancelled.
    """
    W, H = make_fullscreen(WIN)

    # Options: "Create New User" + list of existing users
    options = [{'type': 'new', 'label': '+ Create New User'}]
    for u in existing_users:
        sessions = u.get('sessions', [])
        samp = sum(s.get('samples', 0) for s in sessions)
        n_sess = len(sessions)
        acc = "\u2713" if u.get('accepted', False) else "\u2717"
        options.append({
            'type': 'existing',
            'name': u['name'],
            'label': f"{acc} {u['name']} ({n_sess} session{'s' if n_sess != 1 else ''}, {samp:,} samples)",
        })

    selected = 0
    entering_name = False
    new_name = ""

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)
        c.text(0, 6, "  SELECT USER", ACCENT, size=16, bold=True)
        c.text(12, 32, "Choose an existing user to add more sessions, or create a new user", DIM, size=12)

        cw = min(500, W - 60)
        cx = (W - cw) // 2
        ch = 44
        gap = 4
        total_h = len(options) * (ch + gap)
        sy = max(70, (H - total_h) // 2 - 40)

        if entering_name:
            # Name input mode
            c.text(cx, sy - 10, "Enter new user name:", TEXT, size=15)
            c.rounded_rect(cx, sy + 20, cw, 50, CARD, radius=6)
            c.rounded_rect(cx, sy + 20, cw, 50, ACCENT, radius=6, thickness=2)

            cursor = "\u2502" if int(time.time() * 2) % 2 else " "
            display = new_name + cursor
            c.text(cx + 16, sy + 34, display, WHITE, size=18, bold=True)

            c.text(cx, sy + 82, "ENTER: Confirm  |  ESC: Cancel", DIM, size=12)
        else:
            for i, opt in enumerate(options):
                y = sy + i * (ch + gap)
                sel = i == selected

                bg = CARD_HOVER if sel else CARD
                c.rounded_rect(cx, y, cw, ch, bg, radius=6)
                if sel:
                    c.rounded_rect(cx, y, cw, ch, ACCENT, radius=6, thickness=1)
                    c.rect(cx, y, 3, ch, ACCENT)
                else:
                    c.rounded_rect(cx, y, cw, ch, BORDER, radius=6, thickness=1)

                if opt['type'] == 'new':
                    c.text(cx + 16, y + 12, opt['label'], GREEN if sel else ACCENT, size=15, bold=True)
                else:
                    c.text(cx + 16, y + 12, opt['label'], WHITE if sel else TEXT, size=14)

        # Bottom bar
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        if not entering_name:
            hint = "UP/DOWN: Navigate  |  ENTER: Select  |  ESC: Cancel"
            hw, _ = c.text_size(hint, size=12)
            c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if entering_name:
            if key == 27:  # ESC — cancel name input
                entering_name = False
                new_name = ""
            elif key in (13, 10):  # ENTER — confirm name
                name = new_name.strip()
                if name:
                    pass  # reuse window
                    return name, True
            elif key == 8 or key == 127:  # Backspace
                new_name = new_name[:-1]
            elif 32 <= key <= 126:  # Printable ASCII
                new_name += chr(key)
        else:
            if key == 27:  # ESC
                pass  # reuse window
                return None, False
            elif key in (82, 0):  # UP
                selected = (selected - 1) % len(options)
            elif key in (84, 1):  # DOWN
                selected = (selected + 1) % len(options)
            elif key in (13, 10):  # ENTER
                opt = options[selected]
                if opt['type'] == 'new':
                    entering_name = True
                    new_name = ""
                else:
                    pass  # reuse window
                    return opt['name'], False

    pass  # reuse window
    return None, False


# ==============================================================================
# Main Menu
# ==============================================================================
def show_main_menu(cam_idx):
    W, H = make_fullscreen(WIN)

    users_data = load_users()
    users = users_data.get('users', [])
    accepted = sum(1 for u in users if u.get('accepted', False))
    total_sessions = sum(len(u.get('sessions', [])) for u in users)
    total_acc_sessions = sum(
        sum(1 for s in u.get('sessions', []) if s.get('accepted', False))
        for u in users
    )
    total_samples = sum(
        sum(s.get('samples', 0) for s in u.get('sessions', []) if s.get('accepted', False))
        for u in users
    )

    items = [
        ("Collect Data", "New user or add session to existing user"),
        ("View Users", f"Manage users & sessions ({len(users)} users, {total_sessions} sessions)"),
        ("Create Model", "Build default model & dataset"),
        ("Settings", "Collection settings & camera"),
    ]
    selected = 0

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        c.text(0, 8, "  DEFAULT MODEL", ACCENT, size=24, bold=True)
        c.text(0, 38, "  CREATOR", TEXT, size=24, bold=True)
        c.text(12, 68, "Multi-User Data Collection Tool", DIM, size=13)

        # Left panel: menu items
        panel_w = W // 2 - 10
        item_h = 62
        item_gap = 6
        total_items_h = len(items) * (item_h + item_gap) - item_gap
        items_y = max(100, (H - total_items_h) // 2)

        for i, (label, desc) in enumerate(items):
            y = items_y + i * (item_h + item_gap)
            is_sel = i == selected

            bg = CARD_HOVER if is_sel else CARD
            c.rect(0, y, panel_w, item_h, bg)
            if is_sel:
                c.rect(0, y, 4, item_h, ACCENT)
                c.rect(0, y, panel_w, item_h, ACCENT, thickness=1)
            else:
                c.rect(panel_w, y, 1, item_h, BORDER)

            c.text(14, y + 12, str(i + 1), ACCENT if is_sel else MUTED, size=22, bold=True)
            c.text(48, y + 10, label, WHITE if is_sel else TEXT, size=18, bold=is_sel)
            c.text(48, y + 36, desc, DIM, size=12)

        # Right panel: status overview (dynamic height)
        rx = W // 2 + 10
        rw = W // 2 - 10
        ry = items_y

        # Calculate required height for content
        stats_h = 48 + 6 * 36  # header + 6 stat rows
        user_line_h = 16
        max_panel_h = H - 32 - ry - 12  # don't overlap bottom bar
        users_header_h = 18 if users else 0
        overflow_line = 16  # space for "+N more..."
        avail_for_users = max_panel_h - stats_h - users_header_h - overflow_line - 10
        max_users_visible = max(0, avail_for_users // user_line_h)
        n_visible = min(len(users), max_users_visible)
        has_overflow = len(users) > n_visible
        panel_h = stats_h + users_header_h + n_visible * user_line_h + (overflow_line if has_overflow else 0) + 10

        c.rect(rx, ry, rw, panel_h, CARD)
        c.rect(rx, ry, rw, panel_h, BORDER, thickness=1)

        c.text(rx + 16, ry + 10, "COLLECTION STATUS", ACCENT, size=14, bold=True)
        c.line(rx + 16, ry + 34, rx + rw - 16, ry + 34, BORDER, 1)

        iy = ry + 48
        row_h = 36

        c.text(rx + 16, iy, "Total Users", DIM, size=12)
        ut = str(len(users))
        uw, _ = c.text_size(ut, size=18, bold=True)
        c.text(rx + rw - uw - 16, iy, ut, TEXT, size=18, bold=True)
        iy += row_h

        c.text(rx + 16, iy, "Accepted Users", DIM, size=12)
        ac = GREEN if accepted > 0 else DIM
        at = str(accepted)
        aw, _ = c.text_size(at, size=18, bold=True)
        c.text(rx + rw - aw - 16, iy, at, ac, size=18, bold=True)
        iy += row_h

        c.text(rx + 16, iy, "Total Sessions", DIM, size=12)
        sess_t = f"{total_acc_sessions}/{total_sessions}"
        sw2, _ = c.text_size(sess_t, size=14, bold=True)
        c.text(rx + rw - sw2 - 16, iy, sess_t, GREEN if total_acc_sessions > 0 else DIM, size=14, bold=True)
        iy += row_h

        c.text(rx + 16, iy, "Accepted Samples", DIM, size=12)
        ts = f"{total_samples:,}"
        tsw, _ = c.text_size(ts, size=14)
        c.text(rx + rw - tsw - 16, iy, ts, TEXT, size=14)
        iy += row_h

        c.text(rx + 16, iy, "Est. per Position", DIM, size=12)
        epp = total_samples // len(POSITIONS) if total_samples > 0 else 0
        es = f"~{epp:,}"
        esw, _ = c.text_size(es, size=14)
        c.text(rx + rw - esw - 16, iy, es, TEXT, size=14)
        iy += row_h

        # Per-user mini list (capped to available space)
        if users:
            c.text(rx + 16, iy, "Users:", DIM, size=11)
            iy += 18
            for u in users[:n_visible]:
                name = u.get('name', '?')[:16]
                n_sess = len(u.get('sessions', []))
                acc_icon = "\u2713" if u.get('accepted', False) else "\u2717"
                acc_col = GREEN if u.get('accepted', False) else RED
                c.text(rx + 20, iy, f"{acc_icon} {name}", acc_col, size=11)
                samp = sum(s.get('samples', 0) for s in u.get('sessions', []))
                c.text(rx + rw - 100, iy, f"{n_sess}s | {samp:,}", DIM, size=11)
                iy += user_line_h
            if has_overflow:
                more = len(users) - n_visible
                c.text(rx + 20, iy, f"+{more} more...", MUTED, size=10)

        # Bottom bar
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)
        hint = "UP/DOWN: Navigate  |  ENTER: Select  |  1-4: Quick  |  ESC: Exit"
        hw, _ = c.text_size(hint, size=12)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:
            pass  # reuse window
            return -1
        elif key in (13, 10):
            pass  # reuse window
            return selected + 1
        elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
            pass  # reuse window
            return key - ord('0')
        elif key in (82, 0):
            selected = (selected - 1) % len(items)
        elif key in (84, 1):
            selected = (selected + 1) % len(items)


# ==============================================================================
# Creator Settings Screen
# ==============================================================================
def show_creator_settings(cam_idx):
    """Full settings screen for the Default Model Creator. Returns updated cam_idx."""
    import time as _time
    import threading

    cfg = load_creator_config()
    original = dict(cfg)
    original_cam = cam_idx

    # Background camera detection — UI renders instantly
    cam_indices = []
    cam_ready = False

    def _bg_detect():
        nonlocal cam_indices, cam_ready
        cameras = detect_cameras()
        cam_indices = [c['index'] for c in cameras] if cameras else []
        cam_ready = True

    threading.Thread(target=_bg_detect, daemon=True).start()

    def _camera_label(idx):
        if not cam_ready:
            return f"Camera {idx}  (detecting...)" if idx >= 0 else "Detecting..."
        if idx < 0:
            return "None"
        return f"Camera {idx}"

    settings = [
        # Section headers use None as skey — not selectable
        (None,                   'CAMERA',              None,                                  'section'),
        ('camera_index',        'Camera',           lambda v: _camera_label(v),       'cam'),
        ('_refresh_cameras',    'Refresh Cameras',  None,                             'action'),

        (None,                   'DATA COLLECTION',     None,                                  'section'),
        ('rounds',              'Rounds',           lambda v: f"{v}",                  'int_rounds'),
        ('sec_per_visit',       'Sec per Visit',    lambda v: f"{v}s",                 'int_sec'),
        ('countdown',           'Countdown',        lambda v: f"{v:.1f}s",             'float_01'),
        ('move_interval',       'Target Move Speed', lambda v: f"{v:.1f}s",            'float_01'),
        ('min_sample_interval', 'Sample Interval',  lambda v: f"{int(v*1000)}ms",      'float_001'),
        ('zone_size',           'Zone Size',        lambda v: f"1/{v} (~{100//v}%)",   'int_zone'),
        ('randomize_order',     'Randomize Order',  lambda v: "Yes" if v else "No",    'bool'),
        ('show_symbols',        'Show Symbols',     lambda v: "Yes" if v else "No",    'bool'),

        (None,                   'TRAINING',            None,                                  'section'),
        ('test_split',          'Test Split',       lambda v: f"{int(v*100)}%",        'pct'),
        ('cv_folds',            'CV Folds',         lambda v: f"{v}",                  'int_cv'),
    ]

    # Build selectable indices (skip section headers, include action items)
    selectable = [i for i in range(len(settings)) if settings[i][3] != 'section']
    selected_idx = 0  # index into selectable[]
    total_selectable = len(selectable) + 1  # +1 for Reset button
    saved_flash = 0
    scroll_offset = 0
    cam_refresh_flash = 0

    W, H = make_fullscreen(WIN)

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        cw = min(520, W - 40)
        cx = (W - cw) // 2
        ch = 46
        section_h = 28
        gap = 4

        # Calculate total content height
        th = 0
        for s in settings:
            th += section_h + gap if s[3] == 'section' else ch + gap
        th += ch + 20  # Reset button + spacing

        # Viewport: area between header (y=30) and bottom bar (y=H-32)
        viewport_top = 30
        viewport_bot = H - 32
        viewport_h = viewport_bot - viewport_top

        # Auto-scroll: find selected item's y position
        sel_y = 0
        for si, s in enumerate(settings):
            is_section = s[3] == 'section'
            item_h = section_h + gap if is_section else ch + gap
            if not is_section:
                try:
                    sel_list_idx = selectable.index(si)
                    if sel_list_idx == selected_idx:
                        break
                except ValueError:
                    pass
            sel_y += item_h
        # For Reset button
        if selected_idx >= len(selectable):
            sel_y = th - (ch + 20) + (selected_idx - len(selectable)) * (ch + 10)

        # Auto-scroll to keep selected item visible
        scroll_pad = ch + 20
        if sel_y - scroll_offset < scroll_pad:
            scroll_offset = max(0, sel_y - scroll_pad)
        elif sel_y - scroll_offset > viewport_h - scroll_pad:
            scroll_offset = sel_y - viewport_h + scroll_pad
        scroll_offset = max(0, min(scroll_offset, max(0, th - viewport_h + 10)))

        # Start Y with scroll offset
        sy = viewport_top - scroll_offset

        current_selected = selectable[selected_idx] if selected_idx < len(selectable) else -1
        y_pos = sy

        for i, (skey, label, fmt, stype) in enumerate(settings):
            if stype == 'section':
                # Section header
                y_pos += 6
                if viewport_top - 20 < y_pos + 22 < viewport_bot + 10:
                    c.text(cx + 8, y_pos + 4, label, ACCENT, size=13, bold=True)
                    c.line(cx + 8, y_pos + 22, cx + cw - 8, y_pos + 22, BORDER, 1)
                y_pos += section_h + gap
                continue

            sel = (i == current_selected)

            # Only draw if visible
            if viewport_top - ch < y_pos < viewport_bot:
                if stype == 'action':
                    # Action button (centered)
                    c.rounded_rect(cx, y_pos, cw, ch, CARD_HOVER if sel else CARD, radius=6)
                    c.rounded_rect(cx, y_pos, cw, ch, YELLOW if sel else BORDER, radius=6, thickness=2 if sel else 1)
                    tw2, _ = c.text_size(label, size=13)
                    c.text(cx + (cw - tw2) // 2, y_pos + 13, label, YELLOW if sel else DIM, size=13)
                    if sel:
                        c.text(cx + (cw - tw2) // 2 - 30, y_pos + 14, "ENTER", MUTED, size=9)
                    # Flash indicator
                    if skey == '_refresh_cameras' and cam_refresh_flash and _time.time() - cam_refresh_flash < 1.5:
                        n_cams = len(detect_cameras())
                        ft = f"{n_cams} found"
                        fw2, _ = c.text_size(ft, size=11)
                        c.text(cx + cw - fw2 - 16, y_pos + 14, ft, GREEN, size=11, bold=True)
                else:
                    # Regular setting row
                    val = cfg.get(skey, DEFAULT_CREATOR_CONFIG.get(skey))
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

        # Reset button
        ry = y_pos + 10
        rsel = selected_idx == len(selectable)
        if viewport_top - ch < ry < viewport_bot:
            c.rounded_rect(cx, ry, cw, ch, CARD_HOVER if rsel else CARD, radius=6)
            c.rounded_rect(cx, ry, cw, ch, RED if rsel else BORDER, radius=6, thickness=2 if rsel else 1)
            rt = "Reset ALL to Default"
            rw2, _ = c.text_size(rt, size=14)
            c.text(cx + (cw - rw2) // 2, ry + 16, rt, RED if rsel else DIM, size=14)

        # Scroll indicators
        if scroll_offset > 0:
            c.text(cx + cw // 2 - 8, viewport_top + 2, "\u25b2", ACCENT, size=12)
        if th > viewport_h and scroll_offset < th - viewport_h - 5:
            c.text(cx + cw // 2 - 8, viewport_bot - 16, "\u25bc", ACCENT, size=12)

        # Mask header area
        c.rect(0, 0, W, viewport_top, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)
        c.text(0, 6, "  CREATOR SETTINGS", ACCENT, size=16, bold=True)

        # Bottom bar
        c.rect(0, H - 32, W, 32, PANEL)
        c.gradient_h(0, H - 32, W, 1, ACCENT, GREEN)

        if saved_flash and _time.time() - saved_flash < 1.5:
            c.text(W // 2 - 20, H - 54, "\u2713 Saved!", GREEN, size=14, bold=True)

        dirty = any(cfg.get(k) != original.get(k) for k, _, _, st in settings if st not in ('section', 'action')) or cam_idx != original_cam
        if dirty:
            hint = "\u25c0\u25b6: Change  |  S: Save  |  ESC: Discard  |  \u2022 = unsaved"
        else:
            hint = "\u25c0\u25b6: Change  |  S: Save  |  ESC: Back"
        hw, _ = c.text_size(hint, size=12)
        c.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow(WIN, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:  # ESC
            if dirty:
                pass  # reuse window
                if show_confirm("Unsaved Changes",
                                "Discard changes? Press S to save first."):
                    cfg.update(original)
                    return original_cam
                else:
                    W, H = make_fullscreen(WIN)
                    continue
            else:
                pass  # reuse window
                return cam_idx
        elif key in (82, 0):  # UP
            selected_idx = (selected_idx - 1) % total_selectable
        elif key in (84, 1):  # DOWN
            selected_idx = (selected_idx + 1) % total_selectable
        elif key in (81, 2):  # LEFT
            if selected_idx < len(selectable):
                real_idx = selectable[selected_idx]
                _adjust_creator(cfg, settings, real_idx, -1, cam_indices, cam_idx)
                if settings[real_idx][0] == 'camera_index':
                    cam_idx = cfg['camera_index']
        elif key in (83, 3):  # RIGHT
            if selected_idx < len(selectable):
                real_idx = selectable[selected_idx]
                _adjust_creator(cfg, settings, real_idx, +1, cam_indices, cam_idx)
                if settings[real_idx][0] == 'camera_index':
                    cam_idx = cfg['camera_index']
        elif key == 115:  # 's' save
            cfg['camera_index'] = cam_idx
            save_creator_config(cfg)
            original = dict(cfg)
            original_cam = cam_idx
            saved_flash = _time.time()
        elif key in (13, 10) and selected_idx == len(selectable):
            pass  # reuse window
            if show_confirm("Reset Settings",
                            "Reset ALL collection settings to default?"):
                cfg = dict(DEFAULT_CREATOR_CONFIG)
                save_creator_config(cfg)
                original = dict(cfg)
                cam_idx = cfg.get('camera_index', -1)
                original_cam = cam_idx
            W, H = make_fullscreen(WIN)
        elif key in (13, 10) and selected_idx < len(selectable):
            # Handle action items
            real_idx = selectable[selected_idx]
            s = settings[real_idx]
            if s[3] == 'action' and s[0] == '_refresh_cameras':
                def _refresh():
                    detect_cameras(force=True)
                    nonlocal cam_indices, cam_ready
                    cameras = detect_cameras()
                    cam_indices = [c['index'] for c in cameras] if cameras else []
                    cam_ready = True
                t = threading.Thread(target=_refresh, daemon=True)
                t.start()
                t.join(timeout=10)
                cam_refresh_flash = _time.time()

def _adjust_creator(cfg, settings, selected, direction, cam_indices, cam_idx):
    """Adjust a creator setting value."""
    if selected >= len(settings):
        return
    k, _, _, stype = settings[selected]
    if stype in ('section', 'action'):
        return
    v = cfg.get(k, DEFAULT_CREATOR_CONFIG.get(k))

    if stype == 'cam':
        if not cam_indices:
            return
        if cam_idx in cam_indices:
            ci = cam_indices.index(cam_idx)
            ci = (ci + direction) % len(cam_indices)
        else:
            ci = 0
        cfg[k] = cam_indices[ci]
    elif stype == 'int_rounds':
        cfg[k] = max(1, min(10, v + direction))
    elif stype == 'int_sec':
        cfg[k] = max(3, min(30, v + direction))
    elif stype == 'float_01':
        cfg[k] = max(0.1, min(5.0, round(v + direction * 0.1, 1)))
    elif stype == 'float_001':
        cfg[k] = max(0.02, min(0.5, round(v + direction * 0.01, 2)))
    elif stype == 'int_zone':
        cfg[k] = max(3, min(10, v + direction))
    elif stype == 'bool':
        cfg[k] = not v
    elif stype == 'pct':
        cfg[k] = max(0.05, min(0.50, round(v + direction * 0.05, 2)))
    elif stype == 'int_cv':
        cfg[k] = max(2, min(10, v + direction))


# ==============================================================================
# Main
# ==============================================================================
def _run_creator_loop(cam_idx):
    """Shared main loop — used by both main() and run_with_camera()."""
    while True:
        choice = show_main_menu(cam_idx)
        if choice == -1:
            break
        elif choice == 1:
            # Collect Data — select existing user or create new
            pass  # reuse window
            users_data = load_users()
            existing = users_data.get('users', [])
            name, is_new = _show_user_select(existing)
            if not name:
                continue

            cfg = load_creator_config()
            print(f"  Starting collection for: {name}")
            rounds = cfg.get('rounds', 3)
            spv = cfg.get('sec_per_visit', 8)
            total_visits = rounds * len(POSITIONS)
            print(f"  {rounds} rounds × {len(POSITIONS)} positions × {spv}s = {total_visits * spv}s total")
            result = collect_data(cam_idx, name, cfg)

            if result is None:
                print("  Collection cancelled or failed.")
                continue

            csv_path, sample_count, per_pos, fname = result
            print(f"  Collected: {sample_count} samples")

            # Evaluate quality of this session only
            print("  Evaluating quality...")
            report = _run_with_spinner(
                "Evaluating data quality...", f"{sample_count} samples collected",
                evaluate_user_data, csv_path)
            decision = show_quality_report(report, name)

            if decision == 'cancel':
                # Delete the session file
                if os.path.exists(csv_path):
                    os.remove(csv_path)
                # Remove user dir if empty (new user with no prior sessions)
                user_dir = _get_user_dir(name)
                if os.path.isdir(user_dir) and not os.listdir(user_dir):
                    os.rmdir(user_dir)
                print("  Cancelled, session data deleted.")
                continue

            # Build session entry
            session_entry = {
                'file': fname,
                'samples': report['samples'],
                'per_position': report['per_position'],
                'consistency': report['consistency'],
                'outlier_pct': report['outlier_pct'],
                'outlier_count': report['outlier_count'],
                'collected_at': datetime.now().isoformat(),
                'accepted': decision == 'accept',
            }

            # Save to users.json
            users_data = load_users()
            if is_new:
                users_data['users'].append({
                    'name': name,
                    'sessions': [session_entry],
                    'accepted': decision == 'accept',
                })
            else:
                # Append session to existing user
                for u in users_data['users']:
                    if u['name'] == name:
                        u['sessions'].append(session_entry)
                        u['accepted'] = any(
                            s.get('accepted', False) for s in u['sessions']
                        )
                        break
                else:
                    # User not found (shouldn't happen), create as new
                    users_data['users'].append({
                        'name': name,
                        'sessions': [session_entry],
                        'accepted': decision == 'accept',
                    })

            save_users(users_data)
            n_sess = sum(1 for u in users_data['users'] if u['name'] == name
                         for _ in u.get('sessions', []))
            print(f"  {name}: Session {n_sess} {'ACCEPTED' if decision == 'accept' else 'REJECTED'} "
                  f"({report['consistency']:.0%} consistency)")

        elif choice == 2:
            show_users_screen()
        elif choice == 3:
            show_create_model_screen()
        elif choice == 4:
            cam_idx = show_creator_settings(cam_idx)

    print("\n  Goodbye!")


def run_with_camera(cam_idx):
    """Entry point when called directly from app.py (no subprocess)."""
    _migrate_to_sessions()
    if cam_idx < 0:
        cam_idx = choose_camera()
        if cam_idx < 0:
            print("  No cameras found!")
            return
    else:
        print(f"  Using Camera {cam_idx} (from app)")
    _run_creator_loop(cam_idx)
    pass  # reuse window


def main():
    print("\n" + "=" * 50)
    print("  Default Model Creator")
    print("=" * 50)

    # Auto-migrate old format if needed
    _migrate_to_sessions()

    # Accept camera index from parent process to skip re-detection
    cam_idx = -1
    if '--cam-idx' in sys.argv:
        try:
            ci = int(sys.argv[sys.argv.index('--cam-idx') + 1])
            if ci >= 0:
                cam_idx = ci
                print(f"  Using Camera {cam_idx} (from app)")
        except (ValueError, IndexError):
            pass

    if cam_idx < 0:
        cam_idx = choose_camera()
        if cam_idx < 0:
            sys.exit(1)

    _run_creator_loop(cam_idx)


if __name__ == '__main__':
    main()

