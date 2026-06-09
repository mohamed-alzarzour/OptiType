"""
Centralized Path Management — OptiType
=========================================================
All file paths flow through this module.

APP_DIR       → Read-only bundled resources (logo, face_landmarker.task, fonts)
USER_DATA_DIR → Writable user data (models, config, data)

In development mode, both point to the project directory.
When frozen (PyInstaller), APP_DIR is _MEIPASS (temp/read-only)
and USER_DATA_DIR is a persistent folder in the user's home.
"""

import os
import sys
import shutil
import platform


def _get_app_dir():
    """Read-only application resources directory."""
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def _get_user_data_dir():
    """Writable user data directory."""
    if getattr(sys, 'frozen', False):
        if platform.system() == 'Windows':
            base = os.environ.get('APPDATA', os.path.expanduser('~'))
            return os.path.join(base, 'OptiType')
        else:
            return os.path.join(os.path.expanduser('~'), '.optitype')
    # Development mode: same as project directory
    return os.path.dirname(os.path.abspath(__file__))


APP_DIR = _get_app_dir()
USER_DATA_DIR = _get_user_data_dir()


def ensure_user_dirs():
    """
    Create all writable directories and seed default files on first run.
    Safe to call multiple times — only copies files that don't already exist.
    """
    dirs = [
        USER_DATA_DIR,
        os.path.join(USER_DATA_DIR, 'models'),
        os.path.join(USER_DATA_DIR, 'data'),
        os.path.join(USER_DATA_DIR, 'data', 'user_sessions'),
        os.path.join(USER_DATA_DIR, 'default_model_creator'),
        os.path.join(USER_DATA_DIR, 'default_model_creator', 'collected_data'),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        if not os.path.isdir(d):
            print(f"  ⚠ Failed to create: {d}")
    if getattr(sys, 'frozen', False):
        print(f"  Data dir: {USER_DATA_DIR}")

    # When frozen, seed default files from the bundle into user data dir
    if getattr(sys, 'frozen', False):
        _seed_files = [
            ('config.json',              'config.json'),
            ('models/default_model.pkl', 'models/default_model.pkl'),
            ('models/current_model.pkl', 'models/current_model.pkl'),
            ('models/history.json',      'models/history.json'),
            ('data/default_dataset.csv', 'data/default_dataset.csv'),
        ]
        for src_rel, dst_rel in _seed_files:
            src = os.path.join(APP_DIR, src_rel)
            dst = os.path.join(USER_DATA_DIR, dst_rel)
            if not os.path.exists(dst) and os.path.exists(src):
                shutil.copy2(src, dst)
