"""
Centralized Path Management — OptiType v8.0
===========================================
All application and user-data paths resolve through this module.

- APP_DIR       -> Read-only bundled resources (assets, face_landmarker.task)
- USER_DATA_DIR -> Writable user data (models, config, sessions, creator data)

Supports OPTITYPE_DATA_DIR environment override for isolated testing.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path


def get_app_dir() -> Path:
    """Return read-only application resources directory."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS"))
    # src/optitype/paths.py -> eye_typing_app/
    return Path(__file__).resolve().parents[2]


def get_user_data_dir() -> Path:
    """Return writable user data directory."""
    env_override = os.environ.get("OPTITYPE_DATA_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve()

    if getattr(sys, "frozen", False):
        if platform.system() == "Windows":
            base = os.environ.get("APPDATA", str(Path.home()))
            return Path(base) / "OptiType"
        xdg = os.environ.get("XDG_DATA_HOME")
        if xdg:
            return Path(xdg) / "optitype"
        return Path.home() / ".optitype"

    return get_app_dir()


APP_DIR: Path = get_app_dir()
USER_DATA_DIR: Path = get_user_data_dir()


def get_asset_path(*parts: str) -> Path:
    return get_app_dir() / "assets" / Path(*parts)


def get_face_landmarker_path() -> Path:
    return get_app_dir() / "face_landmarker.task"


def get_config_path() -> Path:
    return get_user_data_dir() / "config.json"


def get_data_dir() -> Path:
    return get_user_data_dir() / "data"


def get_default_dataset_path() -> Path:
    return get_data_dir() / "default_dataset.csv"


def get_sessions_dir() -> Path:
    return get_data_dir() / "user_sessions"


def get_model_dir() -> Path:
    return get_user_data_dir() / "models"


def get_history_path() -> Path:
    return get_model_dir() / "history.json"


def get_creator_dir() -> Path:
    return get_user_data_dir() / "default_model_creator"


def get_creator_data_dir() -> Path:
    return get_creator_dir() / "collected_data"


def get_creator_users_path() -> Path:
    return get_creator_dir() / "users.json"


def get_creator_config_path() -> Path:
    return get_creator_dir() / "creator_config.json"


def ensure_user_dirs() -> Path:
    """
    Create all writable directories and seed bundled defaults on first frozen run.
    Safe to call repeatedly — never overwrites existing user data.
    """
    user_dir = get_user_data_dir()
    app_dir = get_app_dir()

    dirs = [
        user_dir,
        get_model_dir(),
        get_data_dir(),
        get_sessions_dir(),
        get_creator_dir(),
        get_creator_data_dir(),
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    # Seed defaults only when running from a frozen PyInstaller bundle
    if getattr(sys, "frozen", False) and user_dir != app_dir:
        seed_files = [
            "config.json",
            "data/default_dataset.csv",
            "models/default_model.pkl",
            "models/current_model.pkl",
            "models/history.json",
            "models/model_SVM.pkl",
            "models/model_RandomForest.pkl",
            "models/model_KNN.pkl",
            "models/model_GradientBoosting.pkl",
            "models/model_MLP.pkl",
            "default_model_creator/creator_config.json",
            "default_model_creator/users.json",
        ]
        for rel in seed_files:
            src = app_dir / rel
            dst = user_dir / rel
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

    return user_dir
