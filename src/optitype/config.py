"""
Typed Configuration Management — OptiType v8.0
==============================================
Handles persistent settings with validation, clamping, and legacy key cleanup.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from optitype.paths import get_config_path, get_creator_config_path

VALID_LAYOUTS = ("en_frequency", "en_alpha", "tr_frequency")
VALID_THEMES = ("dark", "light")
VALID_MODELS = ("MLP", "SVM", "KNN", "RandomForest", "GradientBoosting")


@dataclass
class AppConfig:
    # Camera
    camera_index: int = -1

    # Model & Gaze Tracking
    model_key: str = "MLP"
    confidence_threshold: float = 0.40
    smooth_window: int = 7
    enable_blink_filter: bool = True
    blink_ear_threshold: float = 0.14
    enable_head_pose: bool = True

    # Typing & Dwell
    dwell_time: float = 1.4
    cooldown: float = 0.9
    keyboard_layout: str = "en_frequency"
    enable_word_prediction: bool = True
    enable_os_typing: bool = False
    auto_copy_clipboard: bool = True

    # Interface & Overlay
    theme: str = "dark"
    gaze_nav_enabled: bool = True
    show_onboarding_guide: bool = True
    overlay_opacity: float = 0.84
    show_camera_hud: bool = True

    # Improve Accuracy (Calibration)
    ia_rounds: int = 3
    ia_sec_per_visit: int = 6
    ia_countdown: float = 2.0
    ia_move_interval: float = 0.5
    ia_sample_interval: float = 0.10
    ia_zone_size: int = 6
    ia_randomize_order: bool = True
    ia_show_symbols: bool = True
    quick_cal_sec_per_zone: float = 2.0

    def clamp(self) -> "AppConfig":
        """Ensure all numeric and enum settings are within safe bounds."""
        self.camera_index = int(self.camera_index)
        if self.model_key not in VALID_MODELS:
            self.model_key = "MLP"
        self.confidence_threshold = round(max(0.10, min(0.95, float(self.confidence_threshold))), 2)
        self.smooth_window = max(3, min(15, int(self.smooth_window)))
        self.enable_blink_filter = bool(self.enable_blink_filter)
        self.blink_ear_threshold = round(max(0.05, min(0.30, float(self.blink_ear_threshold))), 3)
        self.enable_head_pose = bool(self.enable_head_pose)

        self.dwell_time = round(max(0.4, min(5.0, float(self.dwell_time))), 1)
        self.cooldown = round(max(0.2, min(3.0, float(self.cooldown))), 1)
        if self.keyboard_layout not in VALID_LAYOUTS:
            self.keyboard_layout = "en_frequency"
        self.enable_word_prediction = bool(self.enable_word_prediction)
        self.enable_os_typing = bool(self.enable_os_typing)
        self.auto_copy_clipboard = bool(self.auto_copy_clipboard)

        if self.theme not in VALID_THEMES:
            self.theme = "dark"
        self.gaze_nav_enabled = bool(self.gaze_nav_enabled)
        self.show_onboarding_guide = bool(self.show_onboarding_guide)
        self.overlay_opacity = round(max(0.35, min(0.98, float(self.overlay_opacity))), 2)
        self.show_camera_hud = bool(self.show_camera_hud)

        self.ia_rounds = max(1, min(10, int(self.ia_rounds)))
        self.ia_sec_per_visit = max(3, min(30, int(self.ia_sec_per_visit)))
        self.ia_countdown = round(max(0.5, min(5.0, float(self.ia_countdown))), 1)
        self.ia_move_interval = round(max(0.2, min(3.0, float(self.ia_move_interval))), 1)
        self.ia_sample_interval = round(max(0.03, min(0.50, float(self.ia_sample_interval))), 2)
        self.ia_zone_size = max(3, min(10, int(self.ia_zone_size)))
        self.ia_randomize_order = bool(self.ia_randomize_order)
        self.ia_show_symbols = bool(self.ia_show_symbols)
        self.quick_cal_sec_per_zone = round(
            max(1.0, min(5.0, float(self.quick_cal_sec_per_zone))), 1
        )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return cls(**filtered).clamp()


def load_config(path: Path | None = None) -> AppConfig:
    cfg_path = path or get_config_path()
    if cfg_path.exists():
        try:
            with cfg_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                return AppConfig.from_dict(raw)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return AppConfig()


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    cfg.clamp()
    cfg_path = path or get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    tmp_path.replace(cfg_path)
    return cfg_path


@dataclass
class CreatorConfig:
    rounds: int = 3
    sec_per_visit: int = 8
    countdown: float = 2.0
    move_interval: float = 0.5
    min_sample_interval: float = 0.10
    zone_size: int = 6
    randomize_order: bool = True
    show_symbols: bool = True
    test_split: float = 0.20
    cv_folds: int = 5

    def clamp(self) -> "CreatorConfig":
        self.rounds = max(1, min(10, int(self.rounds)))
        self.sec_per_visit = max(3, min(30, int(self.sec_per_visit)))
        self.countdown = round(max(0.5, min(5.0, float(self.countdown))), 1)
        self.move_interval = round(max(0.2, min(3.0, float(self.move_interval))), 1)
        self.min_sample_interval = round(max(0.03, min(0.50, float(self.min_sample_interval))), 2)
        self.zone_size = max(3, min(10, int(self.zone_size)))
        self.randomize_order = bool(self.randomize_order)
        self.show_symbols = bool(self.show_symbols)
        self.test_split = round(max(0.10, min(0.40, float(self.test_split))), 2)
        self.cv_folds = max(2, min(10, int(self.cv_folds)))
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CreatorConfig":
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return cls(**filtered).clamp()


def load_creator_config(path: Path | None = None) -> CreatorConfig:
    cfg_path = path or get_creator_config_path()
    if cfg_path.exists():
        try:
            with cfg_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                return CreatorConfig.from_dict(raw)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return CreatorConfig()


def save_creator_config(cfg: CreatorConfig, path: Path | None = None) -> Path:
    cfg.clamp()
    cfg_path = path or get_creator_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    tmp_path.replace(cfg_path)
    return cfg_path
