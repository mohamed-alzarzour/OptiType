"""Unit tests for core features, keyboard layouts, word prediction, config, and paths."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np

from optitype.config import AppConfig, CreatorConfig, load_config, save_config
from optitype.core.features import (
    ALL_FEATURE_NAMES,
    BASE_FEATURE_NAMES,
    FeatureExtractor,
)
from optitype.core.keyboard_layout import ZONE_ORDER, TypingEngine
from optitype.core.keystroke_injector import KeystrokeInjector
from optitype.core.predictor import WordPredictor
from optitype.paths import ensure_user_dirs


def _make_fake_landmarks(ear_gap: float = 0.03, iris_shift_x: float = 0.0) -> SimpleNamespace:
    """Create a 478-point synthetic MediaPipe face landmark object."""
    pts = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    # Left eye corners (inner=133, outer=33)
    pts[33] = SimpleNamespace(x=0.35, y=0.45, z=0.0)
    pts[133] = SimpleNamespace(x=0.45, y=0.45, z=0.0)
    # Right eye corners (inner=362, outer=263)
    pts[362] = SimpleNamespace(x=0.55, y=0.45, z=0.0)
    pts[263] = SimpleNamespace(x=0.65, y=0.45, z=0.0)

    for idx in FeatureExtractor.L_UPPER_LID:
        pts[idx] = SimpleNamespace(x=0.40, y=0.45 - ear_gap / 2, z=0.0)
    for idx in FeatureExtractor.L_LOWER_LID:
        pts[idx] = SimpleNamespace(x=0.40, y=0.45 + ear_gap / 2, z=0.0)
    for idx in FeatureExtractor.R_UPPER_LID:
        pts[idx] = SimpleNamespace(x=0.60, y=0.45 - ear_gap / 2, z=0.0)
    for idx in FeatureExtractor.R_LOWER_LID:
        pts[idx] = SimpleNamespace(x=0.60, y=0.45 + ear_gap / 2, z=0.0)

    for idx in FeatureExtractor.L_IRIS:
        pts[idx] = SimpleNamespace(x=0.40 + iris_shift_x, y=0.445, z=0.0)
    for idx in FeatureExtractor.R_IRIS:
        pts[idx] = SimpleNamespace(x=0.60 + iris_shift_x, y=0.445, z=0.0)

    # Head-pose anchors
    pts[FeatureExtractor.NOSE_TIP] = SimpleNamespace(x=0.50, y=0.55, z=0.0)
    pts[FeatureExtractor.FOREHEAD] = SimpleNamespace(x=0.50, y=0.25, z=0.0)
    pts[FeatureExtractor.CHIN] = SimpleNamespace(x=0.50, y=0.80, z=0.0)
    pts[FeatureExtractor.LEFT_CHEEK] = SimpleNamespace(x=0.25, y=0.55, z=0.0)
    pts[FeatureExtractor.RIGHT_CHEEK] = SimpleNamespace(x=0.75, y=0.55, z=0.0)
    return SimpleNamespace(landmark=pts)


def test_feature_extractor_extracts_11_features_and_blink():
    ext = FeatureExtractor()
    lm_open = _make_fake_landmarks(ear_gap=0.035, iris_shift_x=0.02)
    feat = ext.extract(lm_open, h=480, w=640)
    assert feat is not None
    assert set(feat.keys()) == set(ALL_FEATURE_NAMES)
    assert 0.5 < feat["left_pupil_x"] <= 1.0
    assert not ext.is_blinking(feat, ear_threshold=0.14)

    # Closed eye (blink)
    lm_closed = _make_fake_landmarks(ear_gap=0.004)
    feat_closed = ext.extract(lm_closed, h=480, w=640)
    assert feat_closed is not None
    assert ext.is_blinking(feat_closed, ear_threshold=0.14)

    # Transform matrix head pose
    angle = math.radians(15)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = math.cos(angle)
    mat[0, 1] = -math.sin(angle)
    mat[1, 0] = math.sin(angle)
    mat[1, 1] = math.cos(angle)
    feat_mat = ext.extract(lm_open, h=480, w=640, transform_matrix=mat)
    assert feat_mat is not None
    assert abs(feat_mat["head_roll"]) > 0.2

    # Invalid landmark count
    assert ext.extract(SimpleNamespace(landmark=[]), h=480, w=640) is None
    assert len(BASE_FEATURE_NAMES) == 8


def test_typing_engine_en_tr_shift_numbers_and_undo():
    eng = TypingEngine("en_frequency")
    assert set(eng.get_zone_displays().keys()) == set(ZONE_ORDER)

    # Toggle Shift via BR -> BL (SHIFT)
    eng.select_zone("BR")
    eng.select_zone("BL")
    assert eng.uppercase is True

    # Type 'E' (TM -> TL) — should be uppercase then auto-reset Shift
    eng.select_zone("TM")
    ev = eng.select_zone("TL")
    assert ev.kind == "char" and ev.value == "E"
    assert eng.typed_text == "E"
    assert eng.uppercase is False

    # Type 't' (TM -> TM)
    eng.select_zone("TM")
    eng.select_zone("TM")
    assert eng.typed_text == "Et"

    # Enter MORE -> TL (0-4) -> TM ('1')
    eng.select_zone("BR")
    eng.select_zone("BM")  # MORE
    assert eng.mode == "MORE"
    eng.select_zone("TL")  # 0-4
    eng.select_zone("TM")  # '1'
    assert eng.typed_text == "Et1"

    # Undo
    eng.undo()
    assert eng.typed_text == "Et"

    # Backspace
    eng.backspace()
    assert eng.typed_text == "E"

    # Turkish layout dotted/dotless i handling
    eng_tr = TypingEngine("tr_frequency")
    eng_tr.uppercase = True
    eng_tr.select_zone("TM")  # a, e, i, n, r
    ev_i = eng_tr.select_zone("TR")  # 'i' -> 'İ'
    assert ev_i.value == "İ"

    eng_tr.uppercase = True
    eng_tr.select_zone("TL")  # l, ı, d, k, m
    ev_dotless = eng_tr.select_zone("TM")  # 'ı' -> 'I'
    assert ev_dotless.value == "I"

    # Faster hands-free app controls: BR -> MORE -> CONTROLS -> TL (HOME) / TM (REST)
    eng.reset_navigation()
    eng.select_zone("BR")
    eng.select_zone("BM")  # MORE
    eng.select_zone("BM")  # CONTROLS
    ev_home = eng.select_zone("TL")  # HOME
    assert ev_home.kind == "app" and ev_home.value == "HOME"

    eng.select_zone("BR")
    eng.select_zone("BM")  # MORE
    eng.select_zone("BM")  # CONTROLS
    ev_rest = eng.select_zone("TM")  # REST
    assert ev_rest.kind == "app" and ev_rest.value == "REST"


def test_word_predictor_en_tr_and_learning():
    pred_en = WordPredictor("en")
    assert len(pred_en.suggest("")) == 5
    sugs = pred_en.suggest("hel")
    assert "hello" in sugs or "help" in sugs

    new_text, delta = pred_en.apply_suggestion("hel", "hello")
    assert new_text == "hello "
    assert delta == "lo "

    # Learn custom word
    pred_en.learn_word("karabuk")
    assert "karabuk" in pred_en.suggest("kara")

    # Turkish predictions
    pred_tr = WordPredictor("tr")
    tr_sugs = pred_tr.suggest("merh")
    assert "merhaba" in tr_sugs


def test_config_clamping_and_legacy_cleanup(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({
            "camera_index": 0,
            "dwell_time": 99.0,
            "smooth_window": 1,
            "keyboard_layout": "invalid_layout",
            "typing_layout": "alphabetical",  # dead v7 key
            "mouse_step_size": 50,            # dead v7 key
        }),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.dwell_time == 5.0
    assert cfg.smooth_window == 3
    assert cfg.keyboard_layout == "en_frequency"

    save_config(cfg, cfg_path)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "typing_layout" not in raw
    assert "mouse_step_size" not in raw


def test_paths_ensure_user_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTITYPE_DATA_DIR", str(tmp_path / "isolated_data"))
    root = ensure_user_dirs()
    assert (root / "models").is_dir()
    assert (root / "data" / "user_sessions").is_dir()
    assert (root / "default_model_creator" / "collected_data").is_dir()


def test_keystroke_injector_initializes():
    inj = KeystrokeInjector()
    assert inj.backend in ("win32_sendinput", "wtype", "ydotool", "xdotool", "clipboard_only")
    assert isinstance(inj.status_label, str)
