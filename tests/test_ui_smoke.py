"""Headless PySide6 smoke tests verifying MainWindow, OverlayWindow, and all 8 views."""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from optitype.core.camera import FramePacket
from optitype.ui.main_window import MainWindow


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_all_views_and_overlay(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTITYPE_DATA_DIR", str(tmp_path))
    app = _get_app()

    win = MainWindow(start_camera=False)
    win.show()
    app.processEvents()

    # Visit all 9 views without error
    for page in ("home", "typing", "calibration", "gaze_settings", "history", "insights", "creator", "settings", "about"):
        win.navigate(page)
        app.processEvents()

    # Theme toggle dark <-> light
    win.apply_theme("light")
    app.processEvents()
    win.apply_theme("dark")
    app.processEvents()

    # Test typing via click/gaze zone selection
    win.navigate("typing")
    win.typing_view.handle_zone_selection("TM")  # Group E T A O I
    win.typing_view.handle_zone_selection("TL")  # Letter 'e'
    assert win.engine.typed_text == "e"

    # Hands-free Rest Mode toggle & wake
    win.typing_view.set_resting(True)
    app.processEvents()
    assert win.gaze.rest_mode is True
    win.typing_view.set_resting(False)
    app.processEvents()
    assert win.gaze.rest_mode is False

    # Hands-free gaze navigation back Home from Typing via BR -> MORE -> CONTROLS -> HOME
    for z in ("BR", "BM", "BM", "TL"):
        win.typing_view.handle_zone_selection(z)
    app.processEvents()
    assert win._active_page == "home"

    # Hands-free round-trip: Home -> Quick Settings (BR) -> change layout & return Home (BR)
    win.home_view.trigger_zone("BR")
    app.processEvents()
    assert win._active_page == "gaze_settings"
    prev_layout = win.config.keyboard_layout
    win.gaze_settings_view.trigger_zone("TL")  # cycle layout by gaze
    assert win.config.keyboard_layout != prev_layout
    win.gaze_settings_view.trigger_zone("BR")  # return Home by gaze
    app.processEvents()
    assert win._active_page == "home"

    # Hands-free round-trip: Home -> Insights (BM) -> return Home (BR)
    win.home_view.trigger_zone("BM")
    app.processEvents()
    assert win._active_page == "insights"
    win.insights_view.trigger_zone("BR")
    app.processEvents()
    assert win._active_page == "home"

    win.navigate("typing")

    # Synthetic camera packet flows smoothly without exception
    pkt = FramePacket(
        timestamp=time.time(),
        fps=30.0,
        face_detected=True,
        is_blinking=False,
        features={
            "left_pupil_x": 0.5,
            "right_pupil_x": 0.5,
            "left_vert_ratio": 0.3,
            "right_vert_ratio": 0.3,
            "left_ear": 0.25,
            "right_ear": 0.25,
            "left_iris_y_rel": -0.06,
            "right_iris_y_rel": -0.06,
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
        },
        face_rgb=None,
        left_eye_rgb=None,
        right_eye_rgb=None,
    )
    win._on_frame_ready(pkt)
    app.processEvents()

    # Global header Eye Tracking toggle (pause for mouse control -> header moves to top, then resume -> middle)
    win.navigate("typing")
    app.processEvents()
    assert win._top_header_host.isVisible() is False
    assert win.typing_view._middle_docked is True

    win.btn_eye_toggle.click()
    app.processEvents()
    assert win.gaze.paused is True
    assert win._top_header_host.isVisible() is True
    assert win.typing_view._middle_docked is False

    win.btn_eye_toggle.click()
    app.processEvents()
    assert win.gaze.paused is False
    assert win._top_header_host.isVisible() is False
    assert win.typing_view._middle_docked is True

    # Navigating to Insights moves header back to top
    win.navigate("insights")
    app.processEvents()
    assert win._top_header_host.isVisible() is True
    win.navigate("typing")
    app.processEvents()

    # 5-second eyes-closed gesture: Eyes On -> Eyes Off (Mouse Mode), open eyes, then 5s again -> Eyes On!
    ts = 1000.0
    assert win._eye_tracking_enabled is True
    for step in range(55):  # 5.5s at 0.1s increments
        ts += 0.1
        closed_pkt = FramePacket(
            timestamp=ts, fps=30.0, face_detected=True, is_blinking=True,
            features=None, face_rgb=None, left_eye_rgb=None, right_eye_rgb=None,
        )
        win._on_frame_ready(closed_pkt)
    app.processEvents()
    assert win._eye_tracking_enabled is False
    assert win._top_header_host.isVisible() is True

    # Open eyes for 0.5s to unlatch
    for _ in range(5):
        ts += 0.1
        open_pkt = FramePacket(
            timestamp=ts, fps=30.0, face_detected=True, is_blinking=False,
            features=None, face_rgb=None, left_eye_rgb=None, right_eye_rgb=None,
        )
        win._on_frame_ready(open_pkt)

    # Close eyes another 5s -> resumes Eye Mode (header back in middle!)
    for _ in range(55):
        ts += 0.1
        closed_pkt = FramePacket(
            timestamp=ts, fps=30.0, face_detected=True, is_blinking=True,
            features=None, face_rgb=None, left_eye_rgb=None, right_eye_rgb=None,
        )
        win._on_frame_ready(closed_pkt)
    app.processEvents()
    assert win._eye_tracking_enabled is True
    assert win._top_header_host.isVisible() is False

    # Open & close transparent desktop overlay
    win.launch_overlay()
    app.processEvents()
    assert win.overlay.isVisible()
    win.overlay._close_overlay()
    app.processEvents()

    win.close()
    app.processEvents()


def test_startup_intro_onboarding_and_countdown(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTITYPE_DATA_DIR", str(tmp_path))
    app = _get_app()

    win = MainWindow(start_camera=False, play_intro=True)
    win.show()
    app.processEvents()
    assert win._intro_active is True
    assert win._intro_overlay is not None

    # Stage 1: Brand intro -> transitions to 4-page Onboarding Guide
    win._intro_overlay.set_elapsed_for_preview(1.8)
    app.processEvents()
    win._intro_overlay.skip()
    app.processEvents()
    assert win._onboarding_overlay is not None

    # Walk all 4 onboarding pages + check "Do not show again"
    for p in range(4):
        win._onboarding_overlay.set_page_for_preview(p)
        app.processEvents()
    win._onboarding_overlay.chk_dont_show.setChecked(True)
    win._onboarding_overlay._finish()
    app.processEvents()
    assert win.config.show_onboarding_guide is False

    # Stage 3: 5 -> 0 Countdown & "Start Typing"
    assert win._intro_overlay is not None
    for sec in (0.5, 5.2, 6.5):
        win._intro_overlay.set_elapsed_for_preview(sec)
        app.processEvents()
    win._intro_overlay.skip()
    app.processEvents()
    assert win._intro_active is False

    win.close()
    app.processEvents()


def test_desktop_overlay_tracks_eyes_from_home_and_when_paused(tmp_path, monkeypatch):
    """
    Regression test for Desktop Overlay eye detection:
    Opening Overlay from Home (even after pausing Eyes Off) must route live
    camera packets to GazeController & DesktopOverlayWindow instead of returning
    early on _active_page == 'home'.
    """
    monkeypatch.setenv("OPTITYPE_DATA_DIR", str(tmp_path))
    app = _get_app()

    win = MainWindow(start_camera=False)
    win.show()
    app.processEvents()

    # Start on Home and simulate user pausing eyes with Mouse Mode before clicking Overlay
    win.navigate("home")
    win.btn_eye_toggle.click()
    app.processEvents()
    assert win._active_page == "home"
    assert win._eye_tracking_enabled is False

    # Enter Desktop Overlay directly from Home (TM)
    win.home_view.trigger_zone("TM")
    app.processEvents()
    assert win.overlay.isVisible() is True
    assert win._eye_tracking_enabled is True
    assert win.gaze.paused is False

    # Stub gaze classifier so we can deterministically verify live frame routing & dwell selection
    monkeypatch.setattr(win.gaze, "_predict", lambda _feat: ("TM", 0.96))
    win.config.dwell_time = 0.25
    win.config.cooldown = 0.0
    win.gaze.apply_config(win.config)

    # First packet should update overlay live status & highlight TM card
    dummy_features = {"left_pupil_x": 0.5}
    ts = 2000.0
    for _ in range(4):
        ts += 0.03
        pkt = FramePacket(
            timestamp=ts,
            fps=30.0,
            face_detected=True,
            is_blinking=False,
            features=dummy_features,
            face_rgb=None,
            left_eye_rgb=None,
            right_eye_rgb=None,
        )
        win._on_frame_ready(pkt)
    app.processEvents()

    assert "TM 96%" in win.overlay.gaze_lbl.text()
    assert win.overlay._zones["TM"]._hovered is True

    # Simulate sustained dwell on TM -> selects Group 1 (E T A O I) inside Desktop Overlay!
    win.gaze._last_frame_time = time.perf_counter() - 0.15
    for _ in range(3):
        win.gaze._last_frame_time = time.perf_counter() - 0.12
        ts += 0.12
        pkt = FramePacket(
            timestamp=ts,
            fps=30.0,
            face_detected=True,
            is_blinking=False,
            features=dummy_features,
            face_rgb=None,
            left_eye_rgb=None,
            right_eye_rgb=None,
        )
        win._on_frame_ready(pkt)
    app.processEvents()
    assert win.engine.mode == "CHAR"  # Entered E T A O I group via live gaze in Desktop Overlay!
    assert win.engine.selected_group == "TM"

    # 5-second eyes-closed pause inside Desktop Overlay toggles Rest Mode on & off
    assert win.overlay._resting is False
    for _ in range(55):
        ts += 0.1
        closed_pkt = FramePacket(
            timestamp=ts,
            fps=30.0,
            face_detected=True,
            is_blinking=True,
            features=None,
            face_rgb=None,
            left_eye_rgb=None,
            right_eye_rgb=None,
        )
        win._on_frame_ready(closed_pkt)
    app.processEvents()
    assert win.overlay._resting is True
    assert "RESTING" in win.overlay.gaze_lbl.text()

    # Open eyes briefly, then close 5s again -> resumes overlay!
    for _ in range(5):
        ts += 0.1
        win._on_frame_ready(
            FramePacket(
                timestamp=ts, fps=30.0, face_detected=True, is_blinking=False,
                features=None, face_rgb=None, left_eye_rgb=None, right_eye_rgb=None,
            )
        )
    for _ in range(55):
        ts += 0.1
        win._on_frame_ready(
            FramePacket(
                timestamp=ts, fps=30.0, face_detected=True, is_blinking=True,
                features=None, face_rgb=None, left_eye_rgb=None, right_eye_rgb=None,
            )
        )
    app.processEvents()
    assert win.overlay._resting is False

    # Close Overlay -> restores MainWindow cleanly
    win.overlay._close_overlay()
    app.processEvents()
    assert win.overlay.isVisible() is False
    assert win.isVisible() is True

    win.close()
    app.processEvents()
