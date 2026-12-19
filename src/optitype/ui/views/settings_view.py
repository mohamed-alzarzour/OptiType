"""
Calm, Airy 3-Tab Settings View — OptiType v8.0
==============================================
Replaces dense 2×2 scrolling walls with a spacious, centered glass card
organized into 3 crisp tabs: Gaze & Model · Typing & Overlay · Calibration.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from optitype.config import AppConfig, save_config
from optitype.core.camera import CameraInfo, detect_cameras
from optitype.ml import trainer
from optitype.ui.widgets import AsyncWorker, SegmentedControl, ToggleSwitch


def _slider_row(
    title: str,
    subtitle: str,
    min_v: int,
    max_v: int,
    val: int,
    fmt: Any,
) -> tuple[QWidget, QSlider, QLabel]:
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(4, 6, 4, 6)
    lay.setSpacing(16)

    text_col = QVBoxLayout()
    text_col.setSpacing(2)
    t_lbl = QLabel(title)
    t_lbl.setStyleSheet("font-weight: 700; font-size: 13.5px;")
    s_lbl = QLabel(subtitle)
    s_lbl.setStyleSheet("font-size: 11.5px; color: #7c88a8;")
    text_col.addWidget(t_lbl)
    text_col.addWidget(s_lbl)

    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(min_v, max_v)
    slider.setValue(val)
    slider.setFixedWidth(210)

    val_lbl = QLabel(fmt(val))
    val_lbl.setFixedWidth(64)
    val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    val_lbl.setStyleSheet("font-weight: 800; color: #22d3ee; font-size: 13px;")
    slider.valueChanged.connect(lambda v: val_lbl.setText(fmt(v)))

    lay.addLayout(text_col, 1)
    lay.addWidget(slider)
    lay.addWidget(val_lbl)
    return row, slider, val_lbl


def _toggle_row(title: str, subtitle: str, checked: bool) -> tuple[QWidget, ToggleSwitch]:
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(4, 6, 4, 6)
    lay.setSpacing(16)

    text_col = QVBoxLayout()
    text_col.setSpacing(2)
    t_lbl = QLabel(title)
    t_lbl.setStyleSheet("font-weight: 700; font-size: 13.5px;")
    s_lbl = QLabel(subtitle)
    s_lbl.setStyleSheet("font-size: 11.5px; color: #7c88a8;")
    text_col.addWidget(t_lbl)
    text_col.addWidget(s_lbl)

    sw = ToggleSwitch(checked)
    lay.addLayout(text_col, 1)
    lay.addWidget(sw)
    return row, sw


class SettingsView(QWidget):
    """Spacious, uncluttered 3-tab settings workspace."""

    settings_saved = Signal(object)
    camera_changed = Signal(int)
    model_switched = Signal(str)
    theme_changed = Signal(str)

    def __init__(self, config: AppConfig, parent: Any = None) -> None:
        super().__init__(parent)
        self._config = config
        self._cameras: list[CameraInfo] = []
        self._cam_worker: AsyncWorker | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 10, 16, 10)
        outer.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        container = QWidget()
        container.setMaximumWidth(860)
        container.setMinimumWidth(720)
        root = QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        # Clean Header Row
        hdr = QHBoxLayout()
        t = QLabel("Settings")
        t.setObjectName("PageTitle")
        hdr.addWidget(t)
        hdr.addStretch(1)

        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #41cf6e; font-weight: 700; margin-right: 8px;")
        hdr.addWidget(self.status_lbl)

        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setObjectName("GhostBtn")
        self.btn_reset.clicked.connect(self._reset_defaults)
        self.btn_save = QPushButton("Save && Apply")
        self.btn_save.setObjectName("GradientBtn")
        self.btn_save.clicked.connect(self._save)
        hdr.addWidget(self.btn_reset)
        hdr.addWidget(self.btn_save)
        root.addLayout(hdr)

        # 3 Clean, Spacious Tabs (No scrolling walls!)
        self.tabs = QTabWidget()

        # ── TAB 1: GAZE & MODEL ──
        t1 = QWidget()
        t1_lay = QVBoxLayout(t1)
        t1_lay.setContentsMargins(24, 20, 24, 20)
        t1_lay.setSpacing(12)

        cam_row = QHBoxLayout()
        cam_row.setSpacing(10)
        cam_lbl = QLabel("Webcam")
        cam_lbl.setStyleSheet("font-weight: 700; font-size: 13.5px;")
        self.cam_combo = QComboBox()
        self.btn_cam_refresh = QPushButton("Scan")
        self.btn_cam_refresh.setObjectName("GhostBtn")
        self.btn_cam_refresh.clicked.connect(self.refresh_cameras)
        cam_row.addWidget(cam_lbl)
        cam_row.addWidget(self.cam_combo, 1)
        cam_row.addWidget(self.btn_cam_refresh)
        t1_lay.addLayout(cam_row)

        m_lbl = QLabel("Active Classifier")
        m_lbl.setStyleSheet("font-weight: 700; font-size: 13.5px; margin-top: 4px;")
        t1_lay.addWidget(m_lbl)
        self.model_seg = SegmentedControl()
        t1_lay.addWidget(self.model_seg)

        r_conf, self.sl_conf, _ = _slider_row(
            "Confidence Threshold", "Minimum certainty to register gaze", 10, 95, 40, lambda v: f"{v}%"
        )
        r_smooth, self.sl_smooth, _ = _slider_row(
            "Gaze Smoothing", "Frames buffered to steady gaze", 3, 15, 7, lambda v: f"{v} f"
        )
        r_blink, self.sw_blink = _toggle_row(
            "Blink-Tolerant Dwell", "Pause dwell briefly during natural blinks", True
        )
        r_ear, self.sl_ear, _ = _slider_row(
            "Blink Sensitivity (EAR)", "Lower = stricter closed-eye threshold", 6, 26, 14, lambda v: f"{v/100:.2f}"
        )
        r_pose, self.sw_pose = _toggle_row(
            "3D Head-Pose Features", "Include yaw, pitch & roll when retraining", True
        )
        for w in (r_conf, r_smooth, r_blink, r_ear, r_pose):
            t1_lay.addWidget(w)
        t1_lay.addStretch(1)
        self.tabs.addTab(t1, "Gaze && Model")

        # ── TAB 2: TYPING & OVERLAY ──
        t2 = QWidget()
        t2_lay = QVBoxLayout(t2)
        t2_lay.setContentsMargins(24, 20, 24, 20)
        t2_lay.setSpacing(12)

        l_lbl = QLabel("Keyboard Layout")
        l_lbl.setStyleSheet("font-weight: 700; font-size: 13.5px;")
        t2_lay.addWidget(l_lbl)
        self.layout_seg = SegmentedControl(
            [("EN Frequency", "en_frequency"), ("EN Alpha", "en_alpha"), ("Türkçe", "tr_frequency")]
        )
        t2_lay.addWidget(self.layout_seg)

        r_dwell, self.sl_dwell, _ = _slider_row(
            "Dwell Time", "How long to look at a zone to select", 4, 40, 14, lambda v: f"{v/10:.1f}s"
        )
        r_cool, self.sl_cool, _ = _slider_row(
            "Cooldown", "Brief pause after each selection", 2, 30, 9, lambda v: f"{v/10:.1f}s"
        )
        r_op, self.sl_opacity, _ = _slider_row(
            "Overlay Transparency", "Opacity of the translucent Desktop Overlay", 35, 98, 84, lambda v: f"{v}%"
        )
        r_pred, self.sw_pred = _toggle_row(
            "Word Prediction", "Offline EN & TR word autocomplete", True
        )
        r_os, self.sw_os = _toggle_row(
            "OS-Wide Typing", "Send keystrokes directly to focused apps", False
        )
        r_clip, self.sw_clip = _toggle_row(
            "Auto Copy to Clipboard", "Keep typed text ready to paste", True
        )
        r_gnav, self.sw_gnav = _toggle_row(
            "Hands-Free Gaze Navigation", "Navigate Home & Calibration with eyes only", True
        )
        for w in (r_dwell, r_cool, r_op, r_pred, r_os, r_clip, r_gnav):
            t2_lay.addWidget(w)
        t2_lay.addStretch(1)
        self.tabs.addTab(t2, "Typing && Overlay")

        # ── TAB 3: CALIBRATION & APPEARANCE ──
        t3 = QWidget()
        t3_lay = QVBoxLayout(t3)
        t3_lay.setContentsMargins(24, 20, 24, 20)
        t3_lay.setSpacing(12)

        th_lbl = QLabel("Appearance")
        th_lbl.setStyleSheet("font-weight: 700; font-size: 13.5px;")
        t3_lay.addWidget(th_lbl)
        self.theme_seg = SegmentedControl([("☾ Obsidian Dark", "dark"), ("☀ Daylight", "light")])
        t3_lay.addWidget(self.theme_seg)

        r_hud, self.sw_hud = _toggle_row(
            "Live Eye Lens", "Show miniature circular face-lock lens while typing", True
        )
        r_guide, self.sw_guide = _toggle_row(
            "Show Startup Guide", "Show interactive setup & eye-movement guide after intro", True
        )
        r_rnd, self.sl_rounds, _ = _slider_row(
            "Calibration Rounds", "Full cycles across all 6 screen zones", 1, 10, 3, lambda v: f"{v}x"
        )
        r_sec, self.sl_visit, _ = _slider_row(
            "Seconds per Zone", "Capture duration per zone visit", 3, 20, 6, lambda v: f"{v}s"
        )
        r_cd, self.sl_cd, _ = _slider_row(
            "Prep Countdown", "Pause before capturing each zone", 5, 40, 20, lambda v: f"{v/10:.1f}s"
        )
        r_rand, self.sw_rand = _toggle_row(
            "Randomize Zone Order", "Prevent gaze anticipation bias", True
        )
        r_sym, self.sw_syms = _toggle_row(
            "Focus Symbols Inside Dot", "Helps lock fixation during capture", True
        )
        for w in (r_hud, r_guide, r_rnd, r_sec, r_cd, r_rand, r_sym):
            t3_lay.addWidget(w)
        t3_lay.addStretch(1)
        self.tabs.addTab(t3, "Calibration && Theme")

        root.addWidget(self.tabs, 1)
        outer.addWidget(container, 1)
        self.load_from_config()

    def set_cameras(self, cameras: list[CameraInfo]) -> None:
        self._cameras = list(cameras)
        self.cam_combo.clear()
        if not cameras:
            self.cam_combo.addItem("Auto-detect (No camera found)", -1)
        else:
            for cam in cameras:
                self.cam_combo.addItem(cam.display_name, cam.index)
        idx = self.cam_combo.findData(self._config.camera_index)
        if idx >= 0:
            self.cam_combo.setCurrentIndex(idx)

    def refresh_cameras(self) -> None:
        if self._cam_worker is not None and self._cam_worker.isRunning():
            return
        self.btn_cam_refresh.setEnabled(False)
        self.btn_cam_refresh.setText("...")
        self._cam_worker = AsyncWorker(detect_cameras)
        self._cam_worker.completed.connect(self._on_cameras_detected)
        self._cam_worker.failed.connect(lambda _e: self.btn_cam_refresh.setEnabled(True))
        self._cam_worker.start()

    def _on_cameras_detected(self, cams: Any) -> None:
        self.set_cameras(cams)
        self.btn_cam_refresh.setEnabled(True)
        self.btn_cam_refresh.setText("Scan")
        self.status_lbl.setText(f"Found {len(cams)} camera(s)")

    def refresh_models(self, model_data: dict[str, Any] | None = None) -> None:
        accs: dict[str, float] = {}
        md = model_data or trainer.load_model(auto_rebuild=False)
        if md and isinstance(md.get("all_results"), list):
            for r in md["all_results"]:
                accs[r["key"]] = float(r.get("accuracy", 0.0))

        opts = []
        for key in trainer.MODEL_ORDER:
            short = trainer.MODEL_CONFIGS[key]["short"]
            label = f"{short} {accs[key]:.0%}" if key in accs else short
            opts.append((label, key))
        self.model_seg.set_options(opts, current=self._config.model_key)

    def load_from_config(self) -> None:
        c = self._config
        self.refresh_models()
        self.sl_conf.setValue(int(round(c.confidence_threshold * 100)))
        self.sl_smooth.setValue(c.smooth_window)
        self.sw_blink.setChecked(c.enable_blink_filter)
        self.sl_ear.setValue(int(round(c.blink_ear_threshold * 100)))
        self.sw_pose.setChecked(c.enable_head_pose)

        self.layout_seg.set_value(c.keyboard_layout)
        self.sl_dwell.setValue(int(round(c.dwell_time * 10)))
        self.sl_cool.setValue(int(round(c.cooldown * 10)))
        self.sw_pred.setChecked(c.enable_word_prediction)
        self.sw_os.setChecked(c.enable_os_typing)
        self.sw_clip.setChecked(c.auto_copy_clipboard)

        self.theme_seg.set_value(c.theme)
        self.sw_gnav.setChecked(c.gaze_nav_enabled)
        self.sl_opacity.setValue(int(round(c.overlay_opacity * 100)))
        self.sw_hud.setChecked(c.show_camera_hud)
        self.sw_guide.setChecked(c.show_onboarding_guide)

        self.sl_rounds.setValue(c.ia_rounds)
        self.sl_visit.setValue(c.ia_sec_per_visit)
        self.sl_cd.setValue(int(round(c.ia_countdown * 10)))
        self.sw_rand.setChecked(c.ia_randomize_order)
        self.sw_syms.setChecked(c.ia_show_symbols)

    def _save(self) -> None:
        prev_cam = self._config.camera_index
        prev_model = self._config.model_key
        prev_theme = self._config.theme

        cam_data = self.cam_combo.currentData()
        if cam_data is not None:
            self._config.camera_index = int(cam_data)
        if self.model_seg.value():
            self._config.model_key = str(self.model_seg.value())

        self._config.confidence_threshold = round(self.sl_conf.value() / 100.0, 2)
        self._config.smooth_window = self.sl_smooth.value()
        self._config.enable_blink_filter = self.sw_blink.isChecked()
        self._config.blink_ear_threshold = round(self.sl_ear.value() / 100.0, 2)
        self._config.enable_head_pose = self.sw_pose.isChecked()

        self._config.keyboard_layout = str(self.layout_seg.value() or "en_frequency")
        self._config.dwell_time = round(self.sl_dwell.value() / 10.0, 1)
        self._config.cooldown = round(self.sl_cool.value() / 10.0, 1)
        self._config.enable_word_prediction = self.sw_pred.isChecked()
        self._config.enable_os_typing = self.sw_os.isChecked()
        self._config.auto_copy_clipboard = self.sw_clip.isChecked()

        self._config.theme = str(self.theme_seg.value() or "dark")
        self._config.gaze_nav_enabled = self.sw_gnav.isChecked()
        self._config.overlay_opacity = round(self.sl_opacity.value() / 100.0, 2)
        self._config.show_camera_hud = self.sw_hud.isChecked()
        self._config.show_onboarding_guide = self.sw_guide.isChecked()

        self._config.ia_rounds = self.sl_rounds.value()
        self._config.ia_sec_per_visit = self.sl_visit.value()
        self._config.ia_countdown = round(self.sl_cd.value() / 10.0, 1)
        self._config.ia_randomize_order = self.sw_rand.isChecked()
        self._config.ia_show_symbols = self.sw_syms.isChecked()

        save_config(self._config)
        self.status_lbl.setText("✓ Saved")
        self.settings_saved.emit(self._config)

        if self._config.theme != prev_theme:
            self.theme_changed.emit(self._config.theme)
        if self._config.model_key != prev_model:
            self.model_switched.emit(self._config.model_key)
        if self._config.camera_index != prev_cam and self._config.camera_index >= 0:
            self.camera_changed.emit(self._config.camera_index)

    def _reset_defaults(self) -> None:
        ans = QMessageBox.question(self, "Reset Settings", "Reset all settings to defaults?")
        if ans != QMessageBox.StandardButton.Yes:
            return
        fresh = AppConfig()
        fresh.camera_index = self._config.camera_index
        for k, v in fresh.to_dict().items():
            setattr(self._config, k, v)
        save_config(self._config)
        self.load_from_config()
        self.settings_saved.emit(self._config)
        self.theme_changed.emit(self._config.theme)
        self.status_lbl.setText("Defaults restored")
