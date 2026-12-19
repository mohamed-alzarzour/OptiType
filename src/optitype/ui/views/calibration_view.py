"""
Gaze-Native Calibration & Improve Accuracy View — OptiType v8.0
===============================================================
Supports three unified flows — 100% hands-free from launch to retraining:
1. Quick Calibration (~12s startup adaptation: 1 round × 2s/zone)
2. Full Improve Accuracy (multi-round outer-edge target + Quality Report + Retrain)
3. Participant Session Recording for Default Model Creator
"""

from __future__ import annotations

import math
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import Qt, QRectF, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from optitype.config import AppConfig
from optitype.core.camera import FramePacket
from optitype.core.features import POSITIONS
from optitype.ml import evaluator, trainer
from optitype.paths import get_sessions_dir
from optitype.ui.widgets import AsyncWorker, GazeZoneCard

FOCUS_SYMBOLS = list("ABCDEFGHJKLMNPQRSTUVWXYZ123456789")


def outer_edge_point(
    x1: int, y1: int, x2: int, y2: int, cx_screen: int, cy_screen: int
) -> tuple[int, int]:
    """Generate target coordinates biased toward the outer screen corners/edges."""
    zw = max(2, x2 - x1)
    zh = max(2, y2 - y1)
    zone_cx, zone_cy = (x1 + x2) // 2, (y1 + y2) // 2
    near_top = zone_cy < cy_screen
    near_left = zone_cx < cx_screen
    near_right = zone_cx > cx_screen

    r = random.random()
    if r < 0.35:
        tx = random.randint(x1, x2)
        ty = random.randint(y1, y1 + max(1, zh // 5)) if near_top else random.randint(y2 - max(1, zh // 5), y2)
    elif r < 0.60:
        ty = random.randint(y1, y2)
        if near_left:
            tx = random.randint(x1, x1 + max(1, zw // 5))
        elif near_right:
            tx = random.randint(x2 - max(1, zw // 5), x2)
        else:
            tx = random.randint(x1, x2)
    elif r < 0.75:
        ty = random.randint(y1, y1 + max(1, zh // 4)) if near_top else random.randint(y2 - max(1, zh // 4), y2)
        if near_left:
            tx = random.randint(x1, x1 + max(1, zw // 4))
        elif near_right:
            tx = random.randint(x2 - max(1, zw // 4), x2)
        else:
            tx = random.randint(x1, x2)
    else:
        tx = random.randint(x1 + zw // 6, x2 - max(1, zw // 6))
        ty = random.randint(y1 + zh // 6, y2 - max(1, zh // 6))
    return tx, ty


class _TargetCanvas(QWidget):
    """Smooth, serene obsidian 60 FPS gaze target canvas."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.zone_pos: str = "TL"
        self.zone_div: int = 6
        self.target_norm: tuple[float, float] = (0.1, 0.1)
        self.symbol: str = "A"
        self.show_symbol: bool = True
        self.collecting: bool = False
        self.paused: bool = False
        self.face_ok: bool = False
        self.title: str = "CALIBRATION"
        self.status_text: str = "Follow the glowing dot with your eyes"
        self.round_text: str = ""
        self.remain_text: str = ""
        self.overall_progress: float = 0.0
        self._phase: float = 0.0

    def compute_zone_rect(self, pos: str) -> tuple[int, int, int, int]:
        w, h = max(300, self.width()), max(200, self.height())
        zw = max(90, w // self.zone_div)
        zh = max(70, h // self.zone_div)
        pad = 16
        mapping = {
            "TL": (pad, pad, pad + zw, pad + zh),
            "TM": (w // 2 - zw // 2, pad, w // 2 + zw // 2, pad + zh),
            "TR": (w - pad - zw, pad, w - pad, pad + zh),
            "BL": (pad, h - pad - zh, pad + zw, h - pad),
            "BM": (w // 2 - zw // 2, h - pad - zh, w // 2 + zw // 2, h - pad),
            "BR": (w - pad - zw, h - pad - zh, w - pad, h - pad),
        }
        return mapping.get(pos, (pad, pad, pad + zw, pad + zh))

    def pick_new_target(self) -> None:
        x1, y1, x2, y2 = self.compute_zone_rect(self.zone_pos)
        w, h = max(1, self.width()), max(1, self.height())
        tx, ty = outer_edge_point(x1 + 20, y1 + 20, x2 - 20, y2 - 20, w // 2, h // 2)
        self.target_norm = (tx / w, ty / h)
        self.symbol = random.choice(FOCUS_SYMBOLS)

    def paintEvent(self, event: Any) -> None:
        self._phase += 0.15
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        p.fillRect(self.rect(), QColor("#05070e"))

        # Subtle zone guide
        x1, y1, x2, y2 = self.compute_zone_rect(self.zone_pos)
        zrect = QRectF(x1, y1, x2 - x1, y2 - y1)
        p.setPen(QPen(QColor("#1e2740"), 1.3))
        p.setBrush(QColor(14, 19, 34, 140))
        p.drawRoundedRect(zrect, 16, 16)

        # Pulsing target
        if not self.paused:
            tx = int(self.target_norm[0] * w)
            ty = int(self.target_norm[1] * h)
            pulse = 18.0 + 4.0 * math.sin(self._phase)
            col = QColor("#41cf6e") if self.collecting else QColor("#facc15")
            ring_col = QColor(col)
            ring_col.setAlpha(95)
            p.setPen(QPen(ring_col, 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(tx - pulse - 11, ty - pulse - 11, (pulse + 11) * 2, (pulse + 11) * 2))

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawEllipse(QRectF(tx - pulse, ty - pulse, pulse * 2, pulse * 2))

            if self.show_symbol:
                f_sym = QFont(self.font())
                f_sym.setPointSize(14)
                f_sym.setBold(True)
                p.setFont(f_sym)
                p.setPen(QColor("#05070e"))
                p.drawText(QRectF(tx - 16, ty - 16, 32, 32), Qt.AlignmentFlag.AlignCenter, self.symbol)
            else:
                p.setBrush(QColor("#ffffff"))
                p.drawEllipse(QRectF(tx - 4, ty - 4, 8, 8))

        # Minimal centered progress whisper
        cx, cy = w // 2, h // 2
        f_t = QFont(self.font())
        f_t.setPointSize(11)
        f_t.setBold(True)
        p.setFont(f_t)
        p.setPen(QColor("#18a0f8"))
        p.drawText(QRectF(cx - 220, cy - 68, 440, 22), Qt.AlignmentFlag.AlignCenter, self.title)

        bar_w = min(360, w - 120)
        bx = cx - bar_w // 2
        by = cy - 38
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#141b2e"))
        p.drawRoundedRect(QRectF(bx, by, bar_w, 6), 3, 3)
        p.setBrush(QColor("#18a0f8"))
        p.drawRoundedRect(QRectF(bx, by, bar_w * max(0.0, min(1.0, self.overall_progress)), 6), 3, 3)

        f_sub = QFont(self.font())
        f_sub.setPointSize(12)
        f_sub.setBold(True)
        p.setFont(f_sub)
        st_col = QColor("#facc15") if self.paused else (QColor("#41cf6e") if self.collecting else QColor("#eef2ff"))
        p.setPen(st_col)
        p.drawText(QRectF(cx - 260, cy - 16, 520, 26), Qt.AlignmentFlag.AlignCenter, self.status_text)

        f_meta = QFont(self.font())
        f_meta.setPointSize(10)
        p.setFont(f_meta)
        face_txt = "● Face locked" if self.face_ok else "● Center your face"
        p.setPen(QColor("#9aa6c4") if self.face_ok else QColor("#f87171"))
        p.drawText(
            QRectF(cx - 260, cy + 16, 520, 22),
            Qt.AlignmentFlag.AlignCenter,
            f"{self.round_text}   ·   {self.remain_text}   ·   {face_txt}",
        )


class CalibrationView(QWidget):
    """Unified, 100% gaze-controllable calibration, evaluation, and retraining view."""

    model_retrained = Signal()
    creator_session_done = Signal(str, str, dict, bool)
    finished_to_home = Signal()

    def __init__(self, config: AppConfig, parent: Any = None) -> None:
        super().__init__(parent)
        self._config = config
        self._worker: AsyncWorker | None = None
        self._is_running = False
        self._paused = False
        self._pause_started = 0.0
        self._paused_total = 0.0

        self._mode = "improve"
        self._participant_name = ""
        self._save_dir: Path | None = None
        self._schedule: list[str] = []
        self._visit_idx = 0
        self._visit_start = 0.0
        self._last_move = 0.0
        self._last_sample = 0.0
        self._sec_per_visit = 6.0
        self._countdown = 2.0
        self._move_interval = 0.5
        self._sample_interval = 0.10
        self._rounds = 3
        self._rows: list[dict[str, Any]] = []
        self._latest_csv: Path | None = None
        self._latest_report: dict[str, Any] | None = None
        self._intro_cards: dict[str, GazeZoneCard] = {}
        self._report_cards: dict[str, GazeZoneCard] = {}

        self._tick = QTimer(self)
        self._tick.setInterval(33)
        self._tick.timeout.connect(self._on_tick)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        self.page_intro = self._build_intro_page()
        self.page_collect = self._build_collect_page()
        self.page_busy = self._build_busy_page()
        self.page_report = self._build_report_page()

        self.stack.addWidget(self.page_intro)
        self.stack.addWidget(self.page_collect)
        self.stack.addWidget(self.page_busy)
        self.stack.addWidget(self.page_report)

    def set_theme(self, theme: str) -> None:
        for c in (*self._intro_cards.values(), *self._report_cards.values()):
            c.set_theme(theme)

    def _build_intro_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(14)

        tip = QLabel("Sit 50–80 cm away  ·  Keep your head steady  ·  Look at a card to start")
        tip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tip.setStyleSheet("font-size: 13px; font-weight: 600; color: #9aa6c4; padding: 6px 0;")
        lay.addWidget(tip)

        # Gaze-aligned top row: TL (Quick), TM (Full), TR (Home)
        row = QHBoxLayout()
        row.setSpacing(16)

        c_quick = GazeZoneCard("TL", theme=self._config.theme)
        c_quick.set_content(title="Quick Calibrate", subtitle="12 seconds · rapid lock", accent="warning")
        c_quick.clicked.connect(lambda _z: self.start_session(mode="quick"))

        c_full = GazeZoneCard("TM", theme=self._config.theme)
        c_full.set_content(title="Full Calibration", subtitle="Multi-round accuracy boost", accent="success")
        c_full.clicked.connect(lambda _z: self.start_session(mode="improve"))

        c_home = GazeZoneCard("TR", theme=self._config.theme)
        c_home.set_content(title="← Home", subtitle="Return to main screen", accent="muted")
        c_home.clicked.connect(lambda _z: self.finished_to_home.emit())

        self._intro_cards = {"TL": c_quick, "TM": c_full, "TR": c_home}
        for c in (c_quick, c_full, c_home):
            row.addWidget(c, 1)
        lay.addLayout(row, 1)

        self.refresh_intro_summary()
        return w

    def _build_collect_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 4, 6, 8)
        lay.setSpacing(6)

        self.canvas = _TargetCanvas()
        lay.addWidget(self.canvas, 1)

        bar = QHBoxLayout()
        bar.setContentsMargins(8, 0, 8, 0)
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setObjectName("GhostBtn")
        self.pause_btn.clicked.connect(self.toggle_pause)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("DangerBtn")
        cancel_btn.clicked.connect(self.cancel_session)
        bar.addWidget(self.pause_btn)
        bar.addStretch(1)
        bar.addWidget(cancel_btn)
        lay.addLayout(bar)
        return w

    def _build_busy_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(12)
        self.busy_title = QLabel("Evaluating Session...")
        self.busy_title.setStyleSheet("font-size: 22px; font-weight: 800; color: #18a0f8;")
        self.busy_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.busy_sub = QLabel("Analyzing separation, tightness, and accuracy impact")
        self.busy_sub.setObjectName("Muted")
        self.busy_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pb = QProgressBar()
        pb.setRange(0, 0)
        pb.setFixedWidth(320)
        lay.addWidget(self.busy_title)
        lay.addWidget(self.busy_sub)
        lay.addWidget(pb, alignment=Qt.AlignmentFlag.AlignCenter)
        return w

    def _build_report_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(16)

        # Clean centered summary card (top half)
        card = QFrame()
        card.setObjectName("GlassCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(28, 20, 28, 20)
        cl.setSpacing(10)

        top_row = QHBoxLayout()
        self.rep_title = QLabel("CALIBRATION REPORT")
        self.rep_title.setStyleSheet("font-size: 16px; font-weight: 800; color: #18a0f8;")
        self.rep_rec = QLabel("")
        self.rep_rec.setStyleSheet("font-size: 14px; font-weight: 800;")
        top_row.addWidget(self.rep_title)
        top_row.addStretch(1)
        top_row.addWidget(self.rep_rec)
        cl.addLayout(top_row)

        self.rep_quality = QLabel("")
        self.rep_quality.setStyleSheet("font-size: 14px; font-weight: 700;")
        self.rep_quality_bar = QProgressBar()
        self.rep_quality_bar.setRange(0, 100)
        self.rep_impact = QLabel("")
        self.rep_impact.setStyleSheet("font-size: 15px; font-weight: 800;")
        self.rep_breakdown = QLabel("")
        self.rep_breakdown.setObjectName("Muted")
        self.rep_reason = QLabel("")
        self.rep_reason.setObjectName("Muted")
        self.rep_reason.setWordWrap(True)

        for widget in (
            self.rep_quality,
            self.rep_quality_bar,
            self.rep_impact,
            self.rep_breakdown,
            self.rep_reason,
        ):
            cl.addWidget(widget)

        # Optional creator-only reject pill
        self.btn_reject = QPushButton("Save as Rejected (Creator)")
        self.btn_reject.setObjectName("GhostBtn")
        self.btn_reject.clicked.connect(self._on_reject_creator)
        self.btn_reject.setVisible(False)
        cl.addWidget(self.btn_reject, alignment=Qt.AlignmentFlag.AlignRight)

        lay.addWidget(card)

        # Gaze-selectable bottom action cards: BL (Keep & Retrain) | BR (Discard & Home)
        act_row = QHBoxLayout()
        act_row.setSpacing(16)

        self.card_keep = GazeZoneCard("BL", theme=self._config.theme)
        self.card_keep.set_content(title="✓ Keep & Retrain", subtitle="Apply calibration to your model", accent="success")
        self.card_keep.clicked.connect(lambda _z: self._on_keep_clicked())

        self.card_discard = GazeZoneCard("BR", theme=self._config.theme)
        self.card_discard.set_content(title="✕ Discard", subtitle="Delete session & return Home", accent="danger")
        self.card_discard.clicked.connect(lambda _z: self._on_discard_clicked())

        self._report_cards = {"BL": self.card_keep, "BR": self.card_discard}
        act_row.addWidget(self.card_keep, 1)
        act_row.addWidget(self.card_discard, 1)
        lay.addLayout(act_row, 1)

        return w

    # ── Hands-Free Gaze Interaction Hooks ──
    def is_gaze_interactive(self) -> bool:
        cur = self.stack.currentWidget()
        return cur in (self.page_intro, self.page_report) and not self._is_running

    def on_gaze_update(self, zone: str | None, progress: float) -> None:
        cur = self.stack.currentWidget()
        if cur is self.page_intro:
            # Map entire vertical column (TL/BL, TM/BM, TR/BR) to each tall card
            col_map = {"BL": "TL", "BM": "TM", "BR": "TR"}
            mapped = col_map.get(zone, zone) if zone else None
            for z, card in self._intro_cards.items():
                card.set_gaze_state(z == mapped, progress if z == mapped else 0.0)
        elif cur is self.page_report:
            for z, card in self._report_cards.items():
                card.set_gaze_state(z == zone, progress if z == zone else 0.0)

    def trigger_zone(self, zone: str) -> None:
        cur = self.stack.currentWidget()
        if cur is self.page_intro:
            if zone in ("TL", "BL"):
                self.start_session(mode="quick")
            elif zone in ("TM", "BM"):
                self.start_session(mode="improve")
            elif zone in ("TR", "BR"):
                self.finished_to_home.emit()
        elif cur is self.page_report:
            if zone == "BL":
                self._on_keep_clicked()
            elif zone == "BR":
                self._on_discard_clicked()

    def refresh_intro_summary(self) -> None:
        total_s = int(
            self._config.ia_rounds
            * len(POSITIONS)
            * (self._config.ia_sec_per_visit + self._config.ia_countdown)
        )
        if "TM" in self._intro_cards:
            self._intro_cards["TM"].set_content(
                title="Full Calibration",
                subtitle=f"{self._config.ia_rounds} rounds · ~{total_s}s accuracy session",
                accent="success",
            )

    def start_session(
        self,
        mode: str = "improve",
        participant_name: str = "",
        save_dir: Path | None = None,
        custom_cfg: dict[str, Any] | None = None,
    ) -> None:
        self._mode = mode
        self._participant_name = participant_name
        self._save_dir = save_dir
        self._rows = []
        self._paused = False
        self._paused_total = 0.0
        self._last_sample = 0.0

        if mode == "quick":
            self._rounds = 1
            self._sec_per_visit = self._config.quick_cal_sec_per_zone
            self._countdown = 1.2
            self._move_interval = 0.5
            self._sample_interval = 0.06
            self.canvas.zone_div = self._config.ia_zone_size
            self.canvas.show_symbol = self._config.ia_show_symbols
            self.canvas.title = "QUICK CALIBRATION"
        elif mode == "creator" and custom_cfg:
            self._rounds = int(custom_cfg.get("rounds", 3))
            self._sec_per_visit = float(custom_cfg.get("sec_per_visit", 8))
            self._countdown = float(custom_cfg.get("countdown", 2.0))
            self._move_interval = float(custom_cfg.get("move_interval", 0.5))
            self._sample_interval = float(custom_cfg.get("min_sample_interval", 0.10))
            self.canvas.zone_div = int(custom_cfg.get("zone_size", 6))
            self.canvas.show_symbol = bool(custom_cfg.get("show_symbols", True))
            self.canvas.title = f"DATASET CREATOR  ·  {participant_name}"
        else:
            self._rounds = self._config.ia_rounds
            self._sec_per_visit = float(self._config.ia_sec_per_visit)
            self._countdown = float(self._config.ia_countdown)
            self._move_interval = float(self._config.ia_move_interval)
            self._sample_interval = float(self._config.ia_sample_interval)
            self.canvas.zone_div = self._config.ia_zone_size
            self.canvas.show_symbol = self._config.ia_show_symbols
            self.canvas.title = "IMPROVE ACCURACY"

        self._schedule = []
        for _ in range(self._rounds):
            order = list(POSITIONS)
            if self._config.ia_randomize_order:
                random.shuffle(order)
            self._schedule.extend(order)

        self._visit_idx = 0
        self._is_running = True
        self.stack.setCurrentWidget(self.page_collect)
        self._begin_visit()
        self._tick.start()

    def _begin_visit(self) -> None:
        self.canvas.zone_pos = self._schedule[self._visit_idx]
        self.canvas.pick_new_target()
        self._visit_start = time.perf_counter()
        self._last_move = 0.0
        self._paused_total = 0.0

    def toggle_pause(self) -> None:
        if not self._is_running:
            return
        if self._paused:
            self._paused_total += time.perf_counter() - self._pause_started
            self._paused = False
            self.pause_btn.setText("Pause")
        else:
            self._pause_started = time.perf_counter()
            self._paused = True
            self.pause_btn.setText("Resume")
        self.canvas.paused = self._paused

    def cancel_session(self) -> None:
        self._is_running = False
        self._tick.stop()
        self.stack.setCurrentWidget(self.page_intro)

    def _on_tick(self) -> None:
        if not self._is_running:
            return
        now = time.perf_counter()
        elapsed = (self._pause_started if self._paused else now) - self._visit_start - self._paused_total
        total_visit_dur = self._sec_per_visit + self._countdown
        collecting = (elapsed > self._countdown) and not self._paused
        remain = max(0.0, total_visit_dur - elapsed)

        if collecting and (elapsed - self._last_move) >= self._move_interval:
            self.canvas.pick_new_target()
            self._last_move = elapsed

        total_visits = len(self._schedule)
        cur_round = self._visit_idx // len(POSITIONS) + 1
        self.canvas.collecting = collecting
        self.canvas.overall_progress = (self._visit_idx * total_visit_dur + elapsed) / max(
            1.0, total_visits * total_visit_dur
        )
        self.canvas.round_text = f"Round {cur_round}/{self._rounds}  ·  {self._visit_idx + 1}/{total_visits}"
        self.canvas.remain_text = f"{remain:.1f}s"

        if self._paused:
            self.canvas.status_text = "Paused — press SPACE to resume"
        elif collecting:
            self.canvas.status_text = f"Capturing gaze... ({len(self._rows)} samples)"
        else:
            self.canvas.status_text = "Look directly at the pulsing dot"

        self.canvas.update()

        if not self._paused and elapsed >= total_visit_dur:
            self._visit_idx += 1
            if self._visit_idx >= total_visits:
                self._finish_collection()
            else:
                self._begin_visit()

    def on_frame(self, packet: FramePacket) -> None:
        if not self._is_running:
            return
        self.canvas.face_ok = packet.face_detected
        if self._paused or not self.canvas.collecting:
            return
        if packet.features is None or packet.is_blinking:
            return
        now = time.perf_counter()
        if (now - self._last_sample) < self._sample_interval:
            return

        self._last_sample = now
        row: dict[str, Any] = {
            "position": self._schedule[self._visit_idx],
            "timestamp": datetime.fromtimestamp(packet.timestamp).isoformat(),
        }
        row.update(packet.features)
        self._rows.append(row)

    def _finish_collection(self) -> None:
        self._is_running = False
        self._tick.stop()

        if not self._rows:
            self.stack.setCurrentWidget(self.page_intro)
            return

        target_dir = self._save_dir or get_sessions_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        fname = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        csv_path = target_dir / fname
        pd.DataFrame(self._rows).to_csv(csv_path, index=False)
        self._latest_csv = csv_path

        self.busy_title.setText("Evaluating Session...")
        self.busy_sub.setText(f"Analyzing {len(self._rows)} captured gaze samples")
        self.stack.setCurrentWidget(self.page_busy)

        compute_impact = self._mode != "creator"
        self._worker = AsyncWorker(
            evaluator.evaluate_session, csv_path, compute_impact=compute_impact
        )
        self._worker.completed.connect(self._show_report)
        self._worker.failed.connect(lambda _e: self.stack.setCurrentWidget(self.page_intro))
        self._worker.start()

    def _show_report(self, report: dict[str, Any]) -> None:
        self._latest_report = report
        is_creator = self._mode == "creator"
        self.rep_title.setText(
            f"QUALITY REPORT · {self._participant_name}" if is_creator else "CALIBRATION REPORT"
        )

        q = float(report.get("quality_score", 0.0))
        q_lbl = "Excellent" if q >= 0.85 else ("Good" if q >= 0.70 else ("Fair" if q >= 0.50 else "Poor"))
        self.rep_quality.setText(f"Quality: {q:.0%} ({q_lbl})  ·  {report['samples']:,} samples")
        self.rep_quality_bar.setValue(int(round(q * 100)))

        self.rep_breakdown.setText(
            f"Separation {report['separation']:.0%}  ·  "
            f"Tightness {report['tightness']:.0%}  ·  "
            f"Balance {report['balance']:.0%}  ·  "
            f"Outliers {report['outlier_pct']:.1f}%"
        )

        if is_creator:
            self.rep_impact.setVisible(False)
            self.card_keep.set_content(title="✓ Accept Session", subtitle="Save to participant dataset", accent="success")
            self.btn_reject.setVisible(True)
        else:
            self.rep_impact.setVisible(True)
            ab = report.get("accuracy_before", 0.0)
            aa = report.get("accuracy_after", 0.0)
            delta = report.get("accuracy_delta", 0.0)
            col = "#41cf6e" if delta >= 0 else "#f87171"
            self.rep_impact.setText(f"Model Impact:  {ab:.1%}  →  {aa:.1%}  ({delta:+.1%})")
            self.rep_impact.setStyleSheet(f"font-size: 15px; font-weight: 800; color: {col};")
            self.card_keep.set_content(title="✓ Keep & Retrain", subtitle="Apply calibration to your model", accent="success")
            self.btn_reject.setVisible(False)

        rec = report.get("recommendation", "KEEP")
        if rec == "KEEP":
            self.rep_rec.setText("RECOMMENDED: KEEP")
            self.rep_rec.setStyleSheet("font-size: 13px; font-weight: 800; color: #41cf6e;")
        else:
            self.rep_rec.setText("RECOMMENDED: DISCARD")
            self.rep_rec.setStyleSheet("font-size: 13px; font-weight: 800; color: #f87171;")
        self.rep_reason.setText(report.get("reason", ""))
        self.stack.setCurrentWidget(self.page_report)

    def _on_keep_clicked(self) -> None:
        if not self._latest_csv or not self._latest_report:
            self.stack.setCurrentWidget(self.page_intro)
            return

        if self._mode == "creator":
            self.creator_session_done.emit(
                self._participant_name, self._latest_csv.name, self._latest_report, True
            )
            self.stack.setCurrentWidget(self.page_intro)
            return

        history = trainer.load_history()
        entries = history.setdefault("entries", [])
        next_id = (max((e.get("id", 0) for e in entries), default=0)) + 1
        entries.append({
            "id": next_id,
            "date": datetime.now().isoformat(),
            "session_file": self._latest_csv.name,
            "samples_added": self._latest_report["samples"],
            "outliers_removed": self._latest_report["outlier_count"],
            "consistency_score": self._latest_report["quality_score"],
            "accuracy_before": self._latest_report["accuracy_before"],
            "accuracy_after": self._latest_report["accuracy_after"],
            "active": True,
        })
        trainer.save_history(history)

        self.busy_title.setText("Retraining Models...")
        self.busy_sub.setText("Updating MLP, SVM, KNN, Random Forest, and Gradient Boosting")
        self.stack.setCurrentWidget(self.page_busy)

        self._worker = AsyncWorker(
            trainer.retrain_current,
            prefer_head_pose=self._config.enable_head_pose,
        )
        self._worker.completed.connect(self._on_retrain_done)
        self._worker.failed.connect(lambda _e: self.stack.setCurrentWidget(self.page_intro))
        self._worker.start()

    def _on_retrain_done(self, _res: Any) -> None:
        self.model_retrained.emit()
        self.stack.setCurrentWidget(self.page_intro)
        self.finished_to_home.emit()

    def _on_reject_creator(self) -> None:
        if self._latest_csv and self._latest_report:
            self.creator_session_done.emit(
                self._participant_name, self._latest_csv.name, self._latest_report, False
            )
        self.stack.setCurrentWidget(self.page_intro)

    def _on_discard_clicked(self) -> None:
        if self._latest_csv and self._latest_csv.exists():
            self._latest_csv.unlink()
        self._latest_csv = None
        self._latest_report = None
        self.stack.setCurrentWidget(self.page_intro)
        self.finished_to_home.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._is_running:
            if event.key() == Qt.Key.Key_Space:
                self.toggle_pause()
                return
            if event.key() == Qt.Key.Key_Escape:
                self.cancel_session()
                return
        super().keyPressEvent(event)
