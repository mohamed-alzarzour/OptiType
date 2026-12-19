"""
Cinematic 60 FPS Startup Intro & 5→0 "Start Typing" Countdown — OptiType v8.0
=============================================================================
Supports three clean playback modes inside the frameless obsidian window:
- "brand"     (0.0s -> 2.8s): Biometric iris rings, sonar ripples, orbiting particles,
                              logo glow, OptiType + typewriter subtitle.
- "countdown" (0.0s -> 7.3s): 5 -> 4 -> 3 -> 2 -> 1 -> 0 circular ring countdown
                              followed by centered "Start Typing" reveal & cross-dissolve.
- "full"      (0.0s -> 10.1s): Plays "brand" directly into "countdown" seamlessly
                              (used when user checked "Do not show guide again").

Click anywhere or press Space / Escape to skip the active phase instantly.
"""

from __future__ import annotations

import math
import time
from typing import Any

from PySide6.QtCore import Qt, QPointF, QRectF, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QKeyEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from optitype.paths import get_asset_path

_INTRO_DUR = 2.8
_COUNTDOWN_START = 5
_COUNTDOWN_END = 0
_COUNTDOWN_STEPS = _COUNTDOWN_START - _COUNTDOWN_END + 1  # 6 ticks: 5, 4, 3, 2, 1, 0
_COUNTDOWN_STEP_DUR = 1.0
_COUNTDOWN_DUR = _COUNTDOWN_STEPS * _COUNTDOWN_STEP_DUR  # 6.0s
_START_MSG_DUR = 1.3
_COUNTDOWN_TOTAL_DUR = _COUNTDOWN_DUR + _START_MSG_DUR  # 7.3s
_FULL_DUR = _INTRO_DUR + _COUNTDOWN_TOTAL_DUR  # 10.1s


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _ease_out_cubic(t: float) -> float:
    t = _clamp01(t)
    return 1.0 - (1.0 - t) ** 3


class IntroOverlay(QWidget):
    """Frameless-clipped 60 FPS startup intro & 5→0 'Start Typing' overlay."""

    finished = Signal()

    def __init__(
        self,
        parent: QWidget,
        theme: str = "dark",
        mode: str = "full",  # "brand" | "countdown" | "full"
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._mode = mode if mode in ("brand", "countdown", "full") else "full"
        self._duration = (
            _INTRO_DUR
            if self._mode == "brand"
            else (_COUNTDOWN_TOTAL_DUR if self._mode == "countdown" else _FULL_DUR)
        )
        self._start_time = 0.0
        self._elapsed = 0.0
        self._done = False
        self._corner_radius = 0.0  # Fullscreen by default; updated dynamically if windowed

        self._logo: QPixmap | None = None
        lp = get_asset_path("logo-256.png")
        if lp.exists():
            pm = QPixmap(str(lp))
            if not pm.isNull():
                self._logo = pm

        self._n_orbit = 14
        self._orbit_angles = [i * 2.0 * math.pi / self._n_orbit for i in range(self._n_orbit)]
        self._orbit_speeds = [1.5 + 0.6 * math.sin(i * 1.3) for i in range(self._n_orbit)]
        self._orbit_radii = [118.0 + 28.0 * math.sin(i * 0.8) for i in range(self._n_orbit)]

        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def set_corner_radius(self, radius: float) -> None:
        self._corner_radius = max(0.0, float(radius))
        self.update()

    def start(self) -> None:
        self._done = False
        self._elapsed = 0.0
        self._start_time = time.perf_counter()
        if self.parentWidget() is not None:
            self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()
        self._timer.start()

    def set_progress_for_preview(self, t: float) -> None:
        self._elapsed = _clamp01(t) * self._duration
        self.update()

    def set_elapsed_for_preview(self, seconds: float) -> None:
        self._elapsed = max(0.0, min(self._duration, float(seconds)))
        self.update()

    def skip(self) -> None:
        if self._done:
            return
        self._done = True
        self._timer.stop()
        self.hide()
        self.finished.emit()

    def _tick(self) -> None:
        self._elapsed = time.perf_counter() - self._start_time
        self.update()
        if self._elapsed >= self._duration:
            self.skip()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.skip()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Space, Qt.Key.Key_Return):
            self.skip()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event: Any) -> None:
        elapsed = self._elapsed
        is_dark = self._theme != "light"

        # Master fade-out ONLY at the end of countdown/full (brand->guide keeps opaque dark backdrop)
        if self._mode in ("countdown", "full"):
            fade_start = self._duration - 0.35
            master_alpha = 1.0 if elapsed < fade_start else _clamp01(1.0 - (elapsed - fade_start) / 0.35)
        else:
            master_alpha = 1.0
        if master_alpha <= 0.005:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setOpacity(master_alpha)

        w, h = float(self.width()), float(self.height())
        rect = QRectF(0.0, 0.0, w, h) if self._corner_radius <= 0.5 else QRectF(0.8, 0.8, w - 1.6, h - 1.6)

        clip = QPainterPath()
        clip.addRoundedRect(rect, self._corner_radius, self._corner_radius)
        p.save()
        p.setClipPath(clip)

        bg = QLinearGradient(0, 0, w, h)
        if is_dark:
            bg.setColorAt(0.0, QColor("#04060d"))
            bg.setColorAt(0.5, QColor("#070c18"))
            bg.setColorAt(1.0, QColor("#050812"))
        else:
            bg.setColorAt(0.0, QColor("#eef3fc"))
            bg.setColorAt(1.0, QColor("#e3ecf9"))
        p.fillPath(clip, bg)

        blue = QColor("#18a0f8") if is_dark else QColor("#0e86d4")
        cyan = QColor("#22d3ee") if is_dark else QColor("#0891b2")
        green = QColor("#41cf6e") if is_dark else QColor("#16a34a")
        text_main = QColor("#eef2ff") if is_dark else QColor("#111827")
        text_dim = QColor("#8d99b8") if is_dark else QColor("#536080")

        # Top & bottom cyan->green accent hairlines
        sweep_e = 1.0 if self._mode == "countdown" else _ease_out_cubic((elapsed - 0.15) / 1.1)
        half_len = (w * 0.46) * sweep_e
        if half_len > 2.0:
            lg = QLinearGradient(w * 0.5 - half_len, 0, w * 0.5 + half_len, 0)
            lg.setColorAt(0.0, QColor(blue.red(), blue.green(), blue.blue(), 0))
            lg.setColorAt(0.25, blue)
            lg.setColorAt(0.75, green)
            lg.setColorAt(1.0, QColor(green.red(), green.green(), green.blue(), 0))
            p.setPen(QPen(lg, 2.0))
            p.drawLine(QPointF(w * 0.5 - half_len, 2.0), QPointF(w * 0.5 + half_len, 2.0))
            p.drawLine(QPointF(w * 0.5 - half_len, h - 2.0), QPointF(w * 0.5 + half_len, h - 2.0))

        # Dispatch active stage
        if self._mode == "brand":
            self._paint_brand_intro(p, w, h, elapsed, is_dark, blue, cyan, green, text_main, text_dim, master_alpha)
        elif self._mode == "countdown":
            if elapsed < _COUNTDOWN_DUR:
                self._paint_countdown(p, w, h, elapsed, is_dark, blue, cyan, green, text_main, text_dim)
            else:
                self._paint_start_typing(p, w, h, elapsed - _COUNTDOWN_DUR, is_dark, blue, cyan, green, text_main, text_dim)
        else:
            if elapsed < _INTRO_DUR:
                self._paint_brand_intro(p, w, h, elapsed, is_dark, blue, cyan, green, text_main, text_dim, master_alpha)
            elif elapsed < _INTRO_DUR + _COUNTDOWN_DUR:
                self._paint_countdown(p, w, h, elapsed - _INTRO_DUR, is_dark, blue, cyan, green, text_main, text_dim)
            else:
                self._paint_start_typing(
                    p, w, h, elapsed - (_INTRO_DUR + _COUNTDOWN_DUR), is_dark, blue, cyan, green, text_main, text_dim
                )

        p.restore()

        if self._corner_radius > 0.5:
            border_grad = QLinearGradient(0, 0, w, h)
            border_grad.setColorAt(0.0, QColor(blue.red(), blue.green(), blue.blue(), 155))
            border_grad.setColorAt(0.5, QColor(45, 59, 94, 140))
            border_grad.setColorAt(1.0, QColor(green.red(), green.green(), green.blue(), 150))
            p.setPen(QPen(border_grad, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(clip)

    def _paint_brand_intro(
        self,
        p: QPainter,
        w: float,
        h: float,
        elapsed: float,
        is_dark: bool,
        blue: QColor,
        cyan: QColor,
        green: QColor,
        text_main: QColor,
        text_dim: QColor,
        master_alpha: float,
    ) -> None:
        t = _clamp01(elapsed / _INTRO_DUR)
        stage_alpha = 1.0 if t < 0.85 else _clamp01(1.0 - (t - 0.85) / 0.15)
        cx, cy = w * 0.5, h * 0.5 - 38.0

        p.save()
        p.setOpacity(master_alpha * stage_alpha)

        glow_e = _ease_out_cubic(t / 0.45)
        glow_r = 240.0 * (0.5 + 0.5 * glow_e)
        rad = QRadialGradient(cx, cy, glow_r)
        rad.setColorAt(0.0, QColor(blue.red(), blue.green(), blue.blue(), int((68 if is_dark else 38) * glow_e)))
        rad.setColorAt(0.55, QColor(green.red(), green.green(), green.blue(), int((26 if is_dark else 16) * glow_e)))
        rad.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(rad)
        p.drawEllipse(QPointF(cx, cy), glow_r, glow_r)

        for rip in range(3):
            start_r = 0.10 + rip * 0.09
            if t > start_r:
                rt = _clamp01((t - start_r) / 0.50)
                rr = 60.0 + (155.0 + rip * 32.0) * _ease_out_cubic(rt)
                ra = (1.0 - rt) * (0.42 if is_dark else 0.34)
                if ra > 0.01:
                    c_rip = QColor(green)
                    c_rip.setAlphaF(ra)
                    p.setPen(QPen(c_rip, 1.5))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(QPointF(cx, cy), rr, rr)

        iris_e = _ease_out_cubic((t - 0.04) / 0.36)
        if iris_e > 0.01:
            outer_r = 86.0 * iris_e
            inner_r = 68.0 * iris_e

            c_dash = QColor(blue)
            c_dash.setAlphaF(0.32 * iris_e)
            p.setPen(QPen(c_dash, 1.2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), outer_r + 12.0, outer_r + 12.0)

            spin = elapsed * 135.0
            arc_r = QRectF(cx - outer_r, cy - outer_r, outer_r * 2, outer_r * 2)
            p.setPen(QPen(blue, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(arc_r, int(spin * 16), 86 * 16)
            p.setPen(QPen(green, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(arc_r, int((spin + 180.0) * 16), 74 * 16)

            in_r = QRectF(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2)
            c_in = QColor(cyan)
            c_in.setAlphaF(0.65 * iris_e)
            p.setPen(QPen(c_in, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(in_r, int((-spin * 1.35) * 16), 110 * 16)
            p.drawArc(in_r, int((-spin * 1.35 + 180.0) * 16), 85 * 16)

        if 0.10 < t < 0.90:
            orb_in = _ease_out_cubic((t - 0.10) / 0.22)
            orb_out = 1.0 if t < 0.76 else _clamp01(1.0 - (t - 0.76) / 0.14)
            orb_a = orb_in * orb_out
            p.setPen(Qt.PenStyle.NoPen)
            for i in range(self._n_orbit):
                ang = self._orbit_angles[i] + elapsed * self._orbit_speeds[i]
                rad_o = self._orbit_radii[i] * orb_in
                base_col = green if (i % 3 == 0) else blue
                for trail in range(3, 0, -1):
                    ta = ang - trail * 0.14
                    tx = cx + math.cos(ta) * rad_o
                    ty = cy + math.sin(ta) * rad_o * 0.62
                    tc = QColor(base_col)
                    tc.setAlphaF(orb_a * (0.28 - trail * 0.07))
                    p.setBrush(tc)
                    p.drawEllipse(QPointF(tx, ty), 1.6, 1.6)
                px = cx + math.cos(ang) * rad_o
                py = cy + math.sin(ang) * rad_o * 0.62
                pc = QColor(base_col)
                pc.setAlphaF(orb_a * 0.85)
                p.setBrush(pc)
                pr = 2.6 + 0.7 * math.sin(elapsed * 5.0 + i)
                p.drawEllipse(QPointF(px, py), pr, pr)

        if t > 0.18 and self._logo is not None:
            lt = _ease_out_cubic((t - 0.18) / 0.30)
            size = 96.0 * (0.72 + 0.28 * lt)
            lrect = QRectF(cx - size * 0.5, cy - size * 0.5, size, size)
            p.save()
            p.setOpacity(master_alpha * stage_alpha * lt)
            p.drawPixmap(lrect.toRect(), self._logo)
            p.restore()

        if t > 0.32:
            wt = _ease_out_cubic((t - 0.32) / 0.22)
            slide_y = 14.0 * (1.0 - wt)
            base_y = cy + 144.0 + slide_y

            f_brand = QFont(self.font())
            f_brand.setPointSize(30)
            f_brand.setWeight(QFont.Weight.Black)
            p.setFont(f_brand)
            fm = p.fontMetrics()
            w_opti = fm.horizontalAdvance("Opti")
            w_type = fm.horizontalAdvance("Type")
            start_x = cx - (w_opti + w_type) * 0.5

            c1 = QColor(text_main)
            c1.setAlphaF(wt)
            c2 = QColor(blue)
            c2.setAlphaF(wt)
            p.setPen(c1)
            p.drawText(QPointF(start_x, base_y), "Opti")
            p.setPen(c2)
            p.drawText(QPointF(start_x + w_opti, base_y), "Type")

            sub_full = "Eye-Based Typing System"
            st = _clamp01((t - 0.40) / 0.26)
            n_chars = int(round(len(sub_full) * st))
            revealed = sub_full[:n_chars]
            if revealed:
                f_sub = QFont(self.font())
                f_sub.setPointSize(12)
                f_sub.setWeight(QFont.Weight.DemiBold)
                p.setFont(f_sub)
                s_fm = p.fontMetrics()
                full_w = s_fm.horizontalAdvance(sub_full)
                sx = cx - full_w * 0.5
                sy = base_y + 30.0
                cs = QColor(text_dim)
                cs.setAlphaF(min(1.0, st * 2.0))
                p.setPen(cs)
                p.drawText(QPointF(sx, sy), revealed)
                if n_chars < len(sub_full) and int(elapsed * 10) % 2 == 0:
                    cur_x = sx + s_fm.horizontalAdvance(revealed) + 3.0
                    p.setPen(QPen(cyan, 2.0))
                    p.drawLine(QPointF(cur_x, sy - 12.0), QPointF(cur_x, sy + 2.0))

            if t > 0.54:
                ct = _ease_out_cubic((t - 0.54) / 0.16)
                f_cred = QFont(self.font())
                f_cred.setPointSize(9)
                f_cred.setWeight(QFont.Weight.Medium)
                p.setFont(f_cred)
                cc = QColor(text_dim)
                cc.setAlphaF(0.65 * ct)
                p.setPen(cc)
                p.drawText(
                    QRectF(cx - 200, base_y + 46.0, 400, 22),
                    Qt.AlignmentFlag.AlignCenter,
                    "by Mohamed Alzarzour",
                )

        p.restore()

    def _paint_countdown(
        self,
        p: QPainter,
        w: float,
        h: float,
        cd_elapsed: float,
        is_dark: bool,
        blue: QColor,
        cyan: QColor,
        green: QColor,
        text_main: QColor,
        text_dim: QColor,
    ) -> None:
        cx, cy = w * 0.5, h * 0.5
        step_idx = min(_COUNTDOWN_STEPS - 1, int(cd_elapsed // _COUNTDOWN_STEP_DUR))
        number = _COUNTDOWN_START - step_idx
        frac = (cd_elapsed - step_idx * _COUNTDOWN_STEP_DUR) / _COUNTDOWN_STEP_DUR
        pop = _ease_out_cubic(frac / 0.25)
        exit_a = 1.0 if frac < 0.80 else _clamp01(1.0 - (frac - 0.80) / 0.20)
        accent = green if number == 0 else (cyan if number <= 2 else blue)

        rad = QRadialGradient(cx, cy, 200.0)
        rad.setColorAt(0.0, QColor(accent.red(), accent.green(), accent.blue(), 58 if is_dark else 34))
        rad.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(rad)
        p.drawEllipse(QPointF(cx, cy), 200.0, 200.0)

        rip_r = 96.0 + 70.0 * _ease_out_cubic(frac)
        c_rip = QColor(accent)
        c_rip.setAlphaF((1.0 - frac) * 0.35)
        p.setPen(QPen(c_rip, 1.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), rip_r, rip_r)

        ring_r = 96.0
        ring_rect = QRectF(cx - ring_r, cy - ring_r, ring_r * 2.0, ring_r * 2.0)
        track = QColor("#1e2740") if is_dark else QColor("#cbd5e1")
        p.setPen(QPen(track, 4.0))
        p.drawEllipse(ring_rect)

        ring_grad = QLinearGradient(cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r)
        ring_grad.setColorAt(0.0, blue)
        ring_grad.setColorAt(1.0, green)
        p.setPen(QPen(ring_grad, 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        span_deg = (1.0 - frac) * 360.0
        p.drawArc(ring_rect, 90 * 16, int(-span_deg * 16))

        p.save()
        scale = 0.78 + 0.22 * pop
        p.translate(cx, cy)
        p.scale(scale, scale)
        f_num = QFont(self.font())
        f_num.setPointSize(74)
        f_num.setWeight(QFont.Weight.Black)
        p.setFont(f_num)
        c_num = QColor(accent if number == 0 else text_main)
        c_num.setAlphaF(min(1.0, pop * 1.4) * exit_a)
        p.setPen(c_num)
        p.drawText(QRectF(-100, -75, 200, 150), Qt.AlignmentFlag.AlignCenter, str(number))
        p.restore()

        f_hint = QFont(self.font())
        f_hint.setPointSize(12)
        f_hint.setWeight(QFont.Weight.DemiBold)
        p.setFont(f_hint)
        c_hint = QColor(text_dim)
        c_hint.setAlphaF(0.85)
        p.setPen(c_hint)
        p.drawText(
            QRectF(cx - 240, cy + ring_r + 28.0, 480, 28),
            Qt.AlignmentFlag.AlignCenter,
            "Get ready — align your eyes with the screen",
        )

    def _paint_start_typing(
        self,
        p: QPainter,
        w: float,
        h: float,
        msg_elapsed: float,
        is_dark: bool,
        blue: QColor,
        cyan: QColor,
        green: QColor,
        text_main: QColor,
        text_dim: QColor,
    ) -> None:
        cx, cy = w * 0.5, h * 0.5
        t = _clamp01(msg_elapsed / _START_MSG_DUR)
        pop = _ease_out_cubic(t / 0.30)

        rad = QRadialGradient(cx, cy, 290.0 * (0.6 + 0.4 * pop))
        rad.setColorAt(0.0, QColor(green.red(), green.green(), green.blue(), 72 if is_dark else 38))
        rad.setColorAt(0.55, QColor(blue.red(), blue.green(), blue.blue(), 34 if is_dark else 20))
        rad.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(rad)
        p.drawEllipse(QPointF(cx, cy), 290.0, 290.0)

        rip_r = 80.0 + 230.0 * _ease_out_cubic(t)
        c_rip = QColor(green)
        c_rip.setAlphaF((1.0 - t) * 0.45)
        p.setPen(QPen(c_rip, 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), rip_r, rip_r)

        p.save()
        scale = 0.86 + 0.14 * pop
        p.translate(cx, cy)
        p.scale(scale, scale)

        f_main = QFont(self.font())
        f_main.setPointSize(46)
        f_main.setWeight(QFont.Weight.Black)
        p.setFont(f_main)
        fm = p.fontMetrics()
        w_start = fm.horizontalAdvance("Start ")
        w_typing = fm.horizontalAdvance("Typing")
        total_w = w_start + w_typing
        tx = -total_w * 0.5
        ty = fm.ascent() * 0.35

        c_s = QColor(text_main)
        c_s.setAlphaF(pop)
        c_t = QColor(green)
        c_t.setAlphaF(pop)
        p.setPen(c_s)
        p.drawText(QPointF(tx, ty), "Start ")
        p.setPen(c_t)
        p.drawText(QPointF(tx + w_start, ty), "Typing")

        line_hw = (total_w * 0.42) * pop
        if line_hw > 2.0:
            ul = QLinearGradient(-line_hw, 0, line_hw, 0)
            ul.setColorAt(0.0, blue)
            ul.setColorAt(1.0, green)
            p.setPen(QPen(ul, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(-line_hw, ty + 20.0), QPointF(line_hw, ty + 20.0))

        p.restore()
