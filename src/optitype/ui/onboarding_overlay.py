"""
Studio-Grade 4-Page Animated Biometric Onboarding Guide — OptiType v8.0
=======================================================================
Combines photorealistic studio lighting visuals (assets/guide/*.jpg) with
60 FPS custom-painted biometric HUD overlays, realistic fibrous-iris eyes with
anatomical eyelids & eyebrows, live mini-typing, and fluid 5-second eyes-closed
pause/resume + sliding Middle/Top Header transitions.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import Qt, QPointF, QRectF, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optitype.paths import get_asset_path
from optitype.ui.theme import get_palette

_ZONE_SEQ = ("TL", "TM", "TR", "BL", "BM", "BR")
_ZONE_NAMES = {
    "TL": "Top Left",
    "TM": "Top Center",
    "TR": "Top Right",
    "BL": "Bottom Left",
    "BM": "Bottom Center",
    "BR": "Bottom Right",
}
_ZONE_EYE_OFFSET = {
    "TL": (-0.64, -0.50),
    "TM": (0.00, -0.55),
    "TR": (0.64, -0.50),
    "BL": (-0.64, 0.50),
    "BM": (0.00, 0.55),
    "BR": (0.64, 0.50),
}

_PAGES: list[tuple[str, str, str]] = [
    (
        "01 Lighting",
        "Even Front Lighting & Posture",
        "Sit 50–80 cm centered in front of your webcam with soft, even light on your face. "
        "Avoid bright windows or strong lamps behind you so both irises lock cleanly.",
    ),
    (
        "02 Eye Movement",
        "Move Only Your Eyes to Each Edge",
        "Keep your head steady and glance cleanly toward the 6 screen edges (TL, TM, TR along the top; BL, BM, BR along the bottom). "
        "Click any zone below to preview the exact eye movement.",
    ),
    (
        "03 Gaze Typing",
        "Two-Step Hold & Blink-Safe Dwell",
        "Hold gaze on a letter group until the ring fills, then hold on your letter to type. "
        "Natural blinks smoothly freeze dwell without resetting progress.",
    ),
    (
        "04 Modes && 5s Pause",
        "Edge-Locked Mode & 5-Second Eyes-Closed Toggle",
        "Close both eyes for 5 seconds anytime to switch into Mouse / Insights mode (header glides to top). "
        "Close your eyes for 5 seconds again to switch right back into hands-free Eye Mode.",
    ),
]


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _draw_cover_pixmap(p: QPainter, pm: QPixmap, target: QRectF) -> QRectF:
    """Draw QPixmap aspect-filled (CSS object-fit: cover) inside `target`, returning painted image rect."""
    if pm.isNull() or target.width() <= 1 or target.height() <= 1:
        return target
    pw, ph = float(pm.width()), float(pm.height())
    scale = max(target.width() / pw, target.height() / ph)
    dw, dh = pw * scale, ph * scale
    dx = target.center().x() - dw * 0.5
    dy = target.center().y() - dh * 0.5
    draw_r = QRectF(dx, dy, dw, dh)
    p.drawPixmap(draw_r.toRect(), pm)
    return draw_r


def _draw_realistic_eye(
    p: QPainter,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    gaze_x: float,
    gaze_y: float,
    closed_frac: float,
    blue: QColor,
    cyan: QColor,
    is_dark: bool,
    side: float = 1.0,  # -1 left eye, +1 right eye (for natural brow & tear-duct tilt)
    outline_col: QColor | None = None,
    show_brow: bool = True,
) -> None:
    """
    Render an anatomical, studio-grade futuristic eye with:
    - Sculpted eyebrow arch & upper eyelid crease
    - 3D shaded sclera with subtle warm inner corner
    - Detailed 24-fiber fibrous iris, limbal ring, deep pupil & dual wet corneal catchlights
    - Smooth upper eyelid descent & lash shadow as closed_frac moves 0.0 -> 1.0
    """
    closed_frac = max(0.0, min(1.0, closed_frac))
    accent = outline_col or blue

    # 1. Subtle sculpted eyebrow arch above eye
    if show_brow:
        brow = QPainterPath()
        bx0 = cx - rx * 1.05
        bx1 = cx + rx * 1.05
        by = cy - ry * 1.85
        arch_x = cx + side * rx * 0.22
        brow.moveTo(bx0, by + ry * 0.30)
        brow.quadTo(arch_x, by - ry * 0.35, bx1, by + ry * (0.20 if side > 0 else 0.32))
        brow_col = QColor(148, 166, 206, 130) if is_dark else QColor(71, 85, 105, 155)
        p.setPen(QPen(brow_col, max(2.0, ry * 0.22), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(brow)

    # 2. Upper eyelid crease (moves gently down as eye closes)
    crease_y = cy - ry * (1.28 - 0.85 * closed_frac)
    crease = QPainterPath()
    crease.moveTo(cx - rx * 0.88, crease_y + ry * 0.25)
    crease.quadTo(cx, crease_y - ry * 0.22, cx + rx * 0.88, crease_y + ry * 0.25)
    p.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 75), 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawPath(crease)

    # 3. Full closed state (graceful curved closed eyelid + soft lash sweep)
    if closed_frac >= 0.94:
        lid = QPainterPath()
        lid.moveTo(cx - rx, cy)
        lid.quadTo(cx, cy + ry * 0.48, cx + rx, cy)
        p.setPen(QPen(accent, max(2.6, ry * 0.17), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(lid)
        # Subtle glow sheen along closed eyelid
        gl = QColor(accent)
        gl.setAlpha(65)
        p.setPen(QPen(gl, max(5.5, ry * 0.36), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(lid)
        return

    # 4. Almond eye opening (upper lid descends smoothly toward lower lid!)
    upper_ctrl_y = cy - ry * 1.48 * (1.0 - closed_frac * 1.25)
    lower_ctrl_y = cy + ry * 1.32 * (1.0 - closed_frac * 0.30)

    eye_path = QPainterPath()
    eye_path.moveTo(cx - rx, cy)
    eye_path.quadTo(cx, upper_ctrl_y, cx + rx, cy)
    eye_path.quadTo(cx, lower_ctrl_y, cx - rx, cy)
    eye_path.closeSubpath()

    p.save()
    p.setClipPath(eye_path)

    # 3D shaded sclera (bright center, cool shadow near corners)
    sclera = QRadialGradient(cx, cy - ry * 0.1, rx * 1.05)
    sclera.setColorAt(0.0, QColor("#f4f7ff"))
    sclera.setColorAt(0.72, QColor("#d9e3f5"))
    sclera.setColorAt(1.0, QColor("#9eb0cf"))
    p.fillPath(eye_path, sclera)

    # Subtle warm inner tear-duct corner
    duct_x = cx - side * rx * 0.88
    duct_g = QRadialGradient(duct_x, cy, rx * 0.24)
    duct_g.setColorAt(0.0, QColor(232, 160, 168, 120))
    duct_g.setColorAt(1.0, QColor(232, 160, 168, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(duct_g)
    p.drawEllipse(QPointF(duct_x, cy), rx * 0.24, ry * 0.45)

    # Detailed fibrous iris + dark limbal outer ring
    ix = cx + gaze_x * (rx * 0.45)
    iy = cy + gaze_y * (ry * 0.46)
    ir = rx * 0.38

    # Limbal ring
    p.setBrush(QColor("#071f42"))
    p.drawEllipse(QPointF(ix, iy), ir, ir)

    # Layered blue/cyan iris body
    iris_g = QRadialGradient(ix - ir * 0.14, iy - ir * 0.14, ir * 0.94)
    iris_g.setColorAt(0.0, cyan)
    iris_g.setColorAt(0.45, blue)
    iris_g.setColorAt(0.84, QColor("#0d4685"))
    iris_g.setColorAt(1.0, QColor("#061b38"))
    p.setBrush(iris_g)
    p.drawEllipse(QPointF(ix, iy), ir * 0.90, ir * 0.90)

    # 24 delicate radial iris stroma fibers for authentic realism
    for k in range(24):
        ang = (k / 24.0) * 2.0 * math.pi
        f_col = QColor(145, 232, 255, 80 if (k % 2 == 0) else 42)
        p.setPen(QPen(f_col, 0.9))
        p.drawLine(
            QPointF(ix + math.cos(ang) * ir * 0.42, iy + math.sin(ang) * ir * 0.42),
            QPointF(ix + math.cos(ang) * ir * 0.86, iy + math.sin(ang) * ir * 0.86),
        )

    # Subtle glowing inner collarette ring around pupil
    p.setPen(QPen(QColor(110, 235, 255, 130), 1.0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QPointF(ix, iy), ir * 0.48, ir * 0.48)

    # Deep black pupil
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#04060c"))
    p.drawEllipse(QPointF(ix, iy), ir * 0.40, ir * 0.40)

    # Dual wet corneal specular catchlights
    p.setBrush(QColor(255, 255, 255, 240))
    p.drawEllipse(QPointF(ix + ir * 0.25, iy - ir * 0.25), max(1.8, ir * 0.19), max(1.5, ir * 0.15))
    p.setBrush(QColor(180, 242, 255, 165))
    p.drawEllipse(QPointF(ix - ir * 0.22, iy + ir * 0.22), max(1.1, ir * 0.09), max(1.1, ir * 0.09))

    # Realistic upper eyelid cast shadow across top of sclera & iris
    sh_y = cy - ry * 0.75 + closed_frac * ry * 0.85
    lid_sh = QLinearGradient(0, sh_y - ry * 0.4, 0, sh_y + ry * 0.55)
    lid_sh.setColorAt(0.0, QColor(5, 8, 18, 175))
    lid_sh.setColorAt(1.0, QColor(5, 8, 18, 0))
    p.fillRect(QRectF(cx - rx, cy - ry * 1.5, rx * 2, ry * 3.0), lid_sh)
    p.restore()

    # Crisp upper lash line (slightly thicker) & delicate lower rim
    upper_lid = QPainterPath()
    upper_lid.moveTo(cx - rx, cy)
    upper_lid.quadTo(cx, upper_ctrl_y, cx + rx, cy)
    p.setPen(QPen(accent, max(2.2, ry * 0.15), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(upper_lid)

    lower_lid = QPainterPath()
    lower_lid.moveTo(cx - rx, cy)
    lower_lid.quadTo(cx, lower_ctrl_y, cx + rx, cy)
    p.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 150), 1.3))
    p.drawPath(lower_lid)


class _GuideIllustration(QWidget):
    """Studio-grade 60 FPS animated visual canvas for all 4 onboarding pages."""

    def __init__(self, theme: str = "dark", parent: Any = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._page = 0
        self._t = 0.0
        self._eye_x = -0.64
        self._eye_y = -0.50
        self._manual_zone: str | None = None
        self._manual_hold_until: float = 0.0
        self._p2_zone_rects: dict[str, QRectF] = {}
        self.setMinimumHeight(360)

        # Load studio lighting photos for Page 1
        self._pm_good = QPixmap(str(get_asset_path("guide", "guide_lighting_good.jpg")))
        self._pm_bad = QPixmap(str(get_asset_path("guide", "guide_lighting_bad.jpg")))

        self._timer = QTimer(self)
        self._timer.setInterval(20)  # 50 FPS silky animation
        self._timer.timeout.connect(self._step)
        self._timer.start()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_page(self, page: int) -> None:
        self._page = max(0, min(len(_PAGES) - 1, page))
        self._t = 0.0
        self._manual_zone = None
        self.update()

    def stop(self) -> None:
        self._timer.stop()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._page == 1 and event.button() == Qt.MouseButton.LeftButton:
            pt = event.position()
            for z, zr in self._p2_zone_rects.items():
                if zr.contains(pt):
                    self._manual_zone = z
                    self._manual_hold_until = self._t + 3.0
                    self.update()
                    return
        super().mousePressEvent(event)

    def _active_p2_zone(self) -> tuple[str, float]:
        if self._manual_zone is not None and self._t < self._manual_hold_until:
            dwell = min(1.0, (self._t - (self._manual_hold_until - 3.0)) / 1.2)
            return self._manual_zone, dwell
        self._manual_zone = None
        idx = int(self._t // 1.7) % len(_ZONE_SEQ)
        dwell = min(1.0, (self._t % 1.7) / 1.35)
        return _ZONE_SEQ[idx], dwell

    def _step(self) -> None:
        self._t += 0.02
        if self._page == 1:
            z, _ = self._active_p2_zone()
            tx, ty = _ZONE_EYE_OFFSET[z]
            self._eye_x += (tx - self._eye_x) * 0.14
            self._eye_y += (ty - self._eye_y) * 0.14
        if self.isVisible():
            self.update()

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        pal = get_palette(self._theme)
        is_dark = self._theme != "light"
        w, h = float(self.width()), float(self.height())
        rect = QRectF(4, 4, w - 8, h - 8)

        bg = QColor("#070c18") if is_dark else QColor("#eef3fc")
        bd = QColor("#1e2740") if is_dark else QColor("#cbd5e1")
        p.setPen(QPen(bd, 1.2))
        p.setBrush(bg)
        p.drawRoundedRect(rect, 20, 20)

        if self._page == 0:
            self._draw_lighting_page(p, rect, pal, is_dark)
        elif self._page == 1:
            self._draw_eye_movement_page(p, rect, pal, is_dark)
        elif self._page == 2:
            self._draw_typing_flow_page(p, rect, pal, is_dark)
        else:
            self._draw_modes_and_pause_page(p, rect, pal, is_dark)

    # ── Page 1: Studio Photorealistic Lighting Comparison + Live Biometric HUD ──
    def _draw_lighting_page(self, p: QPainter, rect: QRectF, pal: dict[str, str], is_dark: bool) -> None:
        gap = 18.0
        cw = (rect.width() - gap * 3) * 0.5
        ch = rect.height() - 28.0
        left_r = QRectF(rect.left() + gap, rect.top() + 14, cw, ch)
        right_r = QRectF(left_r.right() + gap, rect.top() + 14, cw, ch)

        green = QColor(pal["green"])
        red = QColor(pal["red"])
        cyan = QColor(pal["cyan"])

        f_badge = QFont(self.font())
        f_badge.setPointSize(9.5)
        f_badge.setBold(True)

        # ── LEFT CARD: IDEAL FRONT LIGHTING (Photorealistic Portrait + Live Iris Lock HUD) ──
        lp = QPainterPath()
        lp.addRoundedRect(left_r, 16, 16)
        p.save()
        p.setClipPath(lp)
        img_r1 = _draw_cover_pixmap(p, self._pm_good, left_r)

        # Subtle dark top & bottom vignette for crisp badge readability
        top_vig = QLinearGradient(0, left_r.top(), 0, left_r.top() + 68)
        top_vig.setColorAt(0.0, QColor(5, 7, 14, 195))
        top_vig.setColorAt(1.0, QColor(5, 7, 14, 0))
        p.fillRect(QRectF(left_r.left(), left_r.top(), left_r.width(), 68), top_vig)

        bot_vig = QLinearGradient(0, left_r.bottom() - 78, 0, left_r.bottom())
        bot_vig.setColorAt(0.0, QColor(5, 7, 14, 0))
        bot_vig.setColorAt(1.0, QColor(5, 7, 14, 215))
        p.fillRect(QRectF(left_r.left(), left_r.bottom() - 78, left_r.width(), 78), bot_vig)

        # Live glowing iris-lock target rings directly over the portrait's eyes!
        le_x = img_r1.left() + img_r1.width() * 0.440
        re_x = img_r1.left() + img_r1.width() * 0.558
        ey_y = img_r1.top() + img_r1.height() * 0.376
        pulse_r = 12.0 + 1.8 * math.sin(self._t * 3.5)

        for ex in (le_x, re_x):
            p.setPen(QPen(QColor(65, 207, 110, 210), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(ex, ey_y), pulse_r, pulse_r)
            p.setPen(QPen(QColor(34, 211, 238, 190), 1.4))
            p.drawLine(QPointF(ex - pulse_r - 5, ey_y), QPointF(ex - pulse_r + 2, ey_y))
            p.drawLine(QPointF(ex + pulse_r - 2, ey_y), QPointF(ex + pulse_r + 5, ey_y))

        # Sleek biometric face-lock corner brackets + gentle sweeping scanline
        fc_x = img_r1.left() + img_r1.width() * 0.50
        fc_y = img_r1.top() + img_r1.height() * 0.41
        fw, fh = img_r1.width() * 0.29, img_r1.height() * 0.42
        fx0, fy0 = fc_x - fw * 0.5, fc_y - fh * 0.5
        b_len = 16.0
        p.setPen(QPen(QColor(65, 207, 110, 220), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for dx, dy, sx, sy in (
            (fx0, fy0, 1, 1),
            (fx0 + fw, fy0, -1, 1),
            (fx0, fy0 + fh, 1, -1),
            (fx0 + fw, fy0 + fh, -1, -1),
        ):
            p.drawLine(QPointF(dx, dy), QPointF(dx + sx * b_len, dy))
            p.drawLine(QPointF(dx, dy), QPointF(dx, dy + sy * b_len))

        scan_y = fy0 + ((self._t * 44.0) % fh)
        sc_g = QLinearGradient(fx0, 0, fx0 + fw, 0)
        sc_g.setColorAt(0.0, QColor(34, 211, 238, 0))
        sc_g.setColorAt(0.5, QColor(65, 207, 110, 150))
        sc_g.setColorAt(1.0, QColor(34, 211, 238, 0))
        p.setPen(QPen(sc_g, 1.8))
        p.drawLine(QPointF(fx0 + 2, scan_y), QPointF(fx0 + fw - 2, scan_y))

        # Top pill: ✓ EVEN FRONT LIGHTING
        t_pill1 = QRectF(left_r.left() + 14, left_r.top() + 12, 194, 26)
        p.setPen(QPen(QColor(65, 207, 110, 175), 1.1))
        p.setBrush(QColor(7, 22, 16, 215))
        p.drawRoundedRect(t_pill1, 13, 13)
        p.setFont(f_badge)
        p.setPen(green)
        p.drawText(t_pill1, Qt.AlignmentFlag.AlignCenter, "✓  EVEN FRONT LIGHTING")

        # Bottom pill: ● IRIS LOCKED · 50–80 cm · 98%
        b_pill1 = QRectF(left_r.center().x() - 128, left_r.bottom() - 38, 256, 26)
        p.setPen(QPen(QColor(65, 207, 110, 145), 1.1))
        p.setBrush(QColor(7, 15, 26, 220))
        p.drawRoundedRect(b_pill1, 13, 13)
        p.setPen(QColor("#eef2ff"))
        p.drawText(b_pill1, Qt.AlignmentFlag.AlignCenter, "● IRIS LOCKED  ·  50–80 cm  ·  98%")
        p.restore()

        p.setPen(QPen(QColor(65, 207, 110, 180), 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(lp)

        # ── RIGHT CARD: AVOID BACKLIGHT (Photorealistic Backlit Portrait + Lost-Lock HUD) ──
        rp = QPainterPath()
        rp.addRoundedRect(right_r, 16, 16)
        p.save()
        p.setClipPath(rp)
        img_r2 = _draw_cover_pixmap(p, self._pm_bad, right_r)

        top_vig2 = QLinearGradient(0, right_r.top(), 0, right_r.top() + 68)
        top_vig2.setColorAt(0.0, QColor(5, 7, 14, 195))
        top_vig2.setColorAt(1.0, QColor(5, 7, 14, 0))
        p.fillRect(QRectF(right_r.left(), right_r.top(), right_r.width(), 68), top_vig2)

        bot_vig2 = QLinearGradient(0, right_r.bottom() - 78, 0, right_r.bottom())
        bot_vig2.setColorAt(0.0, QColor(5, 7, 14, 0))
        bot_vig2.setColorAt(1.0, QColor(5, 7, 14, 215))
        p.fillRect(QRectF(right_r.left(), right_r.bottom() - 78, right_r.width(), 78), bot_vig2)

        # Flickering dashed red failed-lock reticle over shadowed face
        fc2_x = img_r2.left() + img_r2.width() * 0.50
        fc2_y = img_r2.top() + img_r2.height() * 0.45
        fw2, fh2 = img_r2.width() * 0.27, img_r2.height() * 0.38
        flicker = 0.45 + 0.55 * abs(math.sin(self._t * 4.2))
        c_red = QColor(red)
        c_red.setAlphaF(flicker)
        p.setPen(QPen(c_red, 2.0, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(fc2_x - fw2 * 0.5, fc2_y - fh2 * 0.5, fw2, fh2), 10, 10)

        t_pill2 = QRectF(right_r.left() + 14, right_r.top() + 12, 204, 26)
        p.setPen(QPen(QColor(248, 113, 113, 175), 1.1))
        p.setBrush(QColor(32, 10, 14, 215))
        p.drawRoundedRect(t_pill2, 13, 13)
        p.setFont(f_badge)
        p.setPen(red)
        p.drawText(t_pill2, Qt.AlignmentFlag.AlignCenter, "✕  AVOID BACKLIGHT")

        b_pill2 = QRectF(right_r.center().x() - 128, right_r.bottom() - 38, 256, 26)
        p.setPen(QPen(QColor(248, 113, 113, 145), 1.1))
        p.setBrush(QColor(24, 10, 14, 220))
        p.drawRoundedRect(b_pill2, 13, 13)
        p.setPen(QColor("#fecaca"))
        p.drawText(b_pill2, Qt.AlignmentFlag.AlignCenter, "✕  PUPILS HIDDEN IN SHADOW")
        p.restore()

        p.setPen(QPen(QColor(248, 113, 113, 165), 1.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(rp)

    # ── Page 2: Ultra-Realistic Fibrous-Iris Eyes Gliding to All 6 Edge Zones ──
    def _draw_eye_movement_page(self, p: QPainter, rect: QRectF, pal: dict[str, str], is_dark: bool) -> None:
        blue = QColor(pal["blue"])
        cyan = QColor(pal["cyan"])
        green = QColor(pal["green"])
        dim = QColor(pal["text2"])

        active_zone, dwell = self._active_p2_zone()

        pad_x, pad_y = 20.0, 14.0
        scr = QRectF(rect.left() + pad_x, rect.top() + pad_y, rect.width() - pad_x * 2, rect.height() - pad_y * 2)
        p.setPen(QPen(QColor("#25304d") if is_dark else QColor("#cbd5e1"), 1.5))
        p.setBrush(QColor("#050812") if is_dark else QColor("#f8fafc"))
        p.drawRoundedRect(scr, 16, 16)

        gap = 10.0
        zw = (scr.width() - gap * 4) / 3.0
        zh = 74.0
        self._p2_zone_rects = {}
        for i, z in enumerate(("TL", "TM", "TR")):
            self._p2_zone_rects[z] = QRectF(scr.left() + gap + i * (zw + gap), scr.top() + gap, zw, zh)
        for i, z in enumerate(("BL", "BM", "BR")):
            self._p2_zone_rects[z] = QRectF(scr.left() + gap + i * (zw + gap), scr.bottom() - gap - zh, zw, zh)

        f_z = QFont(self.font())
        f_z.setPointSize(11)
        f_z.setBold(True)
        for z, zr in self._p2_zone_rects.items():
            is_act = z == active_zone
            path = QPainterPath()
            path.addRoundedRect(zr, 12, 12)
            p.fillPath(path, QColor("#14223b") if (is_act and is_dark) else (QColor("#0d1322") if is_dark else QColor("#ffffff")))

            if is_act:
                p.save()
                p.setClipPath(path)
                fh = zr.height() * dwell
                fr = QRectF(zr.left(), zr.bottom() - fh, zr.width(), fh)
                grad = QLinearGradient(fr.left(), fr.bottom(), fr.right(), fr.top())
                grad.setColorAt(0.0, QColor(blue.red(), blue.green(), blue.blue(), 145))
                grad.setColorAt(1.0, QColor(green.red(), green.green(), green.blue(), 75))
                p.fillRect(fr, grad)
                p.restore()
                p.setPen(QPen(green, 2.0))
                rr = QRectF(zr.right() - 30, zr.top() + 8, 20, 20)
                p.drawArc(rr, 90 * 16, int(-dwell * 360 * 16))
            else:
                p.setPen(QPen(QColor("#1e2740") if is_dark else QColor("#cbd5e1"), 1.0))
            p.drawPath(path)

            p.setFont(f_z)
            p.setPen(QColor("#ffffff") if (is_act and is_dark) else (blue if is_act else dim))
            p.drawText(zr, Qt.AlignmentFlag.AlignCenter, f"{z}  ·  {_ZONE_NAMES[z]}" if is_act else z)

        # Glowing gaze ray from center eyes -> active edge target
        cx, cy = scr.center().x(), scr.center().y() + 4.0
        target_pt = self._p2_zone_rects[active_zone].center()
        ray = QLinearGradient(cx, cy, target_pt.x(), target_pt.y())
        ray.setColorAt(0.0, QColor(cyan.red(), cyan.green(), cyan.blue(), 195))
        ray.setColorAt(1.0, QColor(green.red(), green.green(), green.blue(), 225))
        p.setPen(QPen(ray, 2.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(cx, cy), target_pt)

        # Holographic steady-head capsule holding our realistic fibrous-iris eyes
        halo = QRectF(cx - 118, cy - 52, 236, 98)
        p.setPen(QPen(QColor(24, 160, 248, 70), 1.2, Qt.PenStyle.DashLine))
        p.setBrush(QColor(12, 18, 34, 185) if is_dark else QColor(255, 255, 255, 215))
        p.drawRoundedRect(halo, 48, 48)

        _draw_realistic_eye(p, cx - 48.0, cy + 4.0, 35.0, 18.5, self._eye_x, self._eye_y, 0.0, blue, cyan, is_dark, side=-1.0)
        _draw_realistic_eye(p, cx + 48.0, cy + 4.0, 35.0, 18.5, self._eye_x, self._eye_y, 0.0, blue, cyan, is_dark, side=1.0)

        f_cap = QFont(self.font())
        f_cap.setPointSize(9.5)
        f_cap.setBold(True)
        p.setFont(f_cap)
        p.setPen(green)
        p.drawText(
            QRectF(scr.left() + 18, cy - 12, 220, 24),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            f"● Looking at {active_zone} ({_ZONE_NAMES[active_zone]})",
        )
        p.setPen(dim)
        p.drawText(
            QRectF(scr.right() - 240, cy - 12, 222, 24),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            "Head steady · Move eyes only",
        )

    # ── Page 3: Live Mini-Typing + Realistic Natural Blink-Hold Demo ──
    def _draw_typing_flow_page(self, p: QPainter, rect: QRectF, pal: dict[str, str], is_dark: bool) -> None:
        blue = QColor(pal["blue"])
        cyan = QColor(pal["cyan"])
        green = QColor(pal["green"])
        amber = QColor(pal["amber"])
        txt = QColor(pal["text"])
        dim = QColor(pal["text2"])
        card_bg = QColor("#0e1526") if is_dark else QColor("#ffffff")

        cyc = (self._t % 4.8) / 4.8
        # Smooth anatomical blink curve at cyc 0.17..0.27
        if 0.17 <= cyc <= 0.27:
            bt = (cyc - 0.17) / 0.10
            blink_closed = math.sin(bt * math.pi)
            blinking_demo = blink_closed > 0.35
        else:
            blink_closed = 0.0
            blinking_demo = False

        if cyc < 0.17:
            s1_fill = cyc / 0.34
        elif cyc <= 0.27:
            s1_fill = 0.50
        elif cyc < 0.44:
            s1_fill = min(1.0, 0.50 + (cyc - 0.27) / 0.17 * 0.50)
        else:
            s1_fill = 1.0

        s2_fill = 0.0 if cyc < 0.46 else min(1.0, (cyc - 0.46) / 0.34)
        typed_str = "he" if cyc >= 0.80 else "h"

        cap = QRectF(rect.left() + 24, rect.top() + 18, rect.width() - 48, 50)
        p.setPen(QPen(green if cyc >= 0.80 else (QColor("#25304d") if is_dark else QColor("#cbd5e1")), 1.5))
        p.setBrush(card_bg)
        p.drawRoundedRect(cap, 14, 14)

        f_out = QFont(self.font())
        f_out.setPointSize(16)
        f_out.setBold(True)
        p.setFont(f_out)
        p.setPen(txt)
        p.drawText(cap.adjusted(18, 0, -180, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, typed_str + " |")

        f_ch = QFont(self.font())
        f_ch.setPointSize(10)
        f_ch.setBold(True)
        for bx, word in ((cap.right() - 160, "hello"), (cap.right() - 82, "help")):
            chip = QRectF(bx, cap.top() + 11, 68, 28)
            p.setPen(QPen(green, 1.2))
            p.setBrush(QColor(65, 207, 110, 32))
            p.drawRoundedRect(chip, 14, 14)
            p.setFont(f_ch)
            p.setPen(green)
            p.drawText(chip, Qt.AlignmentFlag.AlignCenter, word)

        gap = 16.0
        y0 = cap.bottom() + 18.0
        ch = rect.bottom() - y0 - 18.0
        w_step = (rect.width() - 48 - gap * 2) / 3.0
        r1 = QRectF(rect.left() + 24, y0, w_step, ch)
        r2 = QRectF(r1.right() + gap, y0, w_step, ch)
        r3 = QRectF(r2.right() + gap, y0, w_step, ch)

        f_tag = QFont(self.font())
        f_tag.setPointSize(9)
        f_tag.setBold(True)

        for card, fill_p, badge, main_txt, accent in (
            (r1, s1_fill, "1. HOLD GROUP", "e   t   a\n\no   i", amber if blinking_demo else blue),
            (r2, s2_fill, "2. PICK LETTER", "e", green),
        ):
            path = QPainterPath()
            path.addRoundedRect(card, 16, 16)
            p.fillPath(path, card_bg)
            if fill_p > 0.02:
                p.save()
                p.setClipPath(path)
                fh = card.height() * fill_p
                fr = QRectF(card.left(), card.bottom() - fh, card.width(), fh)
                g = QLinearGradient(fr.left(), fr.bottom(), fr.right(), fr.top())
                g.setColorAt(0.0, QColor(accent.red(), accent.green(), accent.blue(), 125))
                g.setColorAt(1.0, QColor(green.red(), green.green(), green.blue(), 45))
                p.fillRect(fr, g)
                p.restore()
            p.setPen(QPen(accent if fill_p > 0.02 else QColor("#25304d"), 1.9 if fill_p > 0.02 else 1.2))
            p.drawPath(path)

            p.setFont(f_tag)
            p.setPen(accent)
            p.drawText(QRectF(card.left() + 14, card.top() + 12, card.width() - 28, 18), Qt.AlignmentFlag.AlignLeft, badge)

            if fill_p > 0.02:
                rr = QRectF(card.right() - 34, card.top() + 10, 22, 22)
                p.setPen(QPen(accent, 2.4))
                p.drawArc(rr, 90 * 16, int(-fill_p * 360 * 16))

            f_m = QFont(self.font())
            f_m.setPointSize(42 if len(main_txt) == 1 else 21)
            f_m.setBold(True)
            p.setFont(f_m)
            p.setPen(txt)
            p.drawText(card.adjusted(10, 34, -10, -14), Qt.AlignmentFlag.AlignCenter, main_txt)

        # Card 3: Realistic blinking almond eyes demonstrating Blink-Safe Dwell
        p3 = QPainterPath()
        p3.addRoundedRect(r3, 16, 16)
        p.fillPath(p3, card_bg)
        p.setPen(QPen(amber if blinking_demo else QColor("#25304d"), 1.9 if blinking_demo else 1.2))
        p.drawPath(p3)

        p.setFont(f_tag)
        p.setPen(amber)
        p.drawText(QRectF(r3.left() + 14, r3.top() + 12, r3.width() - 28, 18), Qt.AlignmentFlag.AlignLeft, "3. BLINK-SAFE")

        col_eye = amber if blinking_demo else blue
        _draw_realistic_eye(p, r3.center().x() - 38, r3.center().y() - 4, 27, 14.5, 0.0, 0.0, blink_closed, blue, cyan, is_dark, side=-1.0, outline_col=col_eye)
        _draw_realistic_eye(p, r3.center().x() + 38, r3.center().y() - 4, 27, 14.5, 0.0, 0.0, blink_closed, blue, cyan, is_dark, side=1.0, outline_col=col_eye)

        f_sm = QFont(self.font())
        f_sm.setPointSize(9.5)
        f_sm.setBold(True)
        p.setFont(f_sm)
        p.setPen(amber if blinking_demo else dim)
        msg = "● Blink held — progress safe!" if blinking_demo else "Natural blinks pause dwell\nwithout resetting progress"
        p.drawText(QRectF(r3.left() + 12, r3.bottom() - 54, r3.width() - 24, 42), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, msg)

    # ── Page 4: Smooth 5-Second Eyes-Closed Toggle + Gliding Middle/Top Header ──
    def _draw_modes_and_pause_page(self, p: QPainter, rect: QRectF, pal: dict[str, str], is_dark: bool) -> None:
        blue = QColor(pal["blue"])
        cyan = QColor(pal["cyan"])
        green = QColor(pal["green"])
        amber = QColor(pal["amber"])
        txt = QColor(pal["text"])
        dim = QColor(pal["text2"])
        card_bg = QColor("#0e1526") if is_dark else QColor("#ffffff")

        gap = 18.0
        cw = (rect.width() - gap * 3) * 0.5
        ch = rect.height() - 28.0
        left_r = QRectF(rect.left() + gap, rect.top() + 14, cw, ch)
        right_r = QRectF(left_r.right() + gap, rect.top() + 14, cw, ch)

        # Smooth 6.8s cycle:
        # 0.0..0.45s eyes gently close | 0.45..4.6s hold 5s ring | 4.6..5.2s eyes open & header glides! | 5.2..6.8s hold new mode
        period = 6.8
        cycle = self._t % period
        half_idx = int(self._t // period) % 2  # 0: Eye->Mouse, 1: Mouse->Eye

        if cycle < 0.45:
            closed_frac = _smoothstep(cycle / 0.45)
            hold_prog = 0.0
            switched = False
        elif cycle < 4.6:
            closed_frac = 1.0
            hold_prog = (cycle - 0.45) / 4.15
            switched = False
        elif cycle < 5.2:
            closed_frac = 1.0 - _smoothstep((cycle - 4.6) / 0.6)
            hold_prog = 1.0
            switched = True
        else:
            closed_frac = 0.0
            hold_prog = 1.0
            switched = True

        # Smooth header glide interpolation (0.0 = Middle Eye Mode, 1.0 = Top Mouse Mode)
        if not switched:
            mouse_mix = 1.0 if half_idx == 1 else 0.0
        else:
            t_slide = _smoothstep((cycle - 4.6) / 0.65)
            mouse_mix = (1.0 - t_slide) if half_idx == 1 else t_slide

        mode_is_mouse = mouse_mix > 0.5
        rem_num = max(1, 5 - int(hold_prog * 5))
        accent = amber if mode_is_mouse else green

        f_h = QFont(self.font())
        f_h.setPointSize(10.5)
        f_h.setBold(True)
        f_sm = QFont(self.font())
        f_sm.setPointSize(9)
        f_sm.setBold(True)

        # ── LEFT CARD: REALISTIC 5-SECOND EYES-CLOSED GESTURE ──
        p.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 155), 1.7))
        p.setBrush(card_bg)
        p.drawRoundedRect(left_r, 16, 16)

        p.setFont(f_h)
        p.setPen(accent)
        p.drawText(QRectF(left_r.left(), left_r.top() + 12, left_r.width(), 22), Qt.AlignmentFlag.AlignCenter, "5-SECOND EYES-CLOSED TOGGLE")

        ecx, ecy = left_r.center().x(), left_r.center().y() - 10
        rr = 76.0
        ring_r = QRectF(ecx - rr, ecy - rr, rr * 2, rr * 2)
        p.setPen(QPen(QColor("#1e2740") if is_dark else QColor("#cbd5e1"), 4.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(ring_r)
        if hold_prog > 0.01:
            p.setPen(QPen(accent, 4.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(ring_r, 90 * 16, int(-hold_prog * 360 * 16))

        _draw_realistic_eye(p, ecx - 31, ecy - 2, 24, 13, 0.0, 0.0, closed_frac, blue, cyan, is_dark, side=-1.0, outline_col=accent)
        _draw_realistic_eye(p, ecx + 31, ecy - 2, 24, 13, 0.0, 0.0, closed_frac, blue, cyan, is_dark, side=1.0, outline_col=accent)

        f_cd = QFont(self.font())
        f_cd.setPointSize(14)
        f_cd.setBold(True)
        p.setFont(f_cd)
        p.setPen(accent)
        cd_txt = "✓" if switched else (f"{rem_num}s" if hold_prog > 0.01 else "5s")
        p.drawText(QRectF(ecx - 40, ecy + 26, 80, 26), Qt.AlignmentFlag.AlignCenter, cd_txt)

        pill = QRectF(ecx - 128, left_r.bottom() - 62, 256, 28)
        p.setPen(QPen(accent, 1.3))
        p.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 34))
        p.drawRoundedRect(pill, 14, 14)
        p.setFont(f_sm)
        p.setPen(accent)
        p.drawText(
            pill,
            Qt.AlignmentFlag.AlignCenter,
            "○ Eyes Off · Mouse / Insights Mode" if mode_is_mouse else "● Eyes On · Hands-Free Eye Mode",
        )

        p.setFont(f_sm)
        p.setPen(dim)
        p.drawText(
            QRectF(left_r.left() + 14, left_r.bottom() - 28, left_r.width() - 28, 22),
            Qt.AlignmentFlag.AlignCenter,
            "Close eyes 5s to pause · Close 5s again to resume",
        )

        # ── RIGHT CARD: FLUID GLIDING MIDDLE ↔ TOP HEADER PREVIEW ──
        p.setPen(QPen(QColor(blue.red(), blue.green(), blue.blue(), 135), 1.5))
        p.setBrush(card_bg)
        p.drawRoundedRect(right_r, 16, 16)

        p.setFont(f_h)
        p.setPen(amber if mode_is_mouse else blue)
        p.drawText(
            QRectF(right_r.left(), right_r.top() + 12, right_r.width(), 22),
            Qt.AlignmentFlag.AlignCenter,
            "HEADER AT TOP (MOUSE / INSIGHTS)" if mode_is_mouse else "HEADER IN MIDDLE (EYE MODE)",
        )

        m = right_r.adjusted(22, 44, -22, -46)
        p.setPen(QPen(QColor("#25304d"), 1.2))
        p.setBrush(QColor("#050812") if is_dark else QColor("#f1f5f9"))
        p.drawRoundedRect(m, 12, 12)

        # Smoothly glide header from middle (m.center().y()-18) -> top (m.top()+6)!
        hdr_h = 34.0
        hdr_y_mid = m.center().y() - hdr_h * 0.5
        hdr_y_top = m.top() + 6.0
        hdr_y = hdr_y_mid + (hdr_y_top - hdr_y_mid) * mouse_mix

        # Top row cards smoothly glide down slightly when header moves to top!
        bh = 52.0
        bw = (m.width() - 24) / 3.0
        top_row_y = (m.top() + 6.0) + (hdr_h + 6.0) * mouse_mix
        for i, lbl in enumerate(("TL", "TM", "TR")):
            zr = QRectF(m.left() + 6 + i * (bw + 6), top_row_y, bw, bh)
            p.setPen(QPen(QColor(blue.red(), blue.green(), blue.blue(), int(220 - 110 * mouse_mix)), 1.3))
            p.setBrush(QColor("#111d36") if is_dark else QColor("#dbeafe"))
            p.drawRoundedRect(zr, 7, 7)
            p.setFont(f_sm)
            p.setPen(txt)
            p.drawText(zr, Qt.AlignmentFlag.AlignCenter, lbl)

        # Bottom row stays cleanly anchored at bottom edge
        for i, lbl in enumerate(("BL", "BM", "BR")):
            zr = QRectF(m.left() + 6 + i * (bw + 6), m.bottom() - 6 - bh, bw, bh)
            p.setPen(QPen(QColor(blue.red(), blue.green(), blue.blue(), int(220 - 110 * mouse_mix)), 1.3))
            p.setBrush(QColor("#111d36") if is_dark else QColor("#dbeafe"))
            p.drawRoundedRect(zr, 7, 7)
            p.setFont(f_sm)
            p.setPen(txt)
            p.drawText(zr, Qt.AlignmentFlag.AlignCenter, lbl)

        # Gliding Header bar itself!
        hdr_r = QRectF(m.left() + 6, hdr_y, m.width() - 12, hdr_h)
        p.setPen(QPen(accent, 1.6))
        p.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 42))
        p.drawRoundedRect(hdr_r, 8, 8)
        p.setFont(f_sm)
        p.setPen(accent)
        p.drawText(
            hdr_r,
            Qt.AlignmentFlag.AlignCenter,
            "Header · Text Box · Controls (Top)" if mode_is_mouse else "Header · Text Box · Controls (Middle)",
        )

        p.setFont(f_sm)
        p.setPen(dim)
        p.drawText(
            QRectF(right_r.left() + 14, right_r.bottom() - 34, right_r.width() - 28, 24),
            Qt.AlignmentFlag.AlignCenter,
            "Header glides automatically between Middle & Top",
        )


class OnboardingOverlay(QWidget):
    """Studio-grade 4-page interactive animated startup guide with 'Do not show again'."""

    finished = Signal(bool)

    def __init__(self, parent: QWidget, theme: str = "dark") -> None:
        super().__init__(parent)
        self._theme = theme
        self._page = 0
        self._step_btns: list[QPushButton] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 24, 32, 24)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = QFrame()
        card.setObjectName("HeroCard")
        card.setMaximumWidth(980)
        card.setMinimumWidth(840)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(32, 24, 32, 24)
        cl.setSpacing(14)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        for idx, (step_lbl, _, _) in enumerate(_PAGES):
            btn = QPushButton(step_lbl)
            btn.setObjectName("PillNavBtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, i=idx: self._go_page(i))
            self._step_btns.append(btn)
            top_row.addWidget(btn)
        top_row.addStretch(1)

        self.btn_skip = QPushButton("Skip")
        self.btn_skip.setObjectName("GhostBtn")
        self.btn_skip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_skip.clicked.connect(self._finish)
        top_row.addWidget(self.btn_skip)
        cl.addLayout(top_row)

        self.title_lbl = QLabel("")
        self.title_lbl.setObjectName("PageTitle")
        self.desc_lbl = QLabel("")
        self.desc_lbl.setObjectName("PageSubtitle")
        self.desc_lbl.setWordWrap(True)
        cl.addWidget(self.title_lbl)
        cl.addWidget(self.desc_lbl)

        self.visual = _GuideIllustration(theme=theme)
        cl.addWidget(self.visual, 1)

        bot = QHBoxLayout()
        bot.setSpacing(12)

        self.chk_dont_show = QCheckBox("Do not show again on startup")
        self.chk_dont_show.setCursor(Qt.CursorShape.PointingHandCursor)
        bot.addWidget(self.chk_dont_show)

        bot.addStretch(1)

        self.btn_back = QPushButton("← Back")
        self.btn_back.setObjectName("GhostBtn")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_back.clicked.connect(self._prev_page)

        self.btn_next = QPushButton("Next  →")
        self.btn_next.setObjectName("GradientBtn")
        self.btn_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next.clicked.connect(self._next_page)

        bot.addWidget(self.btn_back)
        bot.addWidget(self.btn_next)
        cl.addLayout(bot)

        outer.addWidget(card)
        self._refresh_page()

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        bg = QColor(4, 6, 13, 246) if self._theme != "light" else QColor(236, 241, 250, 248)
        p.fillRect(self.rect(), bg)

    def start(self) -> None:
        self._page = 0
        self._refresh_page()
        if self.parentWidget() is not None:
            self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()

    def set_page_for_preview(self, idx: int) -> None:
        self._page = max(0, min(len(_PAGES) - 1, idx))
        self._refresh_page()

    def _go_page(self, idx: int) -> None:
        self._page = max(0, min(len(_PAGES) - 1, idx))
        self._refresh_page()

    def _refresh_page(self) -> None:
        _, title, desc = _PAGES[self._page]
        self.title_lbl.setText(title)
        self.desc_lbl.setText(desc)
        self.visual.set_page(self._page)

        self.btn_back.setVisible(self._page > 0)
        is_last = self._page == len(_PAGES) - 1
        self.btn_next.setText("Start  →" if is_last else "Next  →")

        for i, btn in enumerate(self._step_btns):
            btn.setProperty("active", i == self._page)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _prev_page(self) -> None:
        if self._page > 0:
            self._page -= 1
            self._refresh_page()

    def _next_page(self) -> None:
        if self._page < len(_PAGES) - 1:
            self._page += 1
            self._refresh_page()
        else:
            self._finish()

    def _finish(self) -> None:
        self.visual.stop()
        self.hide()
        self.finished.emit(self.chk_dont_show.isChecked())
