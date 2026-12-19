"""
Futuristic Custom PySide6 Controls — OptiType v8.0
==================================================
- ToggleSwitch: Animated pill switch with brand cyan-to-green glow
- SegmentedControl: Sleek floating pill selector (replaces clunky dropdowns)
- BiometricScannerWidget: Animated futuristic eye-tracking telemetry ring
- GazeZoneCard: Spatial frosted-glass card with radial spotlight, corner brackets,
                liquid dwell rise, and circular radial progress arc
- CameraHudWidget: Sleek compact live Face + L/R eye pill strip
- AsyncWorker: Generic non-blocking QThread runner
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QThread, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from optitype.ui.theme import get_palette


def rgb_array_to_pixmap(rgb: np.ndarray, target_w: int, target_h: int) -> QPixmap:
    if rgb is None or rgb.size == 0:
        return QPixmap()
    if not rgb.flags["C_CONTIGUOUS"]:
        rgb = np.ascontiguousarray(rgb)
    h, w, ch = rgb.shape
    img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img).scaled(
        target_w,
        target_h,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )


class ToggleSwitch(QWidget):
    """Sleek modern pill toggle switch replacing standard square checkboxes."""

    toggled = Signal(bool)

    def __init__(self, checked: bool = False, parent: Any = None) -> None:
        super().__init__(parent)
        self._checked = bool(checked)
        self.setFixedSize(46, 26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, val: bool) -> None:
        val = bool(val)
        if val != self._checked:
            self._checked = val
            self.update()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._checked = not self._checked
            self.update()
            self.toggled.emit(self._checked)
        super().mousePressEvent(event)

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(1, 1, self.width() - 2, self.height() - 2)
        if self._checked:
            grad = QLinearGradient(r.left(), 0, r.right(), 0)
            grad.setColorAt(0.0, QColor("#18a0f8"))
            grad.setColorAt(1.0, QColor("#41cf6e"))
            p.setBrush(grad)
            p.setPen(Qt.PenStyle.NoPen)
        else:
            p.setBrush(QColor("#1a2238"))
            p.setPen(QPen(QColor("#2e3c60"), 1.2))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)

        # Thumb
        knob_d = r.height() - 6
        kx = r.right() - knob_d - 3 if self._checked else r.left() + 3
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QRectF(kx, r.top() + 3, knob_d, knob_d))


class SegmentedControl(QFrame):
    """Floating pill segmented selector for crisp single-click choices."""

    selection_changed = Signal(object)

    def __init__(self, options: list[tuple[str, Any]] | None = None, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        self._lay = QHBoxLayout(self)
        self._lay.setContentsMargins(4, 4, 4, 4)
        self._lay.setSpacing(4)
        self._buttons: list[tuple[QPushButton, Any]] = []
        self._value: Any = None
        if options:
            self.set_options(options)

    def set_options(self, options: list[tuple[str, Any]], current: Any = None) -> None:
        while self._lay.count():
            item = self._lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._buttons.clear()
        for label, val in options:
            btn = QPushButton(label)
            btn.setObjectName("PillNavBtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, v=val: self._select(v, emit=True))
            self._lay.addWidget(btn, 1)
            self._buttons.append((btn, val))
        if current is not None:
            self.set_value(current)
        elif options:
            self.set_value(options[0][1])

    def value(self) -> Any:
        return self._value

    def set_value(self, val: Any) -> None:
        self._select(val, emit=False)

    def _select(self, val: Any, emit: bool) -> None:
        self._value = val
        for btn, bval in self._buttons:
            btn.setProperty("active", bval == val)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if emit:
            self.selection_changed.emit(val)


class BiometricScannerWidget(QWidget):
    """
    Futuristic animated biometric eye-tracking centerpiece for the Home Launchpad.
    Displays concentric glowing telemetry rings, rotating scanner arcs, live circular
    webcam preview (or glowing neural iris when camera is offline), and live gaze vector.
    """

    def __init__(self, theme: str = "dark", parent: Any = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._angle = 0.0
        self._face_pm: QPixmap | None = None
        self._face_ok = False
        self._blinking = False
        self._fps = 0.0
        self._zone: str | None = None
        self._conf = 0.0
        self.setFixedSize(230, 230)

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._step)
        self._timer.start()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def _step(self) -> None:
        self._angle = (self._angle + 1.4) % 360.0
        if self.isVisible():
            self.update()

    def update_telemetry(
        self,
        face_rgb: np.ndarray | None,
        face_detected: bool,
        is_blinking: bool,
        fps: float,
    ) -> None:
        self._face_ok = face_detected
        self._blinking = is_blinking
        self._fps = fps
        if face_rgb is not None:
            self._face_pm = rgb_array_to_pixmap(face_rgb, 148, 148)
        self.update()

    def update_gaze(self, zone: str | None, conf: float) -> None:
        self._zone = zone
        self._conf = conf

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx, cy = self.width() / 2.0, self.height() / 2.0
        blue = QColor("#18a0f8")
        cyan = QColor("#22d3ee")
        green = QColor("#41cf6e")
        amber = QColor("#facc15")

        # Soft outer radial glow
        glow = QRadialGradient(cx, cy, 114)
        glow.setColorAt(0.0, QColor(24, 160, 248, 52))
        glow.setColorAt(0.65, QColor(65, 207, 110, 22))
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(glow)
        p.drawEllipse(QPointF(cx, cy), 114, 114)

        # Outer dashed perimeter ring
        ring_r = 104.0
        outer_pen = QPen(QColor(24, 160, 248, 70), 1.4, Qt.PenStyle.DashLine)
        p.setPen(outer_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), ring_r, ring_r)

        # Rotating twin cyan/green scanner arcs
        arc_rect = QRectF(cx - 94, cy - 94, 188, 188)
        p.setPen(QPen(blue, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(arc_rect, int(self._angle * 16), 72 * 16)
        p.setPen(QPen(green, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(arc_rect, int((self._angle + 180) * 16), 62 * 16)

        # Inner counter-rotating reticle arc
        inner_arc = QRectF(cx - 82, cy - 82, 164, 164)
        p.setPen(QPen(QColor(34, 211, 238, 130), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(inner_arc, int((-self._angle * 1.4) * 16), 100 * 16)
        p.drawArc(inner_arc, int((-self._angle * 1.4 + 180) * 16), 75 * 16)

        # Central circular aperture (live webcam OR futuristic stylized iris)
        core_r = 70.0
        core_rect = QRectF(cx - core_r, cy - core_r, core_r * 2, core_r * 2)
        clip = QPainterPath()
        clip.addEllipse(core_rect)
        p.save()
        p.setClipPath(clip)

        if self._face_pm is not None and not self._face_pm.isNull():
            p.drawPixmap(core_rect.toRect(), self._face_pm)
            # Subtle biometric cyan tint overlay
            p.fillRect(core_rect, QColor(10, 22, 42, 40))
        else:
            # Stylized glowing futuristic iris centerpiece
            iris_bg = QRadialGradient(cx, cy, core_r)
            iris_bg.setColorAt(0.0, QColor("#071428"))
            iris_bg.setColorAt(0.55, QColor("#0d284d"))
            iris_bg.setColorAt(1.0, QColor("#050914"))
            p.fillRect(core_rect, iris_bg)

            # Iris fiber ring
            iris_grad = QRadialGradient(cx - 10, cy - 10, 44)
            iris_grad.setColorAt(0.0, cyan)
            iris_grad.setColorAt(0.55, blue)
            iris_grad.setColorAt(1.0, QColor("#082b59"))
            p.setPen(QPen(QColor(65, 207, 110, 140), 1.5))
            p.setBrush(iris_grad)
            p.drawEllipse(QPointF(cx, cy), 40, 40)

            # Pupil + specular highlight
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#050812"))
            p.drawEllipse(QPointF(cx, cy), 17, 17)
            p.setBrush(QColor(255, 255, 255, 210))
            p.drawEllipse(QPointF(cx + 10, cy - 10), 6, 6)
            p.setBrush(QColor(34, 211, 238, 160))
            p.drawEllipse(QPointF(cx - 8, cy + 8), 3, 3)

        p.restore()

        # Core aperture crisp border colored by tracking state
        lock_col = amber if self._blinking else (green if self._face_ok else blue)
        p.setPen(QPen(lock_col, 2.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(core_rect)

        # Tiny telemetry pill at bottom of ring
        pill = QRectF(cx - 74, self.height() - 28, 148, 22)
        p.setPen(QPen(lock_col, 1.0))
        p.setBrush(QColor(8, 12, 22, 230))
        p.drawRoundedRect(pill, 11, 11)
        f = QFont(self.font())
        f.setPointSize(8)
        f.setBold(True)
        p.setFont(f)
        p.setPen(lock_col)
        if self._face_ok:
            label = f"● LOCKED · {self._fps:.0f} FPS"
        else:
            label = "● READY · TRACKING"
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter, label)


class MiniEyeIndicator(QWidget):
    """Compact 34px live biometric circular lens showing camera/face/blink lock cleanly."""

    def __init__(self, size: int = 34, parent: Any = None) -> None:
        super().__init__(parent)
        self._size = size
        self._face_pm: QPixmap | None = None
        self._face_ok = False
        self._blinking = False
        self._fps = 0.0
        self.setFixedSize(size, size)

    def update_telemetry(
        self,
        face_rgb: np.ndarray | None,
        face_detected: bool,
        is_blinking: bool,
        fps: float,
    ) -> None:
        self._face_ok = face_detected
        self._blinking = is_blinking
        self._fps = fps
        if face_rgb is not None:
            self._face_pm = rgb_array_to_pixmap(face_rgb, self._size, self._size)
        self.update()

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(2.0, 2.0, self.width() - 4.0, self.height() - 4.0)
        cx, cy = r.center().x(), r.center().y()

        clip = QPainterPath()
        clip.addEllipse(r)
        p.save()
        p.setClipPath(clip)
        if self._face_pm is not None and not self._face_pm.isNull():
            p.drawPixmap(r.toRect(), self._face_pm)
        else:
            bg = QRadialGradient(cx, cy, r.width() * 0.6)
            bg.setColorAt(0.0, QColor("#10325c"))
            bg.setColorAt(1.0, QColor("#060b16"))
            p.fillRect(r, bg)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#18a0f8"))
            p.drawEllipse(QPointF(cx, cy), r.width() * 0.28, r.height() * 0.28)
            p.setBrush(QColor("#05070e"))
            p.drawEllipse(QPointF(cx, cy), r.width() * 0.13, r.height() * 0.13)
            p.setBrush(QColor(255, 255, 255, 200))
            p.drawEllipse(QPointF(cx + 3, cy - 3), 2.2, 2.2)
        p.restore()

        ring_col = (
            QColor("#facc15")
            if self._blinking
            else (QColor("#41cf6e") if self._face_ok else QColor("#18a0f8"))
        )
        p.setPen(QPen(ring_col, 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(r)


class GazeZoneCard(QFrame):
    """
    Calm, minimalist spatial frosted-glass gaze card:
    - Serene borderless-feeling glass at rest (zero visual clutter)
    - Luminous spotlight, rising liquid fill, and radial dwell ring only while gazing/hovering
    - Supports calm dimmed state during hands-free Rest Mode
    """

    clicked = Signal(str)

    def __init__(
        self,
        zone_id: str,
        theme: str = "dark",
        translucent: bool = False,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.zone_id = zone_id
        self._theme = theme
        self._translucent = translucent
        self._title = ""
        self._subtitle = ""
        self._items: list[str] = []
        self._accent = "primary"
        self._hovered = False
        self._mouse_hover = False
        self._dimmed = False
        self._progress = 0.0

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(140, 56)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_translucent(self, translucent: bool) -> None:
        self._translucent = translucent
        self.update()

    def set_dimmed(self, dimmed: bool) -> None:
        if dimmed != self._dimmed:
            self._dimmed = dimmed
            self.update()

    def set_content(
        self,
        title: str = "",
        subtitle: str = "",
        items: list[str] | None = None,
        accent: str = "primary",
    ) -> None:
        self._title = title
        self._subtitle = subtitle
        self._items = list(items) if items else []
        self._accent = accent
        self.update()

    def set_gaze_state(self, hovered: bool, progress: float = 0.0) -> None:
        progress = max(0.0, min(1.0, float(progress)))
        if hovered != self._hovered or abs(progress - self._progress) > 0.008:
            self._hovered = hovered
            self._progress = progress if hovered else 0.0
            self.update()

    def enterEvent(self, event: Any) -> None:
        self._mouse_hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._mouse_hover = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.zone_id)
        super().mousePressEvent(event)

    def _accent_color(self, palette: dict[str, str]) -> QColor:
        mapping = {
            "primary": palette["blue"],
            "success": palette["green"],
            "warning": palette["amber"],
            "danger": palette["red"],
            "muted": palette["cyan"],
        }
        return QColor(mapping.get(self._accent, palette["blue"]))

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        p = get_palette(self._theme)
        is_dark = self._theme != "light"
        accent = self._accent_color(p)
        active = (self._hovered or self._mouse_hover) and not self._dimmed

        rect = QRectF(self.rect()).adjusted(2.5, 2.5, -2.5, -2.5)
        radius = 22.0
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)

        # 1. Serene frosted glass surface
        bg = QColor(p["surface_hover"] if active else p["card"])
        if self._dimmed:
            bg.setAlpha(90 if is_dark else 110)
        elif self._translucent:
            bg.setAlpha(196 if active else 148)
        else:
            bg.setAlpha(230 if active else 192)
        painter.fillPath(path, bg)

        # 2. Inner radial glow & rising liquid dwell fill (ONLY when active!)
        painter.save()
        painter.setClipPath(path)

        if active:
            spot = QRadialGradient(rect.center().x(), rect.top() + rect.height() * 0.35, rect.width() * 0.72)
            c_spot = QColor(accent)
            c_spot.setAlpha(52 if is_dark else 32)
            spot.setColorAt(0.0, c_spot)
            spot.setColorAt(1.0, QColor(accent.red(), accent.green(), accent.blue(), 0))
            painter.fillRect(rect, spot)

        if self._hovered and self._progress > 0.01 and not self._dimmed:
            fill_h = rect.height() * self._progress
            fill_rect = QRectF(rect.left(), rect.bottom() - fill_h, rect.width(), fill_h)
            grad = QLinearGradient(fill_rect.left(), fill_rect.bottom(), fill_rect.right(), fill_rect.top())
            c1 = QColor(accent)
            c1.setAlpha(128)
            c2 = QColor(p["green"] if self._accent == "primary" else accent.name())
            c2.setAlpha(46)
            grad.setColorAt(0.0, c1)
            grad.setColorAt(1.0, c2)
            painter.fillRect(fill_rect, grad)

            crest_grad = QLinearGradient(rect.left(), 0, rect.right(), 0)
            crest_grad.setColorAt(0.0, accent)
            crest_grad.setColorAt(1.0, QColor(p["green"]))
            painter.setPen(QPen(crest_grad, 2.2))
            y_crest = int(rect.bottom() - fill_h)
            painter.drawLine(int(rect.left()), y_crest, int(rect.right()), y_crest)

        # Whisper-light top sheen
        if not self._dimmed:
            sheen = QLinearGradient(0, rect.top(), 0, rect.top() + 32)
            sheen.setColorAt(0.0, QColor(255, 255, 255, 13 if is_dark else 40))
            sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.fillRect(QRectF(rect.left(), rect.top(), rect.width(), 32), sheen)
        painter.restore()

        # 3. Refined border
        if active:
            bgrad = QLinearGradient(rect.left(), rect.top(), rect.right(), rect.bottom())
            bgrad.setColorAt(0.0, accent)
            bgrad.setColorAt(1.0, QColor(p["green"]))
            painter.setPen(QPen(bgrad, 2.0))
        else:
            bcol = QColor(p["border_light"] if self._translucent else p["border"])
            bcol.setAlpha(95 if self._dimmed else (175 if is_dark else 210))
            painter.setPen(QPen(bcol, 1.05))
        painter.drawPath(path)

        # 4. Circular radial dwell ring (ONLY visible while actively dwelling!)
        if self._hovered and self._progress > 0.01 and not self._dimmed:
            rr = QRectF(rect.right() - 44, rect.top() + 14, 28, 28)
            painter.setPen(QPen(QColor(p["border_light"]), 2.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(rr)
            painter.setPen(QPen(accent, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(rr, 90 * 16, int(-self._progress * 360 * 16))
            pf = QFont(self.font())
            pf.setPointSize(7)
            pf.setBold(True)
            painter.setFont(pf)
            painter.setPen(QColor("#ffffff") if is_dark else QColor(p["text"]))
            painter.drawText(rr, Qt.AlignmentFlag.AlignCenter, f"{int(self._progress * 100)}")

        # 5. Clean, centered, high-contrast typography
        compact_card = rect.height() < 90
        pad_y = 8 if compact_card else 20
        inner = rect.adjusted(16, pad_y, -16, -pad_y)
        text_col = QColor("#ffffff") if (active and is_dark) else QColor(p["text"])
        sub_col = QColor(p["text2"])
        if self._dimmed:
            text_col.setAlpha(60)
            sub_col.setAlpha(50)

        if self._items:
            rows = [self._items[:3], self._items[3:]] if len(self._items) > 3 else [self._items]
            row_h = inner.height() / max(1, len(rows))
            for ri, row in enumerate(rows):
                col_w = inner.width() / max(1, len(row))
                for ci, item in enumerate(row):
                    cell = QRectF(inner.left() + ci * col_w, inner.top() + ri * row_h, col_w, row_h)
                    f = QFont(self.font())
                    is_single = len(item) <= 2
                    f.setPointSize(32 if is_single else 13)
                    f.setBold(True)
                    painter.setFont(f)
                    if self._dimmed:
                        painter.setPen(text_col)
                    elif not is_single:
                        painter.setPen(accent if active else sub_col)
                    else:
                        painter.setPen(text_col)
                    painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, item)
        else:
            has_sub = bool(self._subtitle) and not compact_card
            if has_sub:
                title_rect = QRectF(inner.left(), inner.top() + inner.height() * 0.16, inner.width(), inner.height() * 0.44)
            else:
                title_rect = inner
            f = QFont(self.font())
            if compact_card:
                f.setPointSize(14)
            elif len(self._title) <= 2:
                f.setPointSize(50)
            elif len(self._title) <= 12:
                f.setPointSize(24)
            else:
                f.setPointSize(19)
            f.setBold(True)
            painter.setFont(f)
            if self._dimmed:
                painter.setPen(text_col)
            elif self._accent in ("warning", "danger") or (self._accent == "success" and len(self._title) > 2):
                painter.setPen(accent)
            else:
                painter.setPen(text_col)
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, self._title)

            if has_sub:
                sf = QFont(self.font())
                sf.setPointSize(11)
                painter.setFont(sf)
                painter.setPen(sub_col)
                sub_rect = QRectF(
                    inner.left(),
                    inner.top() + inner.height() * 0.62,
                    inner.width(),
                    inner.height() * 0.30,
                )
                painter.drawText(
                    sub_rect,
                    Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                    self._subtitle,
                )


class CameraHudWidget(QFrame):
    """Sleek rounded-pill live Face + Left/Right eye tracker mini-HUD."""

    def __init__(self, compact: bool = False, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 10, 6)
        layout.setSpacing(8)

        face_w, face_h = (74, 54) if compact else (90, 66)
        eye_w, eye_h = (68, 40) if compact else (84, 48)
        self._face_size = (face_w, face_h)
        self._eye_size = (eye_w, eye_h)

        self.face_lbl = QLabel("CAM")
        self.face_lbl.setFixedSize(face_w, face_h)
        self.face_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.face_lbl.setStyleSheet("border-radius: 9px; background: #05070e; color: #5d688a; font-size: 10px; font-weight: 700;")
        layout.addWidget(self.face_lbl)

        if not compact:
            eyes_col = QVBoxLayout()
            eyes_col.setSpacing(3)
            eye_row = QHBoxLayout()
            eye_row.setSpacing(6)

            self.left_eye_lbl = QLabel("L EYE")
            self.left_eye_lbl.setFixedSize(eye_w, eye_h)
            self.left_eye_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.left_eye_lbl.setStyleSheet("border-radius: 7px; background: #05070e; color: #5d688a; font-size: 9px; font-weight: 700;")

            self.right_eye_lbl = QLabel("R EYE")
            self.right_eye_lbl.setFixedSize(eye_w, eye_h)
            self.right_eye_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.right_eye_lbl.setStyleSheet("border-radius: 7px; background: #05070e; color: #5d688a; font-size: 9px; font-weight: 700;")

            eye_row.addWidget(self.left_eye_lbl)
            eye_row.addWidget(self.right_eye_lbl)
            eyes_col.addLayout(eye_row)

            self.status_lbl = QLabel("● Awaiting face lock")
            self.status_lbl.setStyleSheet("font-size: 10.5px; color: #9aa6c4; font-weight: 600;")
            eyes_col.addWidget(self.status_lbl)
            layout.addLayout(eyes_col)
        else:
            self.left_eye_lbl = None
            self.right_eye_lbl = None
            self.status_lbl = QLabel("● Ready")
            self.status_lbl.setStyleSheet("font-size: 10.5px; color: #9aa6c4; font-weight: 600;")
            layout.addWidget(self.status_lbl)

    def update_frame(
        self,
        face_rgb: np.ndarray | None,
        left_rgb: np.ndarray | None,
        right_rgb: np.ndarray | None,
        face_detected: bool,
        is_blinking: bool,
        fps: float,
    ) -> None:
        if face_rgb is not None:
            pm = rgb_array_to_pixmap(face_rgb, *self._face_size)
            if not pm.isNull():
                self.face_lbl.setPixmap(pm)

        if self.left_eye_lbl is not None and left_rgb is not None:
            pm = rgb_array_to_pixmap(left_rgb, *self._eye_size)
            if not pm.isNull():
                self.left_eye_lbl.setPixmap(pm)

        if self.right_eye_lbl is not None and right_rgb is not None:
            pm = rgb_array_to_pixmap(right_rgb, *self._eye_size)
            if not pm.isNull():
                self.right_eye_lbl.setPixmap(pm)

        if not face_detected:
            self.status_lbl.setText(f"● No face  ·  {fps:.0f} FPS")
            self.status_lbl.setStyleSheet("font-size: 10.5px; color: #f87171; font-weight: 700;")
        elif is_blinking:
            self.status_lbl.setText(f"● Blink hold  ·  {fps:.0f} FPS")
            self.status_lbl.setStyleSheet("font-size: 10.5px; color: #facc15; font-weight: 700;")
        else:
            self.status_lbl.setText(f"● Face locked  ·  {fps:.0f} FPS")
            self.status_lbl.setStyleSheet("font-size: 10.5px; color: #41cf6e; font-weight: 700;")


class EyeHoldHud(QWidget):
    """
    Translucent floating center HUD displayed while holding eyes closed for 5 seconds
    to toggle between Eye Control Mode (Eyes On) and Mouse Mode (Eyes Off).
    """

    def __init__(self, parent: Any = None, theme: str = "dark") -> None:
        super().__init__(parent)
        self._theme = theme
        self._progress = 0.0
        self._remaining = 5
        self._title = ""
        self._subtitle = ""
        self._accent = "#facc15"
        self._flash_mode = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFixedSize(360, 148)
        self.hide()

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self.hide)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def show_progress(self, progress: float, remaining_sec: float, will_pause: bool) -> None:
        self._flash_timer.stop()
        self._flash_mode = False
        self._progress = max(0.0, min(1.0, progress))
        self._remaining = max(1, int(math.ceil(remaining_sec)))
        if will_pause:
            self._title = "Pausing Eye Control..."
            self._subtitle = "Keep eyes closed for Mouse Mode"
            self._accent = "#facc15"
        else:
            self._title = "Resuming Eye Control..."
            self._subtitle = "Keep eyes closed for Eye Mode"
            self._accent = "#41cf6e"
        self._recenter()
        if not self.isVisible():
            self.show()
        self.raise_()
        self.update()

    def show_toggled(self, eyes_now_on: bool) -> None:
        self._flash_mode = True
        self._progress = 1.0
        self._remaining = 0
        if eyes_now_on:
            self._title = "● Eye Mode Active"
            self._subtitle = "Hands-free eye tracking resumed"
            self._accent = "#41cf6e"
        else:
            self._title = "○ Mouse Mode Active"
            self._subtitle = "Eye tracking paused — close eyes 5s to resume"
            self._accent = "#facc15"
        self._recenter()
        self.show()
        self.raise_()
        self.update()
        self._flash_timer.start(1600)

    def hide_progress(self) -> None:
        if not self._flash_mode and self.isVisible():
            self.hide()

    def _recenter(self) -> None:
        parent = self.parentWidget()
        if parent is not None:
            self.move(
                (parent.width() - self.width()) // 2,
                (parent.height() - self.height()) // 2,
            )

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        is_dark = self._theme != "light"
        accent = QColor(self._accent)
        rect = QRectF(2, 2, self.width() - 4, self.height() - 4)

        bg = QColor(8, 12, 24, 238) if is_dark else QColor(255, 255, 255, 244)
        p.setPen(QPen(accent, 1.8))
        p.setBrush(bg)
        p.drawRoundedRect(rect, 20, 20)

        # Left circular progress ring
        rcx, rcy, rr = 58.0, rect.center().y(), 32.0
        ring_r = QRectF(rcx - rr, rcy - rr, rr * 2, rr * 2)
        p.setPen(QPen(QColor("#1e2740") if is_dark else QColor("#cbd5e1"), 4.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(ring_r)
        p.setPen(QPen(accent, 4.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(ring_r, 90 * 16, int(-self._progress * 360 * 16))

        f_num = QFont(self.font())
        f_num.setPointSize(16 if self._flash_mode else 20)
        f_num.setBold(True)
        p.setFont(f_num)
        p.setPen(accent)
        p.drawText(ring_r, Qt.AlignmentFlag.AlignCenter, "✓" if self._flash_mode else str(self._remaining))

        # Right status text
        txt_r = QRectF(108, rect.top() + 34, rect.width() - 124, 34)
        f_t = QFont(self.font())
        f_t.setPointSize(14)
        f_t.setBold(True)
        p.setFont(f_t)
        p.setPen(QColor("#eef2ff") if is_dark else QColor("#111827"))
        p.drawText(txt_r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._title)

        sub_r = QRectF(108, rect.top() + 72, rect.width() - 124, 40)
        f_s = QFont(self.font())
        f_s.setPointSize(10.5)
        p.setFont(f_s)
        p.setPen(QColor("#9aa6c4") if is_dark else QColor("#4b5675"))
        p.drawText(sub_r, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap, self._subtitle)


class AsyncWorker(QThread):
    """Generic background QThread worker."""

    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            res = self._fn(*self._args, **self._kwargs)
            self.completed.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))
