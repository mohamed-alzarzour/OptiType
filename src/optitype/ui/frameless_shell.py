"""
Custom Frameless Glass Window Shell — OptiType v8.0
===================================================
Replaces the native OS/Debian window frame with a custom-designed
rounded obsidian-glass window featuring:
- Luminous cyan-to-green 1px perimeter border & subtle ambient aurora backdrop
- Subtle neural dot-grid texture
- Wayland + X11 + Windows compatible drag-to-move (`startSystemMove`)
  and 8-direction edge/corner resize (`startSystemResize`)
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QPoint, QRectF
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QMainWindow, QWidget

from optitype.ui.theme import get_palette

_EDGE_MARGIN = 7


class AmbientShellWidget(QWidget):
    """Root container painting the custom rounded window frame, aurora glows, and dot grid."""

    def __init__(self, theme: str = "dark", parent: Any = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._maximized = False

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_maximized_style(self, is_max: bool) -> None:
        self._maximized = is_max
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        p = get_palette(self._theme)
        is_dark = self._theme != "light"
        radius = 0.0 if self._maximized else 18.0
        rect = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)

        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        painter.save()
        painter.setClipPath(path)

        # 1. Base deep gradient fill
        base_grad = QLinearGradient(0, 0, rect.width(), rect.height())
        if is_dark:
            base_grad.setColorAt(0.0, QColor("#04060d"))
            base_grad.setColorAt(0.5, QColor("#070b15"))
            base_grad.setColorAt(1.0, QColor("#050912"))
        else:
            base_grad.setColorAt(0.0, QColor("#edf2fb"))
            base_grad.setColorAt(1.0, QColor("#e6edf9"))
        painter.fillPath(path, base_grad)

        # 2. Whisper-soft brand aurora glows (Electric Blue top-left, Bio-Green bottom-right)
        g1 = QRadialGradient(rect.width() * 0.14, rect.height() * 0.10, rect.width() * 0.42)
        g1.setColorAt(0.0, QColor(24, 160, 248, 28 if is_dark else 20))
        g1.setColorAt(1.0, QColor(24, 160, 248, 0))
        painter.fillRect(rect, g1)

        g2 = QRadialGradient(rect.width() * 0.88, rect.height() * 0.90, rect.width() * 0.38)
        g2.setColorAt(0.0, QColor(65, 207, 110, 20 if is_dark else 16))
        g2.setColorAt(1.0, QColor(65, 207, 110, 0))
        painter.fillRect(rect, g2)

        # 3. Top luminous accent hairline
        top_line = QLinearGradient(rect.left() + 100, 0, rect.right() - 100, 0)
        top_line.setColorAt(0.0, QColor(24, 160, 248, 0))
        top_line.setColorAt(0.35, QColor(24, 160, 248, 150))
        top_line.setColorAt(0.65, QColor(65, 207, 110, 150))
        top_line.setColorAt(1.0, QColor(65, 207, 110, 0))
        painter.setPen(QPen(top_line, 1.8))
        painter.drawLine(int(rect.left() + 80), int(rect.top() + 1), int(rect.right() - 80), int(rect.top() + 1))

        painter.restore()

        # 4. Custom sculpted outer perimeter border (replaces native OS window chrome)
        if not self._maximized:
            border_grad = QLinearGradient(0, 0, rect.width(), rect.height())
            border_grad.setColorAt(0.0, QColor(24, 160, 248, 150 if is_dark else 120))
            border_grad.setColorAt(0.5, QColor(45, 59, 94, 140 if is_dark else 110))
            border_grad.setColorAt(1.0, QColor(65, 207, 110, 145 if is_dark else 115))
            painter.setPen(QPen(border_grad, 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)


class FramelessMainWindow(QMainWindow):
    """
    Frameless QMainWindow supporting native Wayland/X11/Windows window move & 8-way resize.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinMaxButtonsHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self._drag_origin: QPoint | None = None

    def _edges_at(self, pos: QPoint) -> Qt.Edge:
        if self.isMaximized() or self.isFullScreen():
            return Qt.Edge(0)
        edges = Qt.Edge(0)
        if pos.x() <= _EDGE_MARGIN:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= self.width() - _EDGE_MARGIN:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= _EDGE_MARGIN:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= self.height() - _EDGE_MARGIN:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _cursor_for_edges(self, edges: Qt.Edge) -> Qt.CursorShape:
        if edges in (
            Qt.Edge.LeftEdge | Qt.Edge.TopEdge,
            Qt.Edge.RightEdge | Qt.Edge.BottomEdge,
        ):
            return Qt.CursorShape.SizeFDiagCursor
        if edges in (
            Qt.Edge.RightEdge | Qt.Edge.TopEdge,
            Qt.Edge.LeftEdge | Qt.Edge.BottomEdge,
        ):
            return Qt.CursorShape.SizeBDiagCursor
        if edges in (Qt.Edge.LeftEdge, Qt.Edge.RightEdge):
            return Qt.CursorShape.SizeHorCursor
        if edges in (Qt.Edge.TopEdge, Qt.Edge.BottomEdge):
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.ArrowCursor

    def begin_system_drag(self, event: QMouseEvent) -> None:
        """Initiate native OS window drag (works seamlessly on Wayland, X11, and Windows)."""
        if self.isFullScreen():
            return
        wh = self.windowHandle()
        if wh is not None and wh.startSystemMove():
            return
        self._drag_origin = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            edges = self._edges_at(event.position().toPoint())
            if edges != Qt.Edge(0):
                wh = self.windowHandle()
                if wh is not None and wh.startSystemResize(edges):
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_origin is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_origin)
            event.accept()
            return
        edges = self._edges_at(event.position().toPoint())
        self.setCursor(self._cursor_for_edges(edges))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_origin = None
        super().mouseReleaseEvent(event)
