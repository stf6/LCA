from __future__ import annotations

from typing import Optional
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from ..models import BoardRect


class ScreenRegionSelector(QWidget):
    """Full-screen translucent rubber-band drag selector with live 8x8 chessboard grid guide."""

    region_selected = Signal(object)
    selection_cancelled = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None
        self._dragging: bool = False

    def begin_selection(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.virtualGeometry())
        self._origin = None
        self._current = None
        self._dragging = False
        self.show()
        self.raise_()
        self.activateWindow()

    def _active_qrect(self) -> Optional[QRect]:
        if self._origin is None or self._current is None:
            return None
        return QRect(self._origin, self._current).normalized()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self._dragging = True
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.hide()
            self.selection_cancelled.emit()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._dragging:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            rect = self._active_qrect()
            self.hide()
            if rect is not None and rect.width() >= 64 and rect.height() >= 64:
                board_rect = BoardRect(
                    x=self.x() + rect.x(),
                    y=self.y() + rect.y(),
                    width=rect.width(),
                    height=rect.height(),
                )
                self.region_selected.emit(board_rect)
            else:
                self.selection_cancelled.emit()

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:
            self._dragging = False
            self.hide()
            self.selection_cancelled.emit()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(12, 16, 24, 105))

        banner = QRect(20, 20, 520, 36)
        painter.setBrush(QColor(24, 28, 38, 225))
        painter.setPen(QPen(QColor("#2ECC71"), 1.5))
        painter.drawRoundedRect(banner, 8, 8)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(
            banner,
            int(Qt.AlignmentFlag.AlignCenter),
            "Drag across the 8x8 chess board (ESC or Right-Click to cancel)",
        )

        rect = self._active_qrect()
        if rect is not None and rect.width() > 8 and rect.height() > 8:
            painter.fillRect(rect, QColor(46, 204, 113, 30))
            painter.setPen(QPen(QColor(255, 255, 255, 165), 1, Qt.PenStyle.DashLine))
            sq_w = rect.width() / 8.0
            sq_h = rect.height() / 8.0
            for i in range(1, 8):
                vx = int(round(rect.x() + i * sq_w))
                hy = int(round(rect.y() + i * sq_h))
                painter.drawLine(vx, rect.y(), vx, rect.bottom())
                painter.drawLine(rect.x(), hy, rect.right(), hy)

            painter.setPen(QPen(QColor("#2ECC71"), 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)

        painter.end()
