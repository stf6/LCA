from __future__ import annotations

import math
import sys
from typing import List, Optional, Tuple
import chess
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

from ..engine.pv_stepper import StepMoveView
from ..models import BoardRect, MoveClassification, OverlaySettings, PlayedMoveReview, PvLine
from ..vision.detector import AnyPositionBoardDetector


class BoardArrowOverlay(QWidget):
    """Transparent, click-through overlay with classification-colored seamless arrows and Take Take Take-style vector badges."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self.board_rect: Optional[BoardRect] = None
        self.flipped: bool = False
        self.pv_lines: List[PvLine] = []
        self.selected_pv_index: int = 0
        self.step_views: List[StepMoveView] = []
        self.last_move_review: Optional[PlayedMoveReview] = None
        self.settings: OverlaySettings = OverlaySettings()
        self._affinity_applied_hwnd: int = 0

    def _apply_windows_capture_exclusion(self) -> None:
        """Exclude this overlay window from Windows screen capture (WDA_EXCLUDEFROMCAPTURE)
        so mss board polling never reads our own drawn arrows or badges."""
        if sys.platform != "win32":
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            if hwnd and hwnd != self._affinity_applied_hwnd:
                WDA_EXCLUDEFROMCAPTURE = 0x00000011
                ok = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
                if ok:
                    self._affinity_applied_hwnd = hwnd
        except Exception:
            pass

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._apply_windows_capture_exclusion()

    def _draw_corner_guides(self, painter: QPainter, sq_size: float) -> None:
        """Draw subtle translucent corner L-brackets so the user can confirm overlay alignment."""
        arm = max(10.0, min(20.0, sq_size * 0.28))
        w = float(self.width())
        h = float(self.height())
        m = 2.0
        pen = QPen(QColor(129, 182, 76, 145), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(QPointF(m, m + arm), QPointF(m, m))
        painter.drawLine(QPointF(m, m), QPointF(m + arm, m))
        painter.drawLine(QPointF(w - m - arm, m), QPointF(w - m, m))
        painter.drawLine(QPointF(w - m, m), QPointF(w - m, m + arm))
        painter.drawLine(QPointF(m, h - m - arm), QPointF(m, h - m))
        painter.drawLine(QPointF(m, h - m), QPointF(m + arm, h - m))
        painter.drawLine(QPointF(w - m - arm, h - m), QPointF(w - m, h - m))
        painter.drawLine(QPointF(w - m, h - m), QPointF(w - m, h - m - arm))

    def update_state(
        self,
        board_rect: Optional[BoardRect],
        flipped: bool,
        pv_lines: List[PvLine],
        selected_pv_index: int = 0,
        step_views: Optional[List[StepMoveView]] = None,
        last_move_review: Optional[PlayedMoveReview] = None,
        settings: Optional[OverlaySettings] = None,
    ) -> None:
        self.board_rect = board_rect
        self.flipped = flipped
        self.pv_lines = pv_lines
        self.selected_pv_index = max(0, min(selected_pv_index, max(0, len(pv_lines) - 1)))
        self.step_views = step_views or []
        self.last_move_review = last_move_review
        if settings is not None:
            self.settings = settings
        if self.isVisible():
            self._apply_windows_capture_exclusion()
        self.update()

    @staticmethod
    def _build_unified_straight_arrow(
        start: QPointF,
        end: QPointF,
        shaft_w: float,
        head_len: float,
        head_w: float,
    ) -> QPainterPath:
        """Build one seamless, zero-seam vector arrow path with a softly rounded tail."""
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        length = math.hypot(dx, dy)
        path = QPainterPath()
        if length < 1.0:
            return path

        ux, uy = dx / length, dy / length
        px, py = -uy, ux

        tail_inset = min(shaft_w * 0.9, length * 0.16)
        tip_inset = min(shaft_w * 0.25, length * 0.05)

        s = QPointF(start.x() + ux * tail_inset, start.y() + uy * tail_inset)
        tip = QPointF(end.x() - ux * tip_inset, end.y() - uy * tip_inset)
        eff_len = math.hypot(tip.x() - s.x(), tip.y() - s.y())
        h_len = min(head_len, eff_len * 0.52)
        neck = QPointF(tip.x() - ux * h_len, tip.y() - uy * h_len)

        hs = shaft_w * 0.5
        hh = head_w * 0.5

        t_left = QPointF(s.x() + px * hs, s.y() + py * hs)
        t_right = QPointF(s.x() - px * hs, s.y() - py * hs)
        t_cap_ctrl = QPointF(s.x() - ux * hs * 1.15, s.y() - uy * hs * 1.15)

        n_left = QPointF(neck.x() + px * hs, neck.y() + py * hs)
        n_right = QPointF(neck.x() - px * hs, neck.y() - py * hs)
        w_left = QPointF(neck.x() + px * hh, neck.y() + py * hh)
        w_right = QPointF(neck.x() - px * hh, neck.y() - py * hh)

        path.moveTo(t_left)
        path.lineTo(n_left)
        path.lineTo(w_left)
        path.lineTo(tip)
        path.lineTo(w_right)
        path.lineTo(n_right)
        path.lineTo(t_right)
        path.quadTo(t_cap_ctrl, t_left)
        path.closeSubpath()
        return path

    @staticmethod
    def _build_knight_elbow_path(
        start: QPointF,
        end: QPointF,
        sq_size: float,
    ) -> Tuple[QPainterPath, QPointF, float]:
        """Build a clean, Chess.com / Take Take Take-style rounded L-bend path for knight moves."""
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        if abs(dx) > abs(dy):
            corner = QPointF(end.x(), start.y())
            ux1, uy1 = (1.0 if dx > 0 else -1.0), 0.0
            ux2, uy2 = 0.0, (1.0 if dy > 0 else -1.0)
        else:
            corner = QPointF(start.x(), end.y())
            ux1, uy1 = 0.0, (1.0 if dy > 0 else -1.0)
            ux2, uy2 = (1.0 if dx > 0 else -1.0), 0.0

        inset = sq_size * 0.14
        r = sq_size * 0.24
        s = QPointF(start.x() + ux1 * inset, start.y() + uy1 * inset)
        before_c = QPointF(corner.x() - ux1 * r, corner.y() - uy1 * r)
        after_c = QPointF(corner.x() + ux2 * r, corner.y() + uy2 * r)
        head_trim = sq_size * 0.24
        shaft_end = QPointF(end.x() - ux2 * head_trim, end.y() - uy2 * head_trim)

        path = QPainterPath(s)
        path.lineTo(before_c)
        path.quadTo(corner, after_c)
        path.lineTo(shaft_end)
        final_angle = math.atan2(uy2, ux2)
        return path, end, final_angle

    def _draw_single_arrow(
        self,
        painter: QPainter,
        move: chess.Move,
        grad_pair: Tuple[str, str],
        alpha: int,
        shaft_w: float,
        head_len: float,
        sq_size: float,
        classification: Optional[MoveClassification] = None,
        step_label: Optional[str] = None,
        step_color_hex: Optional[str] = None,
        eval_pill: Optional[str] = None,
    ) -> None:
        assert self.board_rect is not None
        x0, y0 = AnyPositionBoardDetector.square_to_center_px(self.board_rect, move.from_square, self.flipped)
        x1, y1 = AnyPositionBoardDetector.square_to_center_px(self.board_rect, move.to_square, self.flipped)
        start = QPointF(x0 - self.x(), y0 - self.y())
        end = QPointF(x1 - self.x(), y1 - self.y())

        dx = end.x() - start.x()
        dy = end.y() - start.y()
        length = math.hypot(dx, dy)
        if length < 1.0:
            return

        tail_col = QColor(grad_pair[0])
        head_col = QColor(grad_pair[1])
        tail_col.setAlpha(max(35, min(255, int(alpha * 0.78))))
        head_col.setAlpha(max(50, min(255, alpha)))

        grad = QLinearGradient(start, end)
        grad.setColorAt(0.0, tail_col)
        grad.setColorAt(1.0, head_col)

        is_knight = abs(abs(dx) - abs(dy)) > sq_size * 0.25 and min(abs(dx), abs(dy)) > sq_size * 0.5
        shadow_col = QColor(8, 12, 20, int(alpha * 0.24))
        rim_col = QColor(255, 255, 255, int(alpha * 0.30))

        if is_knight:
            path, tip, angle = self._build_knight_elbow_path(start, end, sq_size)
            painter.save()
            painter.translate(1.5, 2.5)
            painter.setPen(QPen(shadow_col, shaft_w + 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            painter.restore()

            painter.setPen(QPen(grad, shaft_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

            spread = 0.55
            p_left = QPointF(tip.x() - head_len * math.cos(angle - spread), tip.y() - head_len * math.sin(angle - spread))
            p_right = QPointF(tip.x() - head_len * math.cos(angle + spread), tip.y() - head_len * math.sin(angle + spread))
            tri = QPolygonF([tip, p_left, p_right])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(head_col)
            painter.drawPolygon(tri)
        else:
            arrow_path = self._build_unified_straight_arrow(
                start=start,
                end=end,
                shaft_w=shaft_w,
                head_len=head_len,
                head_w=shaft_w * 2.35,
            )
            painter.save()
            painter.translate(1.5, 2.5)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shadow_col)
            painter.drawPath(arrow_path)
            painter.restore()

            painter.setPen(QPen(rim_col, 1.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(grad)
            painter.drawPath(arrow_path)

        if self.settings.show_badges:
            if classification is not None:
                self._draw_classification_badge(painter, end, sq_size, classification, corner="tr")
            elif step_label and step_color_hex:
                self._draw_step_badge(painter, end, sq_size, step_label, step_color_hex, corner="tr")

        if eval_pill and self.settings.show_badges:
            self._draw_eval_pill(painter, end, sq_size, eval_pill, grad_pair[1])

    @staticmethod
    def _draw_vector_star(painter: QPainter, cx: float, cy: float, outer_r: float) -> None:
        """Draw a bold, softly proportioned 5-point vector star (Take Take Take Best-move icon)."""
        inner_r = outer_r * 0.46
        pts: List[QPointF] = []
        for i in range(10):
            angle = -math.pi / 2.0 + i * (math.pi / 5.0)
            r = outer_r if i % 2 == 0 else inner_r
            pts.append(QPointF(cx + r * math.cos(angle), cy + r * math.sin(angle)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawPolygon(QPolygonF(pts))

    @staticmethod
    def _draw_vector_check(painter: QPainter, cx: float, cy: float, r: float) -> None:
        """Draw a bold rounded vector checkmark (Good-move icon)."""
        path = QPainterPath()
        path.moveTo(cx - r * 0.46, cy + r * 0.03)
        path.lineTo(cx - r * 0.12, cy + r * 0.37)
        path.lineTo(cx + r * 0.48, cy - r * 0.34)
        pen = QPen(
            QColor("#FFFFFF"),
            max(2.4, r * 0.30),
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    @staticmethod
    def _draw_vector_bang_at(painter: QPainter, cx: float, cy: float, r: float, stroke_w: float) -> None:
        """Draw a single crisp geometric exclamation mark centered at (cx, cy)."""
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF"))
        bar_top = cy - r * 0.56
        bar_bot = cy + r * 0.14
        dot_y = cy + r * 0.44
        dot_r = stroke_w * 0.54
        painter.drawRoundedRect(
            QRectF(cx - stroke_w * 0.5, bar_top, stroke_w, bar_bot - bar_top),
            stroke_w * 0.45,
            stroke_w * 0.45,
        )
        painter.drawEllipse(QPointF(cx, dot_y), dot_r, dot_r)

    @staticmethod
    def _draw_vector_question_at(painter: QPainter, cx: float, cy: float, r: float, stroke_w: float) -> None:
        """Draw a crisp geometric vector question mark centered at (cx, cy)."""
        path = QPainterPath()
        hw = r * 0.28
        top_y = cy - r * 0.50
        mid_y = cy - r * 0.10
        stem_bot = cy + r * 0.13
        path.moveTo(cx - hw, top_y + r * 0.15)
        path.cubicTo(
            QPointF(cx - hw, top_y - r * 0.08),
            QPointF(cx + hw * 1.15, top_y - r * 0.08),
            QPointF(cx + hw * 0.95, top_y + r * 0.22),
        )
        path.cubicTo(
            QPointF(cx + hw * 0.85, mid_y + r * 0.05),
            QPointF(cx, mid_y),
            QPointF(cx, stem_bot),
        )
        pen = QPen(
            QColor("#FFFFFF"),
            stroke_w,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        dot_r = stroke_w * 0.54
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(QPointF(cx, cy + r * 0.44), dot_r, dot_r)

    def _draw_classification_badge(
        self,
        painter: QPainter,
        anchor: QPointF,
        sq_size: float,
        classification: MoveClassification,
        corner: str = "tr",
    ) -> None:
        """Draw a sleek, borderless Take Take Take-style circular vector move-classification badge."""
        badge_r = max(10.5, sq_size * 0.205)
        dx = sq_size * 0.31 if "r" in corner else -sq_size * 0.31
        dy = -sq_size * 0.31 if "t" in corner else sq_size * 0.31
        bx = min(self.width() - badge_r - 2.0, max(badge_r + 2.0, anchor.x() + dx))
        by = min(self.height() - badge_r - 2.0, max(badge_r + 2.0, anchor.y() + dy))
        center = QPointF(bx, by)

        # Subtle floating drop shadow (no clunky white sticker border)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 110))
        painter.drawEllipse(QPointF(bx, by + 1.8), badge_r + 0.5, badge_r + 0.5)

        # Clean, vibrant Take Take Take flat matte fill with ultra-fine dark rim for contrast on light squares
        fill = QColor(classification.color_hex)
        painter.setPen(QPen(QColor(0, 0, 0, 48), 1.0))
        painter.setBrush(fill)
        painter.drawEllipse(center, badge_r, badge_r)

        # 100% custom vector icons for razor-sharp rendering across all 7 classifications
        if classification == MoveClassification.BEST:
            self._draw_vector_star(painter, bx, by, badge_r * 0.64)
        elif classification == MoveClassification.GOOD:
            self._draw_vector_check(painter, bx, by, badge_r)
        elif classification == MoveClassification.BRILLIANT:
            sw = max(2.0, badge_r * 0.24)
            self._draw_vector_bang_at(painter, bx - badge_r * 0.23, by, badge_r, sw)
            self._draw_vector_bang_at(painter, bx + badge_r * 0.23, by, badge_r, sw)
        elif classification == MoveClassification.GREAT:
            sw = max(2.4, badge_r * 0.29)
            self._draw_vector_bang_at(painter, bx, by, badge_r, sw)
        elif classification == MoveClassification.INACCURACY:
            sw = max(1.9, badge_r * 0.22)
            self._draw_vector_question_at(painter, bx - badge_r * 0.21, by, badge_r * 0.96, sw)
            self._draw_vector_bang_at(painter, bx + badge_r * 0.27, by, badge_r * 0.96, sw)
        elif classification == MoveClassification.MISTAKE:
            sw = max(2.3, badge_r * 0.26)
            self._draw_vector_question_at(painter, bx, by, badge_r, sw)
        elif classification == MoveClassification.BLUNDER:
            sw = max(1.9, badge_r * 0.21)
            self._draw_vector_question_at(painter, bx - badge_r * 0.26, by, badge_r * 0.94, sw)
            self._draw_vector_question_at(painter, bx + badge_r * 0.26, by, badge_r * 0.94, sw)

    def _draw_step_badge(
        self,
        painter: QPainter,
        anchor: QPointF,
        sq_size: float,
        label: str,
        color_hex: str,
        corner: str = "tr",
    ) -> None:
        badge_r = max(9.5, sq_size * 0.18)
        dx = sq_size * 0.28 if "r" in corner else -sq_size * 0.28
        dy = -sq_size * 0.28 if "t" in corner else sq_size * 0.28
        bx = min(self.width() - badge_r - 2.5, max(badge_r + 2.5, anchor.x() + dx))
        by = min(self.height() - badge_r - 2.5, max(badge_r + 2.5, anchor.y() + dy))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 90))
        painter.drawEllipse(QPointF(bx, by + 1.6), badge_r + 0.3, badge_r + 0.3)

        painter.setPen(QPen(QColor(255, 255, 255, 220), 1.4))
        painter.setBrush(QColor(color_hex))
        painter.drawEllipse(QPointF(bx, by), badge_r, badge_r)

        painter.setPen(QColor("#FFFFFF"))
        font = QFont("Segoe UI", max(7, int(badge_r * 0.72)))
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            QRectF(bx - badge_r, by - badge_r, badge_r * 2, badge_r * 2),
            int(Qt.AlignmentFlag.AlignCenter),
            label,
        )

    def _draw_eval_pill(
        self,
        painter: QPainter,
        anchor: QPointF,
        sq_size: float,
        eval_text: str,
        accent_hex: str,
    ) -> None:
        pill_w = max(36.0, sq_size * 0.56)
        pill_h = max(16.0, sq_size * 0.23)
        px = min(self.width() - pill_w - 3, max(3.0, anchor.x() - pill_w * 0.5))
        py = min(self.height() - pill_h - 3, max(3.0, anchor.y() + sq_size * 0.24))
        rect = QRectF(px, py, pill_w, pill_h)

        painter.setPen(QPen(QColor(accent_hex), 1.2))
        painter.setBrush(QColor(16, 20, 30, 210))
        painter.drawRoundedRect(rect, pill_h * 0.45, pill_h * 0.45)

        painter.setPen(QColor("#F8FAFC"))
        font = QFont("Segoe UI", max(7, int(pill_h * 0.56)))
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), eval_text)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        if not self.board_rect or not self.board_rect.is_valid():
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        sq_size = min(self.board_rect.width, self.board_rect.height) / 8.0
        opacity_scale = max(0.25, min(1.0, self.settings.arrow_opacity))
        self._draw_corner_guides(painter, sq_size)

        # 1) Optional played-move classification badge (top-left of destination square)
        if self.last_move_review and self.settings.show_last_move_badge:
            try:
                sq = chess.parse_square(self.last_move_review.to_square)
                lx, ly = AnyPositionBoardDetector.square_to_center_px(self.board_rect, sq, self.flipped)
                self._draw_classification_badge(
                    painter,
                    QPointF(lx - self.x(), ly - self.y()),
                    sq_size,
                    self.last_move_review.classification,
                    corner="tl",
                )
            except ValueError:
                pass

        if not self.pv_lines:
            painter.end()
            return

        # 2) PV step-through continuation arrows (when ply > 0)
        is_stepping = bool(self.step_views) and any(v.ply_index > 0 for v in self.step_views)
        if is_stepping:
            active_pv = self.pv_lines[self.selected_pv_index]
            grad_pair = active_pv.classification.arrow_gradient
            for step in self.step_views:
                try:
                    mv = chess.Move.from_uci(step.uci_move)
                except ValueError:
                    continue
                alpha = int((225 if step.is_active else 100) * opacity_scale)
                shaft_w = max(5.0, sq_size * (0.145 if step.is_active else 0.09))
                head_len = sq_size * (0.35 if step.is_active else 0.25)
                self._draw_single_arrow(
                    painter=painter,
                    move=mv,
                    grad_pair=grad_pair,
                    alpha=alpha,
                    shaft_w=shaft_w,
                    head_len=head_len,
                    sq_size=sq_size,
                    step_label=str(step.ply_index + 1),
                    step_color_hex=active_pv.classification.color_hex if step.is_active else "#475569",
                )
            painter.end()
            return

        # 3) Standard Multi-PV overlay (ply 0): each arrow matches its classification badge color!
        lines_to_draw = (
            list(enumerate(self.pv_lines))
            if self.settings.show_all_lines
            else [(self.selected_pv_index, self.pv_lines[self.selected_pv_index])]
        )
        ordered = sorted(lines_to_draw, key=lambda item: (item[0] == self.selected_pv_index, -item[0]))
        for idx, pv in ordered:
            if not pv.uci_moves:
                continue
            try:
                mv = chess.Move.from_uci(pv.uci_moves[0])
            except ValueError:
                continue
            is_selected = idx == self.selected_pv_index
            grad_pair = pv.classification.arrow_gradient
            alpha = int((225 if is_selected else max(85, 165 - idx * 22)) * opacity_scale)
            shaft_w = max(5.0, sq_size * (0.145 if is_selected else 0.10))
            head_len = sq_size * (0.35 if is_selected else 0.27)
            self._draw_single_arrow(
                painter=painter,
                move=mv,
                grad_pair=grad_pair,
                alpha=alpha,
                shaft_w=shaft_w,
                head_len=head_len,
                sq_size=sq_size,
                classification=pv.classification,
                eval_pill=pv.score_label if is_selected else None,
            )

        painter.end()
