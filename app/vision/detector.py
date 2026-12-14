from __future__ import annotations

from typing import List, Optional, Tuple
import chess
import numpy as np

from ..models import BoardRect, DetectedBoardState
from .classifier import PieceClassifier, TemplatePieceClassifier
from .fen_builder import FenBuilder
from .template_extractor import extract_border_color


class AnyPositionBoardDetector:
    """Extracts full 64-square board state from any screen region regardless of move history."""

    def __init__(
        self,
        classifier: Optional[PieceClassifier] = None,
        flipped: bool = False,
        stability_polls: int = 2,
        require_both_kings: bool = False,
        auto_orientation: bool = True,
    ) -> None:
        self.classifier: PieceClassifier = classifier or TemplatePieceClassifier()
        self.flipped: bool = flipped
        self.auto_orientation: bool = auto_orientation
        self.stability_polls: int = max(1, stability_polls)
        self.require_both_kings: bool = require_both_kings
        self._last_grid: Optional[List[List[str]]] = None
        self._candidate_grid: Optional[List[List[str]]] = None
        self._stable_count: int = 0
        self.last_reject_reason: Optional[str] = None
        self.last_raw_board_fen: Optional[str] = None

    def set_flipped(self, flipped: bool) -> None:
        if self.flipped != flipped:
            self.flipped = flipped
            self._last_grid = None
            self.reset_stability()

    def reset_stability(self) -> None:
        self._candidate_grid = None
        self._stable_count = 0

    @staticmethod
    def infer_flipped_from_raw_grid(raw_visual_grid: List[List[str]]) -> Optional[bool]:
        """Infer whether Black is at the bottom (flipped=True) or White is at the bottom (flipped=False).

        Uses weighted vertical center-of-mass across all pieces (with higher weights on pawns
        and kings, which stay closest to their home ranks). Returns None in ambiguous endgames.
        """
        w_sum = 0.0
        w_wt = 0.0
        b_sum = 0.0
        b_wt = 0.0

        for disp_r in range(8):
            for disp_c in range(8):
                ch = raw_visual_grid[disp_r][disp_c]
                if ch == ".":
                    continue
                low = ch.lower()
                wt = 3.0 if low == "p" else (2.5 if low == "k" else 1.0)
                if ch.isupper():
                    w_sum += disp_r * wt
                    w_wt += wt
                else:
                    b_sum += disp_r * wt
                    b_wt += wt

        if w_wt < 1.0 or b_wt < 1.0:
            return None

        w_y = w_sum / w_wt
        b_y = b_sum / b_wt
        diff = b_y - w_y  # positive => Black is lower on screen (playing as Black / flipped=True)
        if diff >= 1.35:
            return True
        if diff <= -1.35:
            return False
        return None

    @staticmethod
    def detect_highlighted_squares(
        squares_8x8_visual: List[List[np.ndarray]],
        flipped: bool = False,
        color_distance_threshold: float = 26.0,
    ) -> List[str]:
        light_borders: List[Tuple[str, np.ndarray]] = []
        dark_borders: List[Tuple[str, np.ndarray]] = []

        for disp_r in range(8):
            for disp_c in range(8):
                rank_idx = 7 - disp_r if not flipped else disp_r
                file_idx = disp_c if not flipped else 7 - disp_c
                sq_name = chess.square_name(chess.square(file_idx, rank_idx))
                col = extract_border_color(squares_8x8_visual[disp_r][disp_c])
                if ((rank_idx + file_idx) % 2) == 1:
                    light_borders.append((sq_name, col))
                else:
                    dark_borders.append((sq_name, col))

        highlighted: List[str] = []
        for bucket in (light_borders, dark_borders):
            if not bucket:
                continue
            median_col = np.median(np.stack([c for _, c in bucket], axis=0), axis=0)
            for sq_name, col in bucket:
                if float(np.linalg.norm(col - median_col)) >= color_distance_threshold:
                    highlighted.append(sq_name)

        return highlighted if len(highlighted) <= 4 else []

    def grid_from_square_images(
        self,
        squares_8x8_visual: List[List[np.ndarray]],
        highlighted_squares: Optional[List[str]] = None,
        turn_override: Optional[str] = None,
    ) -> Optional[DetectedBoardState]:
        if len(squares_8x8_visual) != 8 or any(len(row) != 8 for row in squares_8x8_visual):
            return None

        raw_visual_grid: List[List[str]] = [["." for _ in range(8)] for _ in range(8)]
        confidences: List[float] = []

        for disp_r in range(8):
            for disp_c in range(8):
                piece, conf = self.classifier.classify_square(squares_8x8_visual[disp_r][disp_c])
                confidences.append(conf)
                raw_visual_grid[disp_r][disp_c] = piece

        if self.auto_orientation:
            inferred_flip = self.infer_flipped_from_raw_grid(raw_visual_grid)
            if inferred_flip is not None and inferred_flip != self.flipped:
                self.flipped = inferred_flip
                self._last_grid = None
                self._candidate_grid = None
                self._stable_count = 0

        board_grid: List[List[str]] = [["." for _ in range(8)] for _ in range(8)]
        for disp_r in range(8):
            for disp_c in range(8):
                if not self.flipped:
                    rank_idx = disp_r
                    file_idx = disp_c
                else:
                    rank_idx = 7 - disp_r
                    file_idx = 7 - disp_c
                board_grid[rank_idx][file_idx] = raw_visual_grid[disp_r][disp_c]

        self.last_raw_board_fen = DetectedBoardState(piece_grid=board_grid).to_board_fen_part()
        if self.require_both_kings and not FenBuilder.is_valid_board_grid(board_grid):
            wk = sum(1 for row in board_grid for ch in row if ch == "K")
            bk = sum(1 for row in board_grid for ch in row if ch == "k")
            self.last_reject_reason = f"Need 1 White King & 1 Black King (saw K={wk}, k={bk})"
            self._stable_count = 0
            return None

        if board_grid == self._candidate_grid:
            self._stable_count += 1
        else:
            self._candidate_grid = [row[:] for row in board_grid]
            self._stable_count = 1

        if self._stable_count < self.stability_polls:
            self.last_reject_reason = None
            return None
        self.last_reject_reason = None

        highlights = (
            highlighted_squares
            if highlighted_squares is not None
            else self.detect_highlighted_squares(squares_8x8_visual, flipped=self.flipped)
        )
        inferred_turn = (
            turn_override
            if turn_override in ("w", "b")
            else (
                FenBuilder.infer_turn_from_highlights(board_grid, highlights)
                or FenBuilder.infer_turn_from_diff(self._last_grid, board_grid)
            )
        )
        self._last_grid = [row[:] for row in board_grid]
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return DetectedBoardState(
            piece_grid=board_grid,
            flipped=self.flipped,
            turn=inferred_turn,
            confidence=avg_conf,
            highlighted_squares=highlights,
        )

    def detect_from_frame(
        self,
        frame_bgr: np.ndarray,
        rect: BoardRect,
        turn_override: Optional[str] = None,
    ) -> Optional[DetectedBoardState]:
        if frame_bgr is None or not rect.is_valid():
            return None
        h_img, w_img = frame_bgr.shape[:2]
        x0 = max(0, rect.x)
        y0 = max(0, rect.y)
        x1 = min(w_img, rect.x + rect.width)
        y1 = min(h_img, rect.y + rect.height)
        if x1 - x0 < 64 or y1 - y0 < 64:
            return None

        crop = frame_bgr[y0:y1, x0:x1]
        sq_h = crop.shape[0] / 8.0
        sq_w = crop.shape[1] / 8.0

        squares: List[List[np.ndarray]] = []
        for r in range(8):
            row_crops: List[np.ndarray] = []
            for c in range(8):
                sy0 = int(round(r * sq_h))
                sy1 = int(round((r + 1) * sq_h))
                sx0 = int(round(c * sq_w))
                sx1 = int(round((c + 1) * sq_w))
                row_crops.append(crop[sy0:sy1, sx0:sx1])
            squares.append(row_crops)

        return self.grid_from_square_images(squares, turn_override=turn_override)

    @staticmethod
    def square_to_center_px(rect: BoardRect, square: chess.Square, flipped: bool = False) -> Tuple[float, float]:
        file_idx = chess.square_file(square)
        rank_idx = chess.square_rank(square)
        if not flipped:
            col = file_idx
            row = 7 - rank_idx
        else:
            col = 7 - file_idx
            row = rank_idx
        cx = rect.x + (col + 0.5) * (rect.width / 8.0)
        cy = rect.y + (row + 0.5) * (rect.height / 8.0)
        return cx, cy
