from __future__ import annotations

from typing import List, Optional, Tuple
import chess

from ..models import DetectedBoardState


class FenBuilder:
    """Builds and validates FEN strings from arbitrary 8x8 piece grids."""

    @staticmethod
    def is_valid_board_grid(piece_grid: List[List[str]]) -> bool:
        if len(piece_grid) != 8 or any(len(row) != 8 for row in piece_grid):
            return False
        wk = sum(1 for row in piece_grid for ch in row if ch == "K")
        bk = sum(1 for row in piece_grid for ch in row if ch == "k")
        return wk == 1 and bk == 1

    @staticmethod
    def _has_backrank_pawn(board: chess.Board) -> bool:
        for color in (chess.WHITE, chess.BLACK):
            for sq in board.pieces(chess.PAWN, color):
                if chess.square_rank(sq) in (0, 7):
                    return True
        return False

    @staticmethod
    def _is_opposite_side_in_check(board: chess.Board) -> bool:
        opp_king = board.king(not board.turn)
        return opp_king is not None and board.is_attacked_by(board.turn, opp_king)

    @staticmethod
    def validate_fen_for_engine(
        fen: str,
        auto_flip_turn: bool = True,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Validate a FEN before sending it to a UCI engine.

        Compatible with both python-chess 1.x and 2.x. Prevents UCI crashes on kingless or
        impossible positions and optionally flips side-to-move when auto-turn guesses wrong
        on a position where one king is in check.
        Returns (safe_fen, error_reason).
        """
        if not fen or not fen.strip():
            return None, "Empty FEN"
        try:
            board = chess.Board(fen.strip())
        except ValueError as exc:
            return None, f"Invalid FEN syntax: {exc}"

        wk_count = len(board.pieces(chess.KING, chess.WHITE))
        bk_count = len(board.pieces(chess.KING, chess.BLACK))
        if wk_count == 0 or bk_count == 0:
            return None, "Both White and Black kings must be detected on the board"
        if wk_count > 1 or bk_count > 1:
            return None, "More than one king detected for a side"
        if FenBuilder._has_backrank_pawn(board):
            return None, "Invalid pawn detected on 1st or 8th rank"

        if FenBuilder._is_opposite_side_in_check(board):
            if auto_flip_turn:
                board.turn = not board.turn
                board.ep_square = None
                if not FenBuilder._is_opposite_side_in_check(board):
                    return board.fen(), None
            return None, "Non-moving side's king is in check (try toggling Turn W/B)"

        return board.fen(), None

    @staticmethod
    def infer_turn_from_diff(
        prev_grid: Optional[List[List[str]]],
        curr_grid: List[List[str]],
    ) -> Optional[str]:
        """Infer side to move by inspecting newly-landed pieces (handles captures, promotions & castling)."""
        if prev_grid is None:
            return None
        white_landed = False
        black_landed = False
        white_left = False
        black_left = False
        for r in range(8):
            for c in range(8):
                a = prev_grid[r][c]
                b = curr_grid[r][c]
                if a == b:
                    continue
                # Newly occupied or replaced square -> this piece's color just moved!
                if b != ".":
                    if b.isupper():
                        white_landed = True
                    else:
                        black_landed = True
                elif a != ".":
                    if a.isupper():
                        white_left = True
                    else:
                        black_left = True

        if white_landed and not black_landed:
            return "b"
        if black_landed and not white_landed:
            return "w"
        if white_left and not black_left:
            return "b"
        if black_left and not white_left:
            return "w"
        return None

    @staticmethod
    def infer_turn_from_prev_fen(prev_fen: Optional[str], curr_board_fen_part: str) -> Optional[str]:
        """Exact turn inference via legal 1-ply move match (or 2-ply instant premove pair) from prev_fen."""
        if not prev_fen:
            return None
        try:
            prev_board = chess.Board(prev_fen)
        except ValueError:
            return None
        if prev_board.board_fen() == curr_board_fen_part:
            return "w" if prev_board.turn == chess.WHITE else "b"

        # 1) Exact 1-ply legal move match (bulletproof for captures, en passant, castling, promotions)
        for mv in prev_board.legal_moves:
            prev_board.push(mv)
            if prev_board.board_fen() == curr_board_fen_part:
                next_turn = "w" if prev_board.turn == chess.WHITE else "b"
                prev_board.pop()
                return next_turn
            prev_board.pop()

        # 2) Fast 2-ply premove pair check (when opponent + premove both land within one 50ms poll)
        curr_placement = chess.Board(f"{curr_board_fen_part} w - - 0 1")
        diff_sqs = sum(
            1 for sq in chess.SQUARES if prev_board.piece_at(sq) != curr_placement.piece_at(sq)
        )
        if diff_sqs <= 5:
            same_turn = "w" if prev_board.turn == chess.WHITE else "b"
            for mv1 in prev_board.legal_moves:
                # Only explore mv1 if its origin square changed
                if prev_board.piece_at(mv1.from_square) == curr_placement.piece_at(mv1.from_square):
                    continue
                prev_board.push(mv1)
                for mv2 in prev_board.legal_moves:
                    if prev_board.piece_at(mv2.from_square) == curr_placement.piece_at(mv2.from_square):
                        continue
                    prev_board.push(mv2)
                    if prev_board.board_fen() == curr_board_fen_part:
                        prev_board.pop()
                        prev_board.pop()
                        return same_turn
                    prev_board.pop()
                prev_board.pop()
        return None

    @staticmethod
    def infer_turn_from_highlights(
        piece_grid: List[List[str]],
        highlighted_squares: List[str],
    ) -> Optional[str]:
        for sq_name in highlighted_squares:
            try:
                sq = chess.parse_square(sq_name)
            except ValueError:
                continue
            row = 7 - chess.square_rank(sq)
            col = chess.square_file(sq)
            ch = piece_grid[row][col]
            if ch != ".":
                return "b" if ch.isupper() else "w"
        return None

    @staticmethod
    def infer_last_move(prev_fen: str, curr_board_fen_part: str) -> Optional[chess.Move]:
        try:
            prev_board = chess.Board(prev_fen)
        except ValueError:
            return None
        for mv in prev_board.legal_moves:
            prev_board.push(mv)
            if prev_board.board_fen() == curr_board_fen_part:
                prev_board.pop()
                return mv
            prev_board.pop()
        return None

    @staticmethod
    def build_fen(
        state: DetectedBoardState,
        turn_override: Optional[str] = None,
        prev_grid: Optional[List[List[str]]] = None,
        prev_fen: Optional[str] = None,
        castling: str = "KQkq",
        ep: str = "-",
        halfmove: int = 0,
        fullmove: int = 1,
    ) -> str:
        board_part = state.to_board_fen_part()
        turn = (
            turn_override
            if turn_override in ("w", "b")
            else (
                FenBuilder.infer_turn_from_prev_fen(prev_fen, board_part)
                or FenBuilder.infer_turn_from_highlights(state.piece_grid, state.highlighted_squares)
                or FenBuilder.infer_turn_from_diff(prev_grid, state.piece_grid)
                or (state.turn if state.turn in ("w", "b") else None)
                or "w"
            )
        )
        candidate = f"{board_part} {turn} {castling} {ep} {halfmove} {fullmove}"
        try:
            b = chess.Board(candidate)
            rights = ""
            if b.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
                if "K" in castling and b.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
                    rights += "K"
                if "Q" in castling and b.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
                    rights += "Q"
            if b.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
                if "k" in castling and b.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
                    rights += "k"
                if "q" in castling and b.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
                    rights += "q"
            b.set_castling_fen(rights or "-")
            return b.fen()
        except ValueError:
            return candidate
