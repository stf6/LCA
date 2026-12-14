from __future__ import annotations

import math
from typing import List, Optional
import chess

from ..models import MoveClassification, PlayedMoveReview, PvLine


def cp_to_win_prob(cp: Optional[int], mate_in: Optional[int] = None) -> float:
    """Convert centipawn evaluation or mate-in-N to side-to-move win probability in [0.0, 1.0]."""
    if mate_in is not None:
        return 1.0 if mate_in > 0 else 0.0
    if cp is None:
        return 0.5
    return 1.0 / (1.0 + math.exp(-0.00368208 * float(cp)))


class MoveQualityClassifier:
    """Classifies moves and PV lines into Brilliant, Great, Best, Good, Inaccuracy, Mistake, and Blunder."""

    @staticmethod
    def is_piece_sacrifice(board: chess.Board, move: chess.Move) -> bool:
        piece_val = {
            chess.PAWN: 1,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.ROOK: 5,
            chess.QUEEN: 9,
            chess.KING: 100,
        }
        mover = board.piece_at(move.from_square)
        if mover is None or mover.piece_type == chess.KING:
            return False

        if not board.is_capture(move):
            opp = not board.turn
            nxt = board.copy()
            nxt.push(move)
            if piece_val[mover.piece_type] >= 3 and nxt.is_attacked_by(opp, move.to_square):
                attackers = nxt.attackers(opp, move.to_square)
                defenders = nxt.attackers(board.turn, move.to_square)
                if not defenders:
                    return True
                min_atk = min(
                    piece_val[nxt.piece_at(sq).piece_type]
                    for sq in attackers
                    if nxt.piece_at(sq) is not None
                )
                if min_atk < piece_val[mover.piece_type]:
                    return True
            return False

        victim = board.piece_at(move.to_square)
        if victim is None and board.is_en_passant(move):
            victim = chess.Piece(chess.PAWN, not board.turn)
        if victim is None:
            return False
        if piece_val[mover.piece_type] > piece_val[victim.piece_type]:
            nxt = board.copy()
            nxt.push(move)
            if nxt.is_attacked_by(not board.turn, move.to_square):
                return True
        return False

    @classmethod
    def classify_played_move(
        cls,
        board_before: chess.Board,
        move: chess.Move,
        win_prob_before: float,
        win_prob_after: float,
        best_win_prob_after: float,
        second_best_win_prob_after: Optional[float] = None,
    ) -> MoveClassification:
        mover_after = 1.0 - win_prob_after
        mover_best_after = 1.0 - best_win_prob_after
        win_loss = max(0.0, mover_best_after - mover_after)

        if cls.is_piece_sacrifice(board_before, move) and mover_after >= 0.35 and win_loss <= 0.04:
            return MoveClassification.BRILLIANT

        if win_loss <= 0.02 and second_best_win_prob_after is not None:
            mover_second = 1.0 - second_best_win_prob_after
            if (mover_best_after - mover_second) >= 0.12 and mover_after >= 0.50:
                return MoveClassification.GREAT

        if win_loss <= 0.015:
            return MoveClassification.BEST
        if win_loss <= 0.05:
            return MoveClassification.GOOD
        if win_loss <= 0.12:
            return MoveClassification.INACCURACY
        if win_loss <= 0.22:
            return MoveClassification.MISTAKE
        return MoveClassification.BLUNDER

    @classmethod
    def review_played_move(
        cls,
        prev_fen: str,
        move: chess.Move,
        prev_pvs: List[PvLine],
        curr_pvs: List[PvLine],
    ) -> Optional[PlayedMoveReview]:
        if not prev_pvs or not curr_pvs:
            return None
        try:
            board_before = chess.Board(prev_fen)
            if move not in board_before.legal_moves:
                return None
            san_move = board_before.san(move)
        except ValueError:
            return None

        wp_before = prev_pvs[0].win_prob
        best_opp_wp_after = 1.0 - prev_pvs[0].win_prob
        second_opp_wp_after = (1.0 - prev_pvs[1].win_prob) if len(prev_pvs) > 1 else None
        actual_opp_wp_after = curr_pvs[0].win_prob

        cls_tag = cls.classify_played_move(
            board_before=board_before,
            move=move,
            win_prob_before=wp_before,
            win_prob_after=actual_opp_wp_after,
            best_win_prob_after=best_opp_wp_after,
            second_best_win_prob_after=second_opp_wp_after,
        )
        return PlayedMoveReview(
            uci_move=move.uci(),
            san_move=san_move,
            to_square=chess.square_name(move.to_square),
            classification=cls_tag,
            eval_label=curr_pvs[0].score_label,
        )

    @classmethod
    def annotate_pv_lines(cls, board: chess.Board, lines: List[PvLine]) -> List[PvLine]:
        if not lines:
            return lines
        for line in lines:
            line.win_prob = cp_to_win_prob(line.score_cp, line.mate_in)

        best_wp = lines[0].win_prob
        second_wp = lines[1].win_prob if len(lines) > 1 else None

        for idx, line in enumerate(lines):
            if idx == 0:
                mv = None
                if line.uci_moves:
                    try:
                        cand = chess.Move.from_uci(line.uci_moves[0])
                        if cand in board.legal_moves:
                            mv = cand
                    except ValueError:
                        mv = None
                if mv is not None and cls.is_piece_sacrifice(board, mv) and best_wp >= 0.35:
                    line.classification = MoveClassification.BRILLIANT
                elif second_wp is not None and (best_wp - second_wp) >= 0.12 and best_wp >= 0.50:
                    line.classification = MoveClassification.GREAT
                else:
                    line.classification = MoveClassification.BEST
            else:
                wp_drop = max(0.0, best_wp - line.win_prob)
                if wp_drop <= 0.05:
                    line.classification = MoveClassification.GOOD
                elif wp_drop <= 0.12:
                    line.classification = MoveClassification.INACCURACY
                elif wp_drop <= 0.22:
                    line.classification = MoveClassification.MISTAKE
                else:
                    line.classification = MoveClassification.BLUNDER
        return lines
