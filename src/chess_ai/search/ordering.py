"""Move ordering heuristics: TT move, MVV-LVA captures, promotions, and killer moves."""

from __future__ import annotations

import chess

MAX_PLY = 128

PIECE_VALUE: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20_000,
}

TT_MOVE_SCORE = 1_000_000
CAPTURE_BASE_SCORE = 100_000
PROMOTION_BASE_SCORE = 50_000
KILLER_1_SCORE = 10_000
KILLER_2_SCORE = 9_000


class KillerTable:
    """Stores up to two quiet killer moves per search ply."""

    def __init__(self, max_ply: int = MAX_PLY) -> None:
        self._max_ply = max_ply
        self._slots: list[list[chess.Move | None]] = [[None, None] for _ in range(max_ply)]

    def clear(self) -> None:
        """Reset all killer move slots."""
        for slot in self._slots:
            slot[0] = None
            slot[1] = None

    def add(self, ply: int, move: chess.Move) -> None:
        """Record a quiet move that caused a beta cutoff at the given ply."""
        if ply < 0 or ply >= self._max_ply:
            return
        slot = self._slots[ply]
        if slot[0] != move:
            slot[1] = slot[0]
            slot[0] = move

    def get(self, ply: int) -> tuple[chess.Move | None, chess.Move | None]:
        """Return the two killer moves for the given ply."""
        if ply < 0 or ply >= self._max_ply:
            return (None, None)
        slot = self._slots[ply]
        return (slot[0], slot[1])


def _mvv_lva_score(board: chess.Board, move: chess.Move) -> int:
    """Compute Most Valuable Victim - Least Valuable Aggressor score for a capture."""
    if board.is_en_passant(move):
        victim_type: chess.PieceType | None = chess.PAWN
    else:
        victim_type = board.piece_type_at(move.to_square)
    attacker_type = board.piece_type_at(move.from_square)

    victim_val = PIECE_VALUE[victim_type] if victim_type is not None else 0
    attacker_val = PIECE_VALUE[attacker_type] if attacker_type is not None else 0
    promo_bonus = PIECE_VALUE[move.promotion] if move.promotion is not None else 0
    return victim_val * 10 - attacker_val + promo_bonus


def score_move(
    board: chess.Board,
    move: chess.Move,
    tt_move: chess.Move | None = None,
    killers: tuple[chess.Move | None, chess.Move | None] = (None, None),
) -> int:
    """Assign an ordering priority score to a legal move."""
    if move == tt_move:
        return TT_MOVE_SCORE
    if board.is_capture(move):
        return CAPTURE_BASE_SCORE + _mvv_lva_score(board, move)
    if move.promotion is not None:
        return PROMOTION_BASE_SCORE + PIECE_VALUE[move.promotion]
    if move == killers[0]:
        return KILLER_1_SCORE
    if move == killers[1]:
        return KILLER_2_SCORE
    return 0


def order_moves(
    board: chess.Board,
    moves: list[chess.Move],
    tt_move: chess.Move | None = None,
    killers: tuple[chess.Move | None, chess.Move | None] = (None, None),
) -> list[chess.Move]:
    """Sort legal moves from highest to lowest search priority."""
    return sorted(
        moves,
        key=lambda m: score_move(board, m, tt_move=tt_move, killers=killers),
        reverse=True,
    )


def order_captures(board: chess.Board, moves: list[chess.Move]) -> list[chess.Move]:
    """Sort tactical moves (captures and promotions) for quiescence search."""
    return sorted(
        moves,
        key=lambda m: (
            (CAPTURE_BASE_SCORE + _mvv_lva_score(board, m))
            if board.is_capture(m)
            else (PROMOTION_BASE_SCORE + PIECE_VALUE[m.promotion] if m.promotion else 0)
        ),
        reverse=True,
    )
