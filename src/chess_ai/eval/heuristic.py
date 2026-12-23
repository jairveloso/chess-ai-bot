"""Tapered heuristic evaluator using PeSTO material values and piece-square tables."""

from __future__ import annotations

import chess

# PeSTO midgame and endgame material values (centipawns).
MG_VALUE: dict[chess.PieceType, int] = {
    chess.PAWN: 82,
    chess.KNIGHT: 337,
    chess.BISHOP: 365,
    chess.ROOK: 477,
    chess.QUEEN: 1025,
    chess.KING: 0,
}

EG_VALUE: dict[chess.PieceType, int] = {
    chess.PAWN: 94,
    chess.KNIGHT: 281,
    chess.BISHOP: 297,
    chess.ROOK: 512,
    chess.QUEEN: 936,
    chess.KING: 0,
}

# Phase weights for tapered evaluation (sum on starting board = 24).
PHASE_WEIGHT: dict[chess.PieceType, int] = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
    chess.KING: 0,
}
MAX_PHASE = 24

# Piece-square tables laid out from White's perspective:
# index 0..7 = rank 8 (A8..H8), index 56..63 = rank 1 (A1..H1).
# White pieces are indexed via chess.square_mirror(sq); Black pieces via sq.
# fmt: off
MG_PAWN_TABLE: tuple[int, ...] = (
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
)

EG_PAWN_TABLE: tuple[int, ...] = (
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
)

MG_KNIGHT_TABLE: tuple[int, ...] = (
    -167, -89, -34, -49,  61, -97, -15, -107,
     -73, -41,  72,  36,  23,  62,   7,  -17,
     -47,  60,  37,  65,  84, 129,  73,   44,
      -9,  17,  19,  53,  37,  69,  18,   22,
     -13,   4,  16,  13,  28,  19,  21,   -8,
     -23,  -9,  12,  10,  19,  17,  25,  -16,
     -29, -53, -12,  -3,  -1,  18, -14,  -19,
    -105, -21, -58, -33, -17, -28, -19,  -23,
)

EG_KNIGHT_TABLE: tuple[int, ...] = (
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
)

MG_BISHOP_TABLE: tuple[int, ...] = (
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
)

EG_BISHOP_TABLE: tuple[int, ...] = (
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
)

MG_ROOK_TABLE: tuple[int, ...] = (
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26,
)

EG_ROOK_TABLE: tuple[int, ...] = (
    13, 10, 18, 15, 12,  12,   8,   5,
    11, 13, 13, 11, -3,   3,   8,   3,
     7,  7,  7,  5,  4,  -3,  -5,  -3,
     4,  3, 13,  1,  2,   1,  -1,   2,
     3,  5,  8,  4, -5,  -6,  -8, -11,
    -4,  0, -5, -1, -7, -12,  -8, -16,
    -6, -6,  0,  2, -9,  -9, -11,  -3,
    -9,  2,  3, -1, -5, -13,   4, -20,
)

MG_QUEEN_TABLE: tuple[int, ...] = (
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
)

EG_QUEEN_TABLE: tuple[int, ...] = (
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
)

MG_KING_TABLE: tuple[int, ...] = (
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
)

EG_KING_TABLE: tuple[int, ...] = (
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
)
# fmt: on

MG_PST: dict[chess.PieceType, tuple[int, ...]] = {
    chess.PAWN: MG_PAWN_TABLE,
    chess.KNIGHT: MG_KNIGHT_TABLE,
    chess.BISHOP: MG_BISHOP_TABLE,
    chess.ROOK: MG_ROOK_TABLE,
    chess.QUEEN: MG_QUEEN_TABLE,
    chess.KING: MG_KING_TABLE,
}

EG_PST: dict[chess.PieceType, tuple[int, ...]] = {
    chess.PAWN: EG_PAWN_TABLE,
    chess.KNIGHT: EG_KNIGHT_TABLE,
    chess.BISHOP: EG_BISHOP_TABLE,
    chess.ROOK: EG_ROOK_TABLE,
    chess.QUEEN: EG_QUEEN_TABLE,
    chess.KING: EG_KING_TABLE,
}

# Precomputed combined material + PST tables indexed by [piece_type][square].
_WHITE_MG: dict[chess.PieceType, tuple[int, ...]] = {
    pt: tuple(MG_VALUE[pt] + MG_PST[pt][sq ^ 56] for sq in range(64)) for pt in chess.PIECE_TYPES
}
_WHITE_EG: dict[chess.PieceType, tuple[int, ...]] = {
    pt: tuple(EG_VALUE[pt] + EG_PST[pt][sq ^ 56] for sq in range(64)) for pt in chess.PIECE_TYPES
}
_BLACK_MG: dict[chess.PieceType, tuple[int, ...]] = {
    pt: tuple(MG_VALUE[pt] + MG_PST[pt][sq] for sq in range(64)) for pt in chess.PIECE_TYPES
}
_BLACK_EG: dict[chess.PieceType, tuple[int, ...]] = {
    pt: tuple(EG_VALUE[pt] + EG_PST[pt][sq] for sq in range(64)) for pt in chess.PIECE_TYPES
}


class HeuristicEvaluator:
    """Tapered material + piece-square table evaluator (centipawns, side-to-move POV)."""

    def evaluate(self, board: chess.Board) -> float:
        """Evaluate the given board position in centipawns from the side to move."""
        mg_score = 0
        eg_score = 0
        phase = 0

        for piece_type in chess.PIECE_TYPES:
            w_mg = _WHITE_MG[piece_type]
            w_eg = _WHITE_EG[piece_type]
            b_mg = _BLACK_MG[piece_type]
            b_eg = _BLACK_EG[piece_type]
            weight = PHASE_WEIGHT[piece_type]

            w_bb = board.pieces_mask(piece_type, chess.WHITE)
            while w_bb:
                lsb = w_bb & -w_bb
                sq = lsb.bit_length() - 1
                mg_score += w_mg[sq]
                eg_score += w_eg[sq]
                phase += weight
                w_bb ^= lsb

            b_bb = board.pieces_mask(piece_type, chess.BLACK)
            while b_bb:
                lsb = b_bb & -b_bb
                sq = lsb.bit_length() - 1
                mg_score -= b_mg[sq]
                eg_score -= b_eg[sq]
                phase += weight
                b_bb ^= lsb

        mg_phase = min(phase, MAX_PHASE)
        eg_phase = MAX_PHASE - mg_phase
        score_white = (mg_score * mg_phase + eg_score * eg_phase) / MAX_PHASE
        return score_white if board.turn == chess.WHITE else -score_white
