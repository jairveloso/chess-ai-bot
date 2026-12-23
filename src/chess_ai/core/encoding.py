"""Deterministic side-to-move (STM) board feature encoding for NNUE-lite."""

from __future__ import annotations

import chess
import numpy as np
from numpy.typing import NDArray

NUM_PIECE_PLANES = 12
NUM_SQUARES = 64
NUM_FEATURES = NUM_PIECE_PLANES * NUM_SQUARES  # 768
MAX_ACTIVE_FEATURES = 32
PAD_INDEX = NUM_FEATURES  # 768

_PIECE_TYPES: tuple[chess.PieceType, ...] = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


def board_to_active_indices(board: chess.Board) -> list[int]:
    """Return active feature indices in [0, 767] from the side-to-move's perspective.

    Planes 0..5 represent own pieces (P, N, B, R, Q, K) and planes 6..11 represent
    opponent pieces (P, N, B, R, Q, K). When Black is to move, squares are vertically
    mirrored (sq ^ 56) so mirrored positions produce identical feature sets.
    """
    stm = board.turn
    opp = not stm
    flip = 0 if stm == chess.WHITE else 56
    pieces_mask = board.pieces_mask
    indices: list[int] = []

    for plane_idx, piece_type in enumerate(_PIECE_TYPES):
        own_base = plane_idx * NUM_SQUARES
        bb = pieces_mask(piece_type, stm)
        while bb:
            lsb = bb & -bb
            sq = (lsb.bit_length() - 1) ^ flip
            indices.append(own_base + sq)
            bb ^= lsb

        opp_base = (plane_idx + 6) * NUM_SQUARES
        bb = pieces_mask(piece_type, opp)
        while bb:
            lsb = bb & -bb
            sq = (lsb.bit_length() - 1) ^ flip
            indices.append(opp_base + sq)
            bb ^= lsb

    return indices


def board_to_padded_indices(board: chess.Board) -> NDArray[np.uint16]:
    """Return a fixed-length uint16 array of shape (32,) padded with PAD_INDEX (768)."""
    active = board_to_active_indices(board)
    arr = np.full(MAX_ACTIVE_FEATURES, PAD_INDEX, dtype=np.uint16)
    count = min(len(active), MAX_ACTIVE_FEATURES)
    if count > 0:
        arr[:count] = active[:count]
    return arr


def board_to_dense(board: chess.Board) -> NDArray[np.float32]:
    """Return a dense float32 binary feature vector of shape (768,) in STM perspective."""
    vec = np.zeros(NUM_FEATURES, dtype=np.float32)
    indices = board_to_active_indices(board)
    if indices:
        vec[indices] = 1.0
    return vec
