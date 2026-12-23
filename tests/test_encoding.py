"""Unit tests for deterministic STM board encoding and mirror symmetry."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from chess_ai.core.encoding import (
    MAX_ACTIVE_FEATURES,
    NUM_FEATURES,
    PAD_INDEX,
    board_to_active_indices,
    board_to_dense,
    board_to_padded_indices,
)


def test_startpos_feature_count_and_bounds() -> None:
    board = chess.Board()
    indices = board_to_active_indices(board)
    assert len(indices) == 32
    assert len(set(indices)) == 32
    assert all(0 <= idx < NUM_FEATURES for idx in indices)

    dense = board_to_dense(board)
    assert dense.shape == (NUM_FEATURES,)
    assert dense.dtype == np.float32
    assert float(dense.sum()) == 32.0

    padded = board_to_padded_indices(board)
    assert padded.shape == (MAX_ACTIVE_FEATURES,)
    assert padded.dtype == np.uint16
    assert int(np.sum(padded == PAD_INDEX)) == 0


@pytest.mark.parametrize(
    "fen",
    [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "rnbqk2r/pp2bppp/4pn2/2pp4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 2 5",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/8/8/3q4/8/2N5/5PPP/4K3 b - - 0 1",
    ],
)
def test_exact_mirror_symmetry(fen: str) -> None:
    board = chess.Board(fen)
    mirrored = board.mirror()

    idx_orig = sorted(board_to_active_indices(board))
    idx_mirr = sorted(board_to_active_indices(mirrored))
    assert idx_orig == idx_mirr

    dense_orig = board_to_dense(board)
    dense_mirr = board_to_dense(mirrored)
    assert np.array_equal(dense_orig, dense_mirr)


def test_padding_for_sparse_endgame() -> None:
    board = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    indices = board_to_active_indices(board)
    assert len(indices) == 3
    padded = board_to_padded_indices(board)
    assert int(np.sum(padded == PAD_INDEX)) == MAX_ACTIVE_FEATURES - 3
