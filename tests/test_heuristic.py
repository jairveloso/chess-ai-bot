"""Unit tests for HeuristicEvaluator symmetry and material scoring."""

from __future__ import annotations

import chess
import pytest

from chess_ai.eval.heuristic import HeuristicEvaluator


@pytest.fixture
def evaluator() -> HeuristicEvaluator:
    return HeuristicEvaluator()


def test_startpos_is_symmetric_zero(evaluator: HeuristicEvaluator) -> None:
    board = chess.Board()
    score = evaluator.evaluate(board)
    assert score == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "fen",
    [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "rnbqk2r/pp2bppp/4pn2/2pp4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 2 5",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ],
)
def test_mirror_symmetry(evaluator: HeuristicEvaluator, fen: str) -> None:
    board = chess.Board(fen)
    mirrored = board.mirror()
    assert evaluator.evaluate(board) == pytest.approx(evaluator.evaluate(mirrored), abs=1e-6)


def test_material_advantage_sign_white_and_black(evaluator: HeuristicEvaluator) -> None:
    # White up a queen (Black missing queen on d8).
    white_up_fen = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    white_board = chess.Board(white_up_fen)
    assert evaluator.evaluate(white_board) > 800.0

    # Same position, Black to move -> strongly negative from Black's POV.
    white_board.turn = chess.BLACK
    assert evaluator.evaluate(white_board) < -800.0

    # Black up a rook (White missing rook on a1), Black to move -> strongly positive.
    black_up_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR b Kkq - 0 1"
    black_board = chess.Board(black_up_fen)
    assert evaluator.evaluate(black_board) > 400.0
