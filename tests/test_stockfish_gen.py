"""Offline unit tests for Stockfish quiet-position generator using a stub engine."""

from __future__ import annotations

import random
from typing import Any

import chess
import chess.engine
import numpy as np
import pytest

from chess_ai.core.encoding import MAX_ACTIVE_FEATURES, PAD_INDEX
from chess_ai.eval.heuristic import HeuristicEvaluator
from chess_ai.training.dataset import cp_to_wdl
from chess_ai.training.stockfish_gen import (
    evaluate_quiet_position,
    generate_candidate_board,
    generate_samples_with_engine,
    perturb_board_material,
)


class _StubEngine:
    """Deterministic fake UCI engine returning configurable scores and PVs offline."""

    def __init__(self, mode: str = "quiet_heuristic") -> None:
        self._mode = mode
        self._evaluator = HeuristicEvaluator()

    def _pick_quiet_pv(self, board: chess.Board) -> list[chess.Move]:
        tmp = board.copy(stack=False)
        pv: list[chess.Move] = []
        for _ in range(2):
            quiet_move = next(
                (
                    m
                    for m in tmp.legal_moves
                    if not tmp.is_capture(m) and m.promotion is None and not tmp.gives_check(m)
                ),
                None,
            )
            if quiet_move is None:
                break
            pv.append(quiet_move)
            tmp.push(quiet_move)
        return pv

    def analyse(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
    ) -> dict[str, Any]:
        _ = limit
        if self._mode == "mate":
            pv = list(board.legal_moves)[:2]
            return {"score": chess.engine.PovScore(chess.engine.Mate(2), board.turn), "pv": pv}
        if self._mode == "tactical_capture":
            cap = next((m for m in board.legal_moves if board.is_capture(m)), None)
            pv = [cap] if cap is not None else []
            return {"score": chess.engine.PovScore(chess.engine.Cp(150), board.turn), "pv": pv}
        if self._mode == "fixed_white_plus_300":
            pv = self._pick_quiet_pv(board)
            return {"score": chess.engine.PovScore(chess.engine.Cp(300), chess.WHITE), "pv": pv}

        # Default: evaluate with HeuristicEvaluator from STM perspective and return quiet PV.
        cp_stm = int(round(self._evaluator.evaluate(board)))
        pv = self._pick_quiet_pv(board)
        return {"score": chess.engine.PovScore(chess.engine.Cp(cp_stm), board.turn), "pv": pv}


def test_perturb_board_material_removes_non_king_pieces_cleanly() -> None:
    rng = random.Random(42)
    base = chess.Board()
    base_count = len(base.piece_map())

    perturbed_seen = 0
    for _ in range(20):
        candidate = perturb_board_material(base, rng)
        if candidate is None:
            continue
        perturbed_seen += 1
        assert candidate.is_valid()
        assert not candidate.is_check()
        assert len(candidate.pieces(chess.KING, chess.WHITE)) == 1
        assert len(candidate.pieces(chess.KING, chess.BLACK)) == 1
        removed = base_count - len(candidate.piece_map())
        assert removed in (1, 2)

    assert perturbed_seen >= 15


def test_generate_candidate_board_produces_valid_quiet_states() -> None:
    rng = random.Random(7)
    opening_fens = [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    ]
    for _ in range(25):
        board = generate_candidate_board(opening_fens, rng, perturb_prob=0.45)
        assert board.is_valid()
        assert not board.is_check()
        assert not board.is_game_over()


def test_evaluate_quiet_position_filtering_and_stm_pov() -> None:
    start = chess.Board()
    assert evaluate_quiet_position(_StubEngine("mate"), start) is None

    # Position with a forced capture PV must be rejected.
    cap_board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    assert evaluate_quiet_position(_StubEngine("tactical_capture"), cap_board) is None

    # Position in check must be rejected before querying engine.
    check_board = chess.Board("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1")
    assert evaluate_quiet_position(_StubEngine("quiet_heuristic"), check_board) is None

    # White +300 cp on Black's turn => Black STM is -300 cp.
    black_turn = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    evaluated = evaluate_quiet_position(_StubEngine("fixed_white_plus_300"), black_turn)
    assert evaluated is not None
    idx, target = evaluated
    assert idx.shape == (MAX_ACTIVE_FEATURES,)
    assert target == pytest.approx(cp_to_wdl(-300.0), abs=1e-6)


def test_generate_samples_with_stub_engine_offline() -> None:
    engine = _StubEngine("quiet_heuristic")
    opening_fens = [chess.STARTING_FEN]
    indices, targets, attempts = generate_samples_with_engine(
        engine=engine,
        opening_fens=opening_fens,
        target_samples=20,
        sf_nodes=1500,
        seed=123,
    )
    assert indices.shape == (20, MAX_ACTIVE_FEATURES)
    assert targets.shape == (20,)
    assert attempts >= 20
    assert int(indices.max()) <= PAD_INDEX
    assert np.all((targets > 0.0) & (targets < 1.0))
