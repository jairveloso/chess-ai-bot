"""Tactical puzzle suite verifying SearchEngine finds expected winning moves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import chess
import pytest

from chess_ai.eval.heuristic import HeuristicEvaluator
from chess_ai.search.alphabeta import SearchEngine

PUZZLES_PATH = Path(__file__).resolve().parent.parent / "data" / "puzzles.json"


class Puzzle(TypedDict):
    id: str
    category: str
    description: str
    fen: str
    best_moves: list[str]
    depth: int


def _load_puzzles() -> list[Puzzle]:
    raw: list[Puzzle] = json.loads(PUZZLES_PATH.read_text(encoding="utf-8"))
    return raw


PUZZLES = _load_puzzles()


def test_minimum_puzzle_count() -> None:
    assert len(PUZZLES) >= 15


@pytest.mark.parametrize("puzzle", PUZZLES, ids=lambda p: p["id"])
def test_search_solves_puzzle(puzzle: Puzzle) -> None:
    board = chess.Board(puzzle["fen"])
    assert board.is_valid(), f"Invalid FEN for {puzzle['id']}: {puzzle['fen']}"

    expected_moves = set(puzzle["best_moves"])
    for move_uci in expected_moves:
        move = chess.Move.from_uci(move_uci)
        assert move in board.legal_moves, f"Illegal expected move {move_uci} in {puzzle['id']}"

    engine = SearchEngine(HeuristicEvaluator())
    result = engine.search(board, max_depth=puzzle["depth"])
    assert result.best_move is not None, f"No move returned for {puzzle['id']}"
    assert result.best_move.uci() in expected_moves, (
        f"Puzzle {puzzle['id']}: got {result.best_move.uci()}, expected one of {expected_moves}"
    )
    assert result.pv, f"Empty PV for {puzzle['id']}"
    assert result.pv[0] == result.best_move
