"""Unit and smoke tests for arena Elo calculations and paired match runner."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from chess_ai.arena.elo import elo_diff, should_promote, win_rate
from chess_ai.arena.match import EngineConfig, load_openings, run_match
from chess_ai.eval.heuristic import HeuristicEvaluator

OPENINGS_PATH = Path(__file__).resolve().parent.parent / "data" / "openings.epd"


def test_win_rate_and_elo_diff() -> None:
    assert win_rate(0, 0, 0) == pytest.approx(0.5)
    assert win_rate(6, 2, 2) == pytest.approx(0.7)

    assert elo_diff(0.5) == pytest.approx(0.0, abs=1e-6)
    assert elo_diff(0.75) > 150.0
    assert elo_diff(0.25) == pytest.approx(-elo_diff(0.75), abs=1e-6)

    # Extremes must be finite and symmetric.
    elo_zero = elo_diff(0.0)
    elo_one = elo_diff(1.0)
    assert math.isfinite(elo_zero)
    assert math.isfinite(elo_one)
    assert elo_zero == pytest.approx(-elo_one, abs=1e-6)
    assert elo_one > 1000.0


def test_should_promote() -> None:
    assert not should_promote(5, 0, 0, threshold=0.55, min_games=10)
    assert should_promote(5, 5, 0, threshold=0.55, min_games=10)
    assert should_promote(6, 0, 4, threshold=0.55, min_games=10)
    assert not should_promote(5, 1, 4, threshold=0.55, min_games=10)
    assert not should_promote(11, 0, 9, threshold=0.55, min_games=20)


def test_arena_single_opening_pair() -> None:
    openings = load_openings(OPENINGS_PATH)
    assert len(openings) >= 12

    cfg_a = EngineConfig(name="A", evaluator=HeuristicEvaluator(), max_depth=1)
    cfg_b = EngineConfig(name="B", evaluator=HeuristicEvaluator(), max_depth=1)
    result = run_match(cfg_a, cfg_b, openings[:1], max_plies=40, min_games=2)

    assert result.total_games == 2
    assert result.wins + result.draws + result.losses == 2
    assert 0.0 <= result.score_rate <= 1.0
    assert math.isfinite(result.elo_delta)
