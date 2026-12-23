"""Elo difference estimation and gating decision helpers."""

from __future__ import annotations

import math

_MIN_SCORE_RATE = 1e-3
_MAX_SCORE_RATE = 1.0 - _MIN_SCORE_RATE


def win_rate(wins: int, draws: int, losses: int) -> float:
    """Compute score rate in [0.0, 1.0] from wins, draws, and losses."""
    total = wins + draws + losses
    if total <= 0:
        return 0.5
    return (wins + 0.5 * draws) / total


def elo_diff(score_rate: float) -> float:
    """Compute logistic Elo difference from a player's score rate (safe at 0% and 100%)."""
    clamped = min(max(score_rate, _MIN_SCORE_RATE), _MAX_SCORE_RATE)
    return -400.0 * math.log10((1.0 / clamped) - 1.0)


def should_promote(
    wins: int,
    draws: int,
    losses: int,
    threshold: float = 0.55,
    min_games: int = 10,
) -> bool:
    """Return True if a candidate passes the gating threshold with enough games."""
    total = wins + draws + losses
    if total < min_games:
        return False
    return win_rate(wins, draws, losses) > threshold
