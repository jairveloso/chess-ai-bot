"""Core protocols shared between search and evaluation modules."""

from __future__ import annotations

from typing import Protocol

import chess


class Evaluator(Protocol):
    """Protocol for position evaluators decoupled from the search algorithm."""

    def evaluate(self, board: chess.Board) -> float:
        """Return a static score in centipawns from the side-to-move's perspective."""
        ...
