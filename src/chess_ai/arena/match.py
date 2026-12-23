"""Head-to-head match runner and CLI for comparing engine configurations."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import chess

from chess_ai.arena.elo import elo_diff, should_promote, win_rate
from chess_ai.core.interfaces import Evaluator
from chess_ai.eval.heuristic import HeuristicEvaluator
from chess_ai.eval.neural import NeuralEvaluator
from chess_ai.search.alphabeta import SearchEngine

DEFAULT_OPENINGS_PATH = Path("data/openings.epd")


@dataclass(slots=True)
class EngineConfig:
    """Configuration for a single arena competitor."""

    name: str
    evaluator: Evaluator
    max_depth: int = 2
    movetime_ms: float | None = None


@dataclass(slots=True)
class MatchResult:
    """Summary statistics from a head-to-head match from engine A's perspective."""

    name_a: str
    name_b: str
    wins: int
    draws: int
    losses: int
    total_games: int
    score_rate: float
    elo_delta: float
    promote: bool


def load_openings(path: Path = DEFAULT_OPENINGS_PATH) -> list[tuple[str, chess.Board]]:
    """Load opening positions from an EPD file."""
    openings: list[tuple[str, chess.Board]] = []
    for index, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        board, ops = chess.Board.from_epd(line)
        if not board.is_valid():
            raise ValueError(f"Invalid EPD opening at line {index}: {line}")
        raw_id = ops.get("id", f"opening_{index}")
        name = str(raw_id)
        openings.append((name, board))
    return openings


def play_game(
    white_engine: SearchEngine,
    white_cfg: EngineConfig,
    black_engine: SearchEngine,
    black_cfg: EngineConfig,
    start_board: chess.Board,
    max_plies: int = 200,
) -> float:
    """Play a single game and return 1.0 (White win), 0.5 (draw), or 0.0 (Black win)."""
    white_engine.clear_cache()
    black_engine.clear_cache()
    board = start_board.copy()

    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        if board.turn == chess.WHITE:
            result = white_engine.search(
                board,
                max_depth=white_cfg.max_depth,
                movetime_ms=white_cfg.movetime_ms,
            )
        else:
            result = black_engine.search(
                board,
                max_depth=black_cfg.max_depth,
                movetime_ms=black_cfg.movetime_ms,
            )
        if result.best_move is None or result.best_move not in board.legal_moves:
            break
        board.push(result.best_move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == chess.WHITE else 0.0


def run_match(
    cfg_a: EngineConfig,
    cfg_b: EngineConfig,
    openings: list[tuple[str, chess.Board]],
    max_plies: int = 200,
    gate_threshold: float = 0.55,
    min_games: int = 10,
) -> MatchResult:
    """Play paired games (color-swapped) for every opening position."""
    engine_a = SearchEngine(cfg_a.evaluator)
    engine_b = SearchEngine(cfg_b.evaluator)

    wins = 0
    draws = 0
    losses = 0

    for _name, start_board in openings:
        # Game 1: A plays White, B plays Black.
        score_white = play_game(engine_a, cfg_a, engine_b, cfg_b, start_board, max_plies)
        if score_white == 1.0:
            wins += 1
        elif score_white == 0.0:
            losses += 1
        else:
            draws += 1

        # Game 2: B plays White, A plays Black.
        score_white = play_game(engine_b, cfg_b, engine_a, cfg_a, start_board, max_plies)
        if score_white == 0.0:
            wins += 1
        elif score_white == 1.0:
            losses += 1
        else:
            draws += 1

    total = wins + draws + losses
    rate = win_rate(wins, draws, losses)
    return MatchResult(
        name_a=cfg_a.name,
        name_b=cfg_b.name,
        wins=wins,
        draws=draws,
        losses=losses,
        total_games=total,
        score_rate=rate,
        elo_delta=elo_diff(rate),
        promote=should_promote(wins, draws, losses, threshold=gate_threshold, min_games=min_games),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a paired chess arena match and estimate Elo.")
    parser.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS_PATH)
    parser.add_argument("--pairs", type=int, default=None, help="Limit number of opening pairs.")
    parser.add_argument("--name-a", type=str, default="EngineA")
    parser.add_argument("--name-b", type=str, default="EngineB")
    parser.add_argument("--depth-a", type=int, default=2)
    parser.add_argument("--depth-b", type=int, default=2)
    parser.add_argument("--movetime-a", type=float, default=None)
    parser.add_argument("--movetime-b", type=float, default=None)
    parser.add_argument(
        "--weights-a",
        type=Path,
        default=None,
        help="Optional .npz weights for Engine A (defaults to HeuristicEvaluator).",
    )
    parser.add_argument(
        "--weights-b",
        type=Path,
        default=None,
        help="Optional .npz weights for Engine B (defaults to HeuristicEvaluator).",
    )
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--gate-threshold", type=float, default=0.55)
    parser.add_argument("--min-games", type=int, default=10)
    return parser


def _make_evaluator(weights: Path | None) -> Evaluator:
    if weights is not None:
        return NeuralEvaluator(weights)
    return HeuristicEvaluator()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running arena matches."""
    args = _build_parser().parse_args(argv)
    openings = load_openings(args.openings)
    if args.pairs is not None:
        openings = openings[: max(0, args.pairs)]

    if not openings:
        print("No openings selected; exiting.", flush=True)
        return 1

    cfg_a = EngineConfig(
        name=args.name_a,
        evaluator=_make_evaluator(args.weights_a),
        max_depth=args.depth_a,
        movetime_ms=args.movetime_a,
    )
    cfg_b = EngineConfig(
        name=args.name_b,
        evaluator=_make_evaluator(args.weights_b),
        max_depth=args.depth_b,
        movetime_ms=args.movetime_b,
    )

    result = run_match(
        cfg_a,
        cfg_b,
        openings,
        max_plies=args.max_plies,
        gate_threshold=args.gate_threshold,
        min_games=args.min_games,
    )
    print(f"Match: {result.name_a} vs {result.name_b}", flush=True)
    print(f"Games: {result.total_games} (W/D/L: {result.wins}/{result.draws}/{result.losses})")
    print(f"Score: {result.score_rate * 100:.1f}%", flush=True)
    print(f"Elo diff ({result.name_a} - {result.name_b}): {result.elo_delta:+.1f}", flush=True)
    print(f"Gating promote: {result.promote}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
