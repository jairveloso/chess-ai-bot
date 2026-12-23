"""Parallel quiet-position dataset generator evaluated by an external UCI engine (Stockfish)."""

from __future__ import annotations

import argparse
import random
import shutil
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import chess
import chess.engine
import numpy as np
from numpy.typing import NDArray

from chess_ai.core.encoding import MAX_ACTIVE_FEATURES, PAD_INDEX, board_to_padded_indices
from chess_ai.training.dataset import (
    cp_to_wdl,
    format_shard_integrity_report,
    is_quiet_pv,
    save_shard_npz,
)
from chess_ai.training.model import SCALE_CP

DEFAULT_OPENINGS_PATH = Path("data/openings.epd")
PERTURB_PROBABILITY = 0.45
PERTURB_MIN_PIECES = 18
PERTURB_MAX_PIECES = 32


class EngineLike(Protocol):
    """Minimal UCI engine interface compatible with chess.engine.SimpleEngine."""

    def analyse(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
    ) -> Mapping[str, Any]:
        """Return analysis info mapping containing 'score' and 'pv'."""
        ...


def find_stockfish_binary(explicit_path: str | None = None) -> str:
    """Locate a Stockfish executable from explicit path, PATH, or standard Linux locations."""
    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    which_sf = shutil.which("stockfish")
    if which_sf:
        candidates.append(which_sf)
    candidates.extend(["/usr/games/stockfish", "/usr/local/bin/stockfish"])

    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return str(path)
    raise FileNotFoundError(
        "Stockfish executable not found. Pass --stockfish <path> or install stockfish."
    )


def load_opening_fens(openings_path: Path = DEFAULT_OPENINGS_PATH) -> list[str]:
    """Load opening FENs from an EPD file, falling back to the standard starting position."""
    if not openings_path.is_file():
        return [chess.STARTING_FEN]

    fens: list[str] = []
    for raw_line in openings_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            board, _ = chess.Board.from_epd(line)
        except ValueError:
            continue
        if board.is_valid():
            fens.append(board.fen())

    return fens if fens else [chess.STARTING_FEN]


def perturb_board_material(board: chess.Board, rng: random.Random) -> chess.Board | None:
    """Remove 1 or 2 random non-king pieces from one side to create clean material imbalances."""
    side = rng.choice((chess.WHITE, chess.BLACK))
    removable = [
        sq
        for sq, piece in board.piece_map().items()
        if piece.color == side and piece.piece_type != chess.KING
    ]
    if not removable:
        return None

    num_remove = rng.choice((1, 2)) if len(removable) >= 2 else 1
    chosen_squares = rng.sample(removable, k=num_remove)

    candidate = board.copy(stack=False)
    for sq in chosen_squares:
        candidate.remove_piece_at(sq)

    # Clear castling rights if a rook or king was affected and ensure legality.
    candidate.castling_rights = candidate.clean_castling_rights()
    candidate.ep_square = None

    if not candidate.is_valid() or candidate.is_check() or candidate.is_game_over():
        return None
    return candidate


def generate_candidate_board(
    opening_fens: list[str],
    rng: random.Random,
    perturb_prob: float = PERTURB_PROBABILITY,
) -> chess.Board:
    """Walk 4..40 random legal plies from an opening and optionally apply clean material removal."""
    for _ in range(32):
        board = chess.Board(rng.choice(opening_fens))
        walk_plies = rng.randint(4, 40)
        for _ in range(walk_plies):
            if board.is_game_over():
                break
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break
            board.push(rng.choice(legal_moves))

        if board.is_game_over() or board.is_check():
            continue

        piece_count = len(board.piece_map())
        if PERTURB_MIN_PIECES <= piece_count <= PERTURB_MAX_PIECES and rng.random() < perturb_prob:
            perturbed = perturb_board_material(board, rng)
            if perturbed is not None:
                return perturbed
        return board

    return chess.Board()


def evaluate_quiet_position(
    engine: EngineLike,
    board: chess.Board,
    sf_nodes: int = 1500,
    scale_cp: float = SCALE_CP,
) -> tuple[NDArray[np.uint16], float] | None:
    """Evaluate a board with a UCI engine and accept only strictly quiet non-mate positions."""
    if board.is_check() or board.is_game_over():
        return None

    info = engine.analyse(board, chess.engine.Limit(nodes=sf_nodes))
    score = info.get("score")
    pv = info.get("pv")
    if score is None or not isinstance(pv, list) or not pv:
        return None
    if score.is_mate():
        return None

    pv_moves = [m for m in pv[:2] if isinstance(m, chess.Move)]
    if not is_quiet_pv(board, pv_moves, plies=2):
        return None

    cp_stm = score.pov(board.turn).score()
    if cp_stm is None:
        return None

    indices = board_to_padded_indices(board)
    target = cp_to_wdl(float(cp_stm), scale_cp=scale_cp)
    return indices, target


def generate_samples_with_engine(
    engine: EngineLike,
    opening_fens: list[str],
    target_samples: int,
    sf_nodes: int = 1500,
    seed: int = 42,
    scale_cp: float = SCALE_CP,
    max_attempts: int | None = None,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], int]:
    """Generate `target_samples` quiet positions using an already-opened engine instance."""
    rng = random.Random(seed)
    indices = np.full((target_samples, MAX_ACTIVE_FEATURES), PAD_INDEX, dtype=np.uint16)
    targets = np.zeros(target_samples, dtype=np.float32)

    count = 0
    attempts = 0
    attempt_limit = max_attempts if max_attempts is not None else max(target_samples * 40, 1000)

    while count < target_samples and attempts < attempt_limit:
        attempts += 1
        board = generate_candidate_board(opening_fens, rng)
        evaluated = evaluate_quiet_position(engine, board, sf_nodes=sf_nodes, scale_cp=scale_cp)
        if evaluated is None:
            continue
        idx_row, target = evaluated
        indices[count] = idx_row
        targets[count] = target
        count += 1

    return indices[:count], targets[:count], attempts


def _worker_generate(
    stockfish_path: str,
    opening_fens: list[str],
    target_samples: int,
    sf_nodes: int,
    seed: int,
    scale_cp: float,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], int]:
    """Worker entrypoint: opens one Stockfish process, collects quiet samples, closes cleanly."""
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    try:
        return generate_samples_with_engine(
            engine=engine,
            opening_fens=opening_fens,
            target_samples=target_samples,
            sf_nodes=sf_nodes,
            seed=seed,
            scale_cp=scale_cp,
        )
    finally:
        engine.quit()


def generate_stockfish_dataset(
    stockfish_path: str,
    max_samples: int,
    sf_nodes: int = 1500,
    workers: int = 2,
    openings_path: Path = DEFAULT_OPENINGS_PATH,
    seed: int = 42,
    scale_cp: float = SCALE_CP,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Generate a quiet Stockfish-evaluated dataset using 1 or more parallel worker processes."""
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    effective_workers = max(1, min(workers, max_samples))
    opening_fens = load_opening_fens(openings_path)

    base_quota = max_samples // effective_workers
    remainder = max_samples % effective_workers
    quotas = [base_quota + (1 if i < remainder else 0) for i in range(effective_workers)]

    all_indices: list[NDArray[np.uint16]] = []
    all_targets: list[NDArray[np.float32]] = []
    total_attempts = 0

    if effective_workers == 1:
        idx, tgt, attempts = _worker_generate(
            stockfish_path, opening_fens, quotas[0], sf_nodes, seed, scale_cp
        )
        all_indices.append(idx)
        all_targets.append(tgt)
        total_attempts += attempts
    else:
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            futures = [
                pool.submit(
                    _worker_generate,
                    stockfish_path,
                    opening_fens,
                    quota,
                    sf_nodes,
                    seed + i * 10_000,
                    scale_cp,
                )
                for i, quota in enumerate(quotas)
            ]
            for fut in futures:
                idx, tgt, attempts = fut.result()
                all_indices.append(idx)
                all_targets.append(tgt)
                total_attempts += attempts

    indices = np.concatenate(all_indices, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    rate = (100.0 * len(targets) / total_attempts) if total_attempts > 0 else 0.0
    print(
        f"Stockfish quiet gen stats: attempts={total_attempts:,} | "
        f"accepted={len(targets):,} ({rate:.1f}%) | workers={effective_workers} | nodes={sf_nodes}",
        flush=True,
    )
    return indices, targets


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate quiet chess positions evaluated by Stockfish into a .npz shard."
    )
    parser.add_argument(
        "--stockfish",
        type=str,
        default=None,
        help="Path to Stockfish binary (autodetects PATH and /usr/games/stockfish if omitted).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz shard path.")
    parser.add_argument("--max-samples", type=int, default=150_000)
    parser.add_argument("--sf-nodes", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale-cp", type=float, default=SCALE_CP)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stockfish quiet dataset generation."""
    args = _build_parser().parse_args(argv)
    sf_binary = find_stockfish_binary(args.stockfish)
    indices, targets = generate_stockfish_dataset(
        stockfish_path=sf_binary,
        max_samples=args.max_samples,
        sf_nodes=args.sf_nodes,
        workers=args.workers,
        openings_path=args.openings,
        seed=args.seed,
        scale_cp=args.scale_cp,
    )
    save_shard_npz(args.output, indices, targets)
    print(f"Saved {len(targets):,} Stockfish quiet samples to {args.output}", flush=True)
    print(format_shard_integrity_report(indices, targets), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
