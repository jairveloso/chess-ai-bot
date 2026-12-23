"""Dataset utilities: streaming Lichess eval parser (.jsonl/.jsonl.zst) and synthetic generator."""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import chess
import numpy as np
import zstandard as zstd
from numpy.typing import NDArray

from chess_ai.core.encoding import MAX_ACTIVE_FEATURES, PAD_INDEX, board_to_padded_indices
from chess_ai.eval.heuristic import HeuristicEvaluator
from chess_ai.training.model import SCALE_CP

DEFAULT_LICHESS_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
MATE_CP_VALUE = 3000.0
CLAMP_CP = 2000.0


def cp_to_wdl(cp: float, scale_cp: float = SCALE_CP) -> float:
    """Clamp centipawn score to [-2000, 2000] and map to WDL target in (0, 1) via sigmoid."""
    clamped = max(-CLAMP_CP, min(CLAMP_CP, cp))
    return 1.0 / (1.0 + math.exp(-clamped / scale_cp))


def parse_lichess_eval_line(
    line: str,
    scale_cp: float = SCALE_CP,
) -> tuple[NDArray[np.uint16], float] | None:
    """Parse one JSONL record from lichess_db_eval into (padded_indices, wdl_target).

    Lichess evaluations are from White's perspective; this function converts them
    to side-to-move (STM) perspective by negating when board.turn == chess.BLACK.
    """
    stripped = line.strip()
    if not stripped:
        return None
    try:
        record: dict[str, Any] = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    fen = record.get("fen")
    evals = record.get("evals")
    if not isinstance(fen, str) or not isinstance(evals, list) or not evals:
        return None

    best_eval: dict[str, Any] | None = None
    best_depth = -1
    for entry in evals:
        if not isinstance(entry, dict):
            continue
        depth = entry.get("depth", 0)
        pvs = entry.get("pvs")
        if isinstance(depth, int) and isinstance(pvs, list) and pvs and depth > best_depth:
            best_depth = depth
            best_eval = entry

    if best_eval is None:
        return None

    pv0 = best_eval["pvs"][0]
    if not isinstance(pv0, dict):
        return None

    cp_white: float | None = None
    if pv0.get("mate") is not None:
        mate_val = int(pv0["mate"])
        if mate_val > 0:
            cp_white = MATE_CP_VALUE
        elif mate_val < 0:
            cp_white = -MATE_CP_VALUE
        else:
            return None
    elif pv0.get("cp") is not None:
        cp_white = float(pv0["cp"])

    if cp_white is None or not math.isfinite(cp_white):
        return None

    try:
        board = chess.Board(fen)
    except ValueError:
        return None

    cp_stm = -cp_white if board.turn == chess.BLACK else cp_white
    indices = board_to_padded_indices(board)
    target = cp_to_wdl(cp_stm, scale_cp=scale_cp)
    return indices, target


def _iter_source_lines(source: str) -> Iterator[str]:
    """Stream UTF-8 lines from a local path or HTTP(S) URL (.jsonl or .jsonl.zst)."""
    is_url = source.startswith("http://") or source.startswith("https://")
    is_zst = source.lower().endswith(".zst")

    if is_url:
        req = urllib.request.Request(source, headers={"User-Agent": "chess-ai-bot/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            if is_zst:
                dctx = zstd.ZstdDecompressor()
                with (
                    dctx.stream_reader(resp, closefd=False) as reader,
                    io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as text_stream,
                ):
                    yield from text_stream
            else:
                with io.TextIOWrapper(resp, encoding="utf-8", errors="replace") as text_stream:
                    yield from text_stream
        return

    path = Path(source)
    if is_zst:
        dctx = zstd.ZstdDecompressor()
        with (
            path.open("rb") as fh,
            dctx.stream_reader(fh) as reader,
            io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as text_stream,
        ):
            yield from text_stream
    else:
        with path.open("r", encoding="utf-8", errors="replace") as text_stream:
            yield from text_stream


def build_lichess_shard(
    source: str,
    max_samples: int,
    scale_cp: float = SCALE_CP,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Stream up to max_samples records from Lichess eval JSONL/ZST into numpy arrays."""
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")

    indices = np.full((max_samples, MAX_ACTIVE_FEATURES), PAD_INDEX, dtype=np.uint16)
    targets = np.zeros(max_samples, dtype=np.float32)
    count = 0

    for line in _iter_source_lines(source):
        parsed = parse_lichess_eval_line(line, scale_cp=scale_cp)
        if parsed is None:
            continue
        idx_row, target = parsed
        indices[count] = idx_row
        targets[count] = target
        count += 1
        if count >= max_samples:
            break

    return indices[:count], targets[:count]


def generate_synthetic_dataset(
    num_samples: int,
    seed: int = 42,
    scale_cp: float = SCALE_CP,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Generate offline synthetic positions evaluated by HeuristicEvaluator for smoke tests."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    rng = random.Random(seed)
    evaluator = HeuristicEvaluator()
    indices = np.full((num_samples, MAX_ACTIVE_FEATURES), PAD_INDEX, dtype=np.uint16)
    targets = np.zeros(num_samples, dtype=np.float32)

    board = chess.Board()
    count = 0
    while count < num_samples:
        if board.is_game_over() or board.fullmove_number > 45:
            board.reset()

        indices[count] = board_to_padded_indices(board)
        cp_stm = evaluator.evaluate(board)
        targets[count] = cp_to_wdl(cp_stm, scale_cp=scale_cp)
        count += 1

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            board.reset()
            continue
        board.push(rng.choice(legal_moves))

    return indices, targets


def save_shard_npz(
    output_path: Path,
    indices: NDArray[np.uint16],
    targets: NDArray[np.float32],
) -> Path:
    """Save padded feature indices and WDL targets to a compact .npz shard."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        indices=np.asarray(indices, dtype=np.uint16),
        targets=np.asarray(targets, dtype=np.float32),
    )
    return output_path


def load_shard_npz(
    shard_path: Path,
    max_samples: int | None = None,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Load padded feature indices and WDL targets from a .npz shard."""
    with np.load(shard_path) as data:
        indices = np.asarray(data["indices"], dtype=np.uint16)
        targets = np.asarray(data["targets"], dtype=np.float32)

    if indices.ndim != 2 or indices.shape[1] != MAX_ACTIVE_FEATURES:
        raise ValueError(f"Expected indices shape (N, {MAX_ACTIVE_FEATURES}), got {indices.shape}")
    if targets.ndim != 1 or targets.shape[0] != indices.shape[0]:
        raise ValueError(f"Mismatched targets shape {targets.shape} vs indices {indices.shape}")

    if max_samples is not None and max_samples > 0:
        indices = indices[:max_samples]
        targets = targets[:max_samples]
    return indices, targets


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a compact .npz NNUE training shard from Lichess evals or synthetic play."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=DEFAULT_LICHESS_URL,
        help="Local .jsonl/.jsonl.zst path or HTTP(S) URL.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate an offline synthetic shard using HeuristicEvaluator.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz shard path.")
    parser.add_argument("--max-samples", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale-cp", type=float, default=SCALE_CP)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building NNUE .npz training shards."""
    args = _build_parser().parse_args(argv)
    if args.synthetic:
        indices, targets = generate_synthetic_dataset(
            num_samples=args.max_samples,
            seed=args.seed,
            scale_cp=args.scale_cp,
        )
    else:
        indices, targets = build_lichess_shard(
            source=args.source,
            max_samples=args.max_samples,
            scale_cp=args.scale_cp,
        )

    save_shard_npz(args.output, indices, targets)
    print(f"Saved {len(targets)} samples to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
