"""Dataset utilities: streaming Lichess eval parser, shard merging, and integrity reports."""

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

from chess_ai.core.encoding import (
    MAX_ACTIVE_FEATURES,
    NUM_FEATURES,
    NUM_SQUARES,
    PAD_INDEX,
    board_to_padded_indices,
)
from chess_ai.eval.heuristic import HeuristicEvaluator
from chess_ai.training.model import SCALE_CP

DEFAULT_LICHESS_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
MATE_CP_VALUE = 3000.0
CLAMP_CP = 2000.0

# Plane material values in pawns: own (P,N,B,R,Q,K), opp (P,N,B,R,Q,K), pad.
_PLANE_MATERIAL_LUT: NDArray[np.float32] = np.array(
    [1.0, 3.0, 3.0, 5.0, 9.0, 0.0, -1.0, -3.0, -3.0, -5.0, -9.0, 0.0, 0.0],
    dtype=np.float32,
)


def cp_to_wdl(cp: float, scale_cp: float = SCALE_CP) -> float:
    """Clamp centipawn score to [-2000, 2000] and map to WDL target in (0, 1) via sigmoid."""
    clamped = max(-CLAMP_CP, min(CLAMP_CP, cp))
    return 1.0 / (1.0 + math.exp(-clamped / scale_cp))


def is_quiet_pv(board: chess.Board, pv_moves: list[chess.Move], plies: int = 2) -> bool:
    """Return True iff the board is not in check and the first `plies` PV moves are quiet."""
    if board.is_check() or not pv_moves:
        return False
    tmp = board.copy(stack=False)
    for move in pv_moves[:plies]:
        if move not in tmp.legal_moves:
            return False
        if tmp.is_capture(move) or move.promotion is not None or tmp.gives_check(move):
            return False
        tmp.push(move)
    return True


def parse_lichess_eval_line(
    line: str,
    scale_cp: float = SCALE_CP,
    quiet_only: bool = True,
) -> tuple[NDArray[np.uint16], float] | None:
    """Parse one JSONL record from lichess_db_eval into (padded_indices, wdl_target).

    Lichess evaluations are from White's perspective; this function converts them
    to side-to-move (STM) perspective by negating when board.turn == chess.BLACK.
    When `quiet_only=True`, mates, checks, and tactical PVs (capture/promotion/check
    in the first 2 PV plies) are discarded.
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
        if quiet_only:
            return None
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

    if quiet_only:
        raw_line = pv0.get("line", "")
        if not isinstance(raw_line, str):
            return None
        tokens = raw_line.split()
        if not tokens:
            return None
        pv_moves: list[chess.Move] = []
        for tok in tokens[:2]:
            try:
                pv_moves.append(chess.Move.from_uci(tok))
            except ValueError:
                return None
        if not is_quiet_pv(board, pv_moves, plies=2):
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
    quiet_only: bool = True,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Stream up to max_samples records from Lichess eval JSONL/ZST into numpy arrays."""
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")

    indices = np.full((max_samples, MAX_ACTIVE_FEATURES), PAD_INDEX, dtype=np.uint16)
    targets = np.zeros(max_samples, dtype=np.float32)
    lines_read = 0
    count = 0

    for line in _iter_source_lines(source):
        lines_read += 1
        parsed = parse_lichess_eval_line(line, scale_cp=scale_cp, quiet_only=quiet_only)
        if parsed is None:
            continue
        idx_row, target = parsed
        indices[count] = idx_row
        targets[count] = target
        count += 1
        if count >= max_samples:
            break

    rate = (100.0 * count / lines_read) if lines_read > 0 else 0.0
    print(
        f"Lichess shard stats: lines_read={lines_read:,} | "
        f"accepted={count:,} ({rate:.1f}%) | quiet_only={quiet_only}",
        flush=True,
    )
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


def merge_shards_npz(
    shard_paths: list[Path],
    output_path: Path,
    seed: int = 42,
) -> tuple[int, Path]:
    """Load multiple .npz shards, concatenate, shuffle deterministically, and save."""
    if not shard_paths:
        raise ValueError("At least one shard path is required for merging.")

    all_indices: list[NDArray[np.uint16]] = []
    all_targets: list[NDArray[np.float32]] = []
    for path in shard_paths:
        idx, tgt = load_shard_npz(path)
        all_indices.append(idx)
        all_targets.append(tgt)

    merged_indices = np.concatenate(all_indices, axis=0)
    merged_targets = np.concatenate(all_targets, axis=0)

    total = len(merged_targets)
    if total > 1:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(total)
        merged_indices = merged_indices[perm]
        merged_targets = merged_targets[perm]

    saved = save_shard_npz(output_path, merged_indices, merged_targets)
    return total, saved


def format_shard_integrity_report(
    indices: NDArray[np.uint16],
    targets: NDArray[np.float32],
) -> str:
    """Format a material-vs-WDL integrity report across piece-count buckets."""
    total = len(targets)
    if total == 0:
        return "Shard integrity report: 0 samples."

    valid_mask = indices < NUM_FEATURES
    piece_counts = valid_mask.sum(axis=1)
    planes = np.minimum(indices // NUM_SQUARES, 12)
    mat_stm = _PLANE_MATERIAL_LUT[planes].sum(axis=1)

    mat_std = float(np.std(mat_stm))
    tgt_std = float(np.std(targets))
    corr = float(np.corrcoef(mat_stm, targets)[0, 1]) if mat_std > 0.0 and tgt_std > 0.0 else 0.0

    lines = [
        f"Shard Integrity Report (N={total:,})",
        f"Global corr(Material_STM, Target_WDL): {corr:+.4f}",
        f"{'Pieces':<8} | {'n':>8} | {'mean(mat>=+3)':>14} | {'mean(mat<=-3)':>14}",
        "-" * 54,
    ]
    buckets = [
        ("2-12", 2, 12),
        ("13-20", 13, 20),
        ("21-26", 21, 26),
        ("27-32", 27, 32),
    ]
    for label, lo, hi in buckets:
        in_bucket = (piece_counts >= lo) & (piece_counts <= hi)
        n_bucket = int(in_bucket.sum())
        pos_mask = in_bucket & (mat_stm >= 3.0)
        neg_mask = in_bucket & (mat_stm <= -3.0)
        pos_str = f"{float(targets[pos_mask].mean()):.4f}" if pos_mask.any() else "n/a"
        neg_str = f"{float(targets[neg_mask].mean()):.4f}" if neg_mask.any() else "n/a"
        lines.append(f"{label:<8} | {n_bucket:>8,d} | {pos_str:>14} | {neg_str:>14}")

    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or merge compact .npz NNUE training shards with integrity reporting."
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
    parser.add_argument(
        "--merge",
        nargs="+",
        type=Path,
        default=None,
        help="Merge and shuffle one or more existing .npz shards into --output.",
    )
    parser.add_argument(
        "--no-quiet-only",
        action="store_true",
        help="Disable strict quiet filtering when parsing Lichess eval records.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz shard path.")
    parser.add_argument("--max-samples", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale-cp", type=float, default=SCALE_CP)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building or merging NNUE .npz training shards."""
    args = _build_parser().parse_args(argv)
    if args.merge:
        total, saved = merge_shards_npz(args.merge, args.output, seed=args.seed)
        indices, targets = load_shard_npz(saved)
        print(f"Merged {len(args.merge)} shards ({total:,} samples) into {saved}", flush=True)
    elif args.synthetic:
        indices, targets = generate_synthetic_dataset(
            num_samples=args.max_samples,
            seed=args.seed,
            scale_cp=args.scale_cp,
        )
        save_shard_npz(args.output, indices, targets)
        print(f"Saved {len(targets):,} synthetic samples to {args.output}", flush=True)
    else:
        indices, targets = build_lichess_shard(
            source=args.source,
            max_samples=args.max_samples,
            scale_cp=args.scale_cp,
            quiet_only=not args.no_quiet_only,
        )
        save_shard_npz(args.output, indices, targets)
        print(f"Saved {len(targets):,} Lichess samples to {args.output}", flush=True)

    print(format_shard_integrity_report(indices, targets), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
