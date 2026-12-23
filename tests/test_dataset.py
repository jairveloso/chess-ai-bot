"""Tests for Lichess JSONL/ZST streaming parser, STM sign flipping, and .npz shards."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest
import zstandard as zstd

from chess_ai.core.encoding import MAX_ACTIVE_FEATURES, PAD_INDEX
from chess_ai.training.dataset import (
    build_lichess_shard,
    cp_to_wdl,
    generate_synthetic_dataset,
    load_shard_npz,
    parse_lichess_eval_line,
    save_shard_npz,
)


def test_parse_lichess_eval_selects_deepest_and_flips_black_stm() -> None:
    # White to move, +200 cp at depth 30 (depth 15 should be ignored).
    white_record = {
        "fen": chess.STARTING_FEN,
        "evals": [
            {"depth": 15, "pvs": [{"cp": -500}]},
            {"depth": 30, "pvs": [{"cp": 200}]},
        ],
    }
    parsed_w = parse_lichess_eval_line(json.dumps(white_record))
    assert parsed_w is not None
    idx_w, target_w = parsed_w
    assert idx_w.shape == (MAX_ACTIVE_FEATURES,)
    assert target_w == pytest.approx(cp_to_wdl(200.0), abs=1e-6)
    assert target_w > 0.5

    # Black to move, +200 cp (White advantage) => must flip to -200 cp (Black STM).
    black_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    black_record = {
        "fen": black_fen,
        "evals": [{"depth": 28, "pvs": [{"cp": 200}]}],
    }
    parsed_b = parse_lichess_eval_line(json.dumps(black_record))
    assert parsed_b is not None
    _, target_b = parsed_b
    assert target_b == pytest.approx(cp_to_wdl(-200.0), abs=1e-6)
    assert target_b == pytest.approx(1.0 - target_w, abs=1e-6)
    assert target_b < 0.5


def test_parse_lichess_mate_scores_and_sign_flip() -> None:
    # White to move, White mates in 3 (+3000 -> clamped to +2000).
    white_mate = {
        "fen": chess.STARTING_FEN,
        "evals": [{"depth": 40, "pvs": [{"mate": 3}]}],
    }
    parsed_w = parse_lichess_eval_line(json.dumps(white_mate))
    assert parsed_w is not None
    assert parsed_w[1] == pytest.approx(cp_to_wdl(2000.0), abs=1e-6)

    # Black to move, White mates in 3 (+3000 from White POV -> -3000 STM -> clamped to -2000).
    black_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    black_mated = {
        "fen": black_fen,
        "evals": [{"depth": 40, "pvs": [{"mate": 3}]}],
    }
    parsed_b = parse_lichess_eval_line(json.dumps(black_mated))
    assert parsed_b is not None
    assert parsed_b[1] == pytest.approx(cp_to_wdl(-2000.0), abs=1e-6)


def test_streaming_zst_and_shard_roundtrip(tmp_path: Path) -> None:
    lines = [
        json.dumps({"fen": chess.STARTING_FEN, "evals": [{"depth": 20, "pvs": [{"cp": 35}]}]}),
        json.dumps(
            {
                "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "evals": [{"depth": 22, "pvs": [{"cp": -120}]}],
            }
        ),
        json.dumps(
            {
                "fen": "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
                "evals": [{"depth": 25, "pvs": [{"mate": -2}]}],
            }
        ),
    ]
    zst_path = tmp_path / "sample.jsonl.zst"
    cctx = zstd.ZstdCompressor()
    zst_path.write_bytes(cctx.compress(("\n".join(lines) + "\n").encode("utf-8")))

    indices, targets = build_lichess_shard(str(zst_path), max_samples=2)
    assert indices.shape == (2, MAX_ACTIVE_FEATURES)
    assert targets.shape == (2,)
    assert targets[0] > 0.5
    assert targets[1] > 0.5  # Black to move with White at -120 => Black +120

    shard_path = save_shard_npz(tmp_path / "shard.npz", indices, targets)
    loaded_idx, loaded_tgt = load_shard_npz(shard_path)
    assert np.array_equal(loaded_idx, indices)
    assert np.allclose(loaded_tgt, targets)


def test_synthetic_dataset_offline() -> None:
    indices, targets = generate_synthetic_dataset(num_samples=32, seed=7)
    assert indices.shape == (32, MAX_ACTIVE_FEATURES)
    assert targets.shape == (32,)
    assert int(indices.max()) <= PAD_INDEX
    assert np.all((targets > 0.0) & (targets < 1.0))
