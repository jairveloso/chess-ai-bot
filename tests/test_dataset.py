"""Tests for Lichess JSONL/ZST streaming parser, quiet filtering, merging, and integrity report."""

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
    format_shard_integrity_report,
    generate_synthetic_dataset,
    load_shard_npz,
    merge_shards_npz,
    parse_lichess_eval_line,
    save_shard_npz,
)


def test_parse_lichess_eval_selects_deepest_and_flips_black_stm() -> None:
    # White to move, +200 cp at depth 30 (depth 15 should be ignored), quiet PV.
    white_record = {
        "fen": chess.STARTING_FEN,
        "evals": [
            {"depth": 15, "pvs": [{"cp": -500, "line": "e2e4 e7e5"}]},
            {"depth": 30, "pvs": [{"cp": 200, "line": "e2e4 e7e5 g1f3"}]},
        ],
    }
    parsed_w = parse_lichess_eval_line(json.dumps(white_record), quiet_only=True)
    assert parsed_w is not None
    idx_w, target_w = parsed_w
    assert idx_w.shape == (MAX_ACTIVE_FEATURES,)
    assert target_w == pytest.approx(cp_to_wdl(200.0), abs=1e-6)
    assert target_w > 0.5

    # Black to move, +200 cp (White advantage) => must flip to -200 cp (Black STM).
    black_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    black_record = {
        "fen": black_fen,
        "evals": [{"depth": 28, "pvs": [{"cp": 200, "line": "e7e5 g1f3"}]}],
    }
    parsed_b = parse_lichess_eval_line(json.dumps(black_record), quiet_only=True)
    assert parsed_b is not None
    _, target_b = parsed_b
    assert target_b == pytest.approx(cp_to_wdl(-200.0), abs=1e-6)
    assert target_b == pytest.approx(1.0 - target_w, abs=1e-6)
    assert target_b < 0.5


def test_parse_lichess_mate_scores_when_quiet_disabled() -> None:
    # White to move, White mates in 3 (+3000 -> clamped to +2000).
    white_mate = {
        "fen": chess.STARTING_FEN,
        "evals": [{"depth": 40, "pvs": [{"mate": 3}]}],
    }
    assert parse_lichess_eval_line(json.dumps(white_mate), quiet_only=True) is None
    parsed_w = parse_lichess_eval_line(json.dumps(white_mate), quiet_only=False)
    assert parsed_w is not None
    assert parsed_w[1] == pytest.approx(cp_to_wdl(2000.0), abs=1e-6)

    # Black to move, White mates in 3 (+3000 from White POV -> -3000 STM -> clamped to -2000).
    black_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    black_mated = {
        "fen": black_fen,
        "evals": [{"depth": 40, "pvs": [{"mate": 3}]}],
    }
    assert parse_lichess_eval_line(json.dumps(black_mated), quiet_only=True) is None
    parsed_b = parse_lichess_eval_line(json.dumps(black_mated), quiet_only=False)
    assert parsed_b is not None
    assert parsed_b[1] == pytest.approx(cp_to_wdl(-2000.0), abs=1e-6)


@pytest.mark.parametrize(
    ("fen", "pv_line"),
    [
        # Position currently in check.
        ("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1", "e8d8 e2e3"),
        # Missing PV line.
        (chess.STARTING_FEN, ""),
        # Ply 1 capture.
        ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5 e8d7"),
        # Ply 1 promotion.
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q e8d7"),
        # Ply 1 check.
        ("4k3/8/8/8/8/8/3R4/4K3 w - - 0 1", "d2e2 e8d8"),
        # Ply 2 capture (ply 1 quiet e2e4, ply 2 capture d5e4).
        ("4k3/8/8/3p4/8/8/4P3/4K3 w - - 0 1", "e2e4 d5e4"),
        # Ply 2 promotion (ply 1 quiet e1d1, ply 2 promotion a2a1q).
        ("4k3/8/8/8/8/8/p7/4K3 w - - 0 1", "e1d1 a2a1q"),
        # Ply 2 check (ply 1 quiet e1d1, ply 2 check e8e7? No: b8b1+).
        ("1r2k3/8/8/8/8/8/8/3K4 w - - 0 1", "d1c2 b8b2"),
    ],
)
def test_quiet_filter_rejects_tactical_positions(fen: str, pv_line: str) -> None:
    record = {
        "fen": fen,
        "evals": [{"depth": 24, "pvs": [{"cp": 50, "line": pv_line}]}],
    }
    assert parse_lichess_eval_line(json.dumps(record), quiet_only=True) is None


def test_quiet_filter_accepts_strictly_quiet_position() -> None:
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    record = {
        "fen": fen,
        "evals": [{"depth": 24, "pvs": [{"cp": 35, "line": "f1c4 f8c5"}]}],
    }
    parsed = parse_lichess_eval_line(json.dumps(record), quiet_only=True)
    assert parsed is not None
    assert parsed[1] == pytest.approx(cp_to_wdl(35.0), abs=1e-6)


def test_streaming_zst_and_shard_roundtrip(tmp_path: Path) -> None:
    lines = [
        json.dumps(
            {
                "fen": chess.STARTING_FEN,
                "evals": [{"depth": 20, "pvs": [{"cp": 35, "line": "e2e4 e7e5"}]}],
            }
        ),
        # Mate record must be skipped when quiet_only=True.
        json.dumps(
            {
                "fen": "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
                "evals": [{"depth": 25, "pvs": [{"mate": -2, "line": "e1d1 e8d8"}]}],
            }
        ),
        json.dumps(
            {
                "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "evals": [{"depth": 22, "pvs": [{"cp": -120, "line": "e7e5 g1f3"}]}],
            }
        ),
    ]
    zst_path = tmp_path / "sample.jsonl.zst"
    cctx = zstd.ZstdCompressor()
    zst_path.write_bytes(cctx.compress(("\n".join(lines) + "\n").encode("utf-8")))

    indices, targets = build_lichess_shard(str(zst_path), max_samples=2, quiet_only=True)
    assert indices.shape == (2, MAX_ACTIVE_FEATURES)
    assert targets.shape == (2,)
    assert targets[0] > 0.5
    assert targets[1] > 0.5  # Black to move with White at -120 => Black +120

    shard_path = save_shard_npz(tmp_path / "shard.npz", indices, targets)
    loaded_idx, loaded_tgt = load_shard_npz(shard_path)
    assert np.array_equal(loaded_idx, indices)
    assert np.allclose(loaded_tgt, targets)


def test_merge_shards_and_integrity_report(tmp_path: Path) -> None:
    idx1, tgt1 = generate_synthetic_dataset(num_samples=24, seed=1)
    idx2, tgt2 = generate_synthetic_dataset(num_samples=16, seed=2)
    p1 = save_shard_npz(tmp_path / "s1.npz", idx1, tgt1)
    p2 = save_shard_npz(tmp_path / "s2.npz", idx2, tgt2)

    out_path = tmp_path / "merged.npz"
    total, saved = merge_shards_npz([p1, p2], out_path, seed=99)
    assert total == 40
    assert saved == out_path

    merged_idx, merged_tgt = load_shard_npz(out_path)
    assert merged_idx.shape == (40, MAX_ACTIVE_FEATURES)
    assert merged_tgt.shape == (40,)
    assert int(merged_idx.max()) <= PAD_INDEX

    # Deterministic shuffling with identical seed.
    out_path_2 = tmp_path / "merged2.npz"
    merge_shards_npz([p1, p2], out_path_2, seed=99)
    merged_idx_2, merged_tgt_2 = load_shard_npz(out_path_2)
    assert np.array_equal(merged_idx, merged_idx_2)
    assert np.array_equal(merged_tgt, merged_tgt_2)

    report = format_shard_integrity_report(merged_idx, merged_tgt)
    assert "Shard Integrity Report (N=40)" in report
    assert "Global corr(Material_STM, Target_WDL):" in report
    for bucket in ("2-12", "13-20", "21-26", "27-32"):
        assert bucket in report
