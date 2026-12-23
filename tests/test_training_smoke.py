"""End-to-end smoke test for training, .npz export, SearchEngine, UCI, and Arena."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import chess

from chess_ai.arena.match import main as arena_main
from chess_ai.eval.neural import NeuralEvaluator
from chess_ai.search.alphabeta import SearchEngine
from chess_ai.training.train import main as train_main


def test_smoke_train_search_uci_and_arena(tmp_path: Path) -> None:
    weights_path = tmp_path / "smoke_nnue.npz"
    ckpt_path = tmp_path / "smoke_nnue.pt"

    start = time.perf_counter()
    exit_code = train_main(
        [
            "--smoke-test",
            "--device",
            "cpu",
            "--max-samples",
            "256",
            "--epochs",
            "2",
            "--output",
            str(weights_path),
            "--checkpoint",
            str(ckpt_path),
        ]
    )
    elapsed = time.perf_counter() - start
    assert exit_code == 0
    assert elapsed < 15.0, f"Smoke test took too long: {elapsed:.2f}s"
    assert weights_path.is_file()
    assert ckpt_path.is_file()

    # Load into NeuralEvaluator and run SearchEngine.
    evaluator = NeuralEvaluator(weights_path)
    engine = SearchEngine(evaluator)
    board = chess.Board()
    result = engine.search(board, max_depth=2)
    assert result.best_move is not None
    assert result.best_move in board.legal_moves

    # Verify UCI CLI with --weights and setoption.
    commands = "\n".join(
        [
            "uci",
            f"setoption name Weights value {weights_path}",
            "isready",
            "position startpos",
            "go depth 1",
            "quit",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-m", "chess_ai.uci.engine", "--weights", str(weights_path)],
        input=commands + "\n",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert "uciok" in lines
    assert "readyok" in lines
    bestmove_lines = [line for line in lines if line.startswith("bestmove ")]
    assert len(bestmove_lines) == 1
    assert chess.Move.from_uci(bestmove_lines[0].split()[1]) in board.legal_moves

    # Verify Arena CLI with --weights-a.
    arena_rc = arena_main(
        [
            "--pairs",
            "1",
            "--depth-a",
            "1",
            "--depth-b",
            "1",
            "--max-plies",
            "30",
            "--weights-a",
            str(weights_path),
        ]
    )
    assert arena_rc == 0
