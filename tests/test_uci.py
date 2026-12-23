"""Subprocess integration test for the chess-ai-uci entrypoint."""

from __future__ import annotations

import subprocess

import chess


def test_uci_handshake_and_bestmove() -> None:
    commands = "\n".join(
        [
            "uci",
            "isready",
            "position startpos",
            "go depth 2",
            "quit",
        ]
    )
    proc = subprocess.run(
        ["uv", "run", "chess-ai-uci"],
        input=commands + "\n",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert "uciok" in lines, f"Missing uciok in output: {lines}"
    assert "readyok" in lines, f"Missing readyok in output: {lines}"

    bestmove_lines = [line for line in lines if line.startswith("bestmove ")]
    assert len(bestmove_lines) == 1, f"Expected one bestmove line, got: {lines}"

    move_uci = bestmove_lines[0].split()[1]
    board = chess.Board()
    move = chess.Move.from_uci(move_uci)
    assert move in board.legal_moves, f"Illegal UCI bestmove: {move_uci}"
