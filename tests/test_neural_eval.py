"""Tests for numerical parity between PyTorch NNUELite and sparse NumPy NeuralEvaluator."""

from __future__ import annotations

import ast
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from chess_ai.core.encoding import board_to_padded_indices
from chess_ai.eval.neural import NeuralEvaluator
from chess_ai.training.export import export_model_to_npz
from chess_ai.training.model import NNUELite

NEURAL_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "chess_ai" / "eval" / "neural.py"
)

TEST_FENS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "rnbqk2r/pp2bppp/4pn2/2pp4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 2 5",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4r1k1/4qppp/8/8/8/8/5PPP/R3R1K1 b - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1",
]


def test_neural_module_never_imports_torch() -> None:
    tree = ast.parse(NEURAL_MODULE_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])
    assert "torch" not in imported_roots


def test_pytorch_numpy_numerical_parity(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = NNUELite()
    model.eval()

    weights_path = export_model_to_npz(model, tmp_path / "parity.npz")
    evaluator = NeuralEvaluator(weights_path)

    for fen in TEST_FENS:
        board = chess.Board(fen)
        padded = board_to_padded_indices(board)
        tensor = torch.from_numpy(padded.astype(np.int64)).unsqueeze(0)
        with torch.no_grad():
            torch_cp = float(model.predict_cp(tensor).item())

        numpy_cp = evaluator.evaluate(board)
        assert numpy_cp == pytest.approx(torch_cp, abs=1e-4)

        # Mirror symmetry must also hold in NeuralEvaluator.
        mirrored_cp = evaluator.evaluate(board.mirror())
        assert mirrored_cp == pytest.approx(numpy_cp, abs=1e-4)
