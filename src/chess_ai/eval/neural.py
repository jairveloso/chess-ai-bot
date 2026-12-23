"""Fast sparse CPU neural evaluator using NumPy only (never imports torch)."""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
from numpy.typing import NDArray

from chess_ai.core.encoding import NUM_FEATURES, board_to_active_indices

EXPECTED_HIDDEN1 = 256
EXPECTED_HIDDEN2 = 32


def _load_validated(
    archive: dict[str, NDArray[np.float32]],
    key: str,
    expected_shape: tuple[int, ...],
) -> NDArray[np.float32]:
    if key not in archive:
        raise ValueError(f"Missing required weight key '{key}' in .npz archive")
    arr = np.ascontiguousarray(archive[key], dtype=np.float32)
    if arr.shape != expected_shape:
        raise ValueError(f"Weight '{key}' expected shape {expected_shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Weight '{key}' contains NaN or Inf values")
    return arr


class NeuralEvaluator:
    """Sparse NumPy NNUE-lite evaluator implementing the Evaluator protocol."""

    def __init__(self, weights_path: Path | str) -> None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Neural weights file not found: {path}")

        with np.load(path) as data:
            raw: dict[str, NDArray[np.float32]] = {k: data[k] for k in data.files}

        self._w1 = _load_validated(raw, "w1", (NUM_FEATURES, EXPECTED_HIDDEN1))
        self._b1 = _load_validated(raw, "b1", (EXPECTED_HIDDEN1,))
        self._w2 = _load_validated(raw, "w2", (EXPECTED_HIDDEN1, EXPECTED_HIDDEN2))
        self._b2 = _load_validated(raw, "b2", (EXPECTED_HIDDEN2,))
        w3 = _load_validated(raw, "w3", (EXPECTED_HIDDEN2, 1))
        b3 = _load_validated(raw, "b3", (1,))

        if "scale_cp" not in raw:
            raise ValueError("Missing required 'scale_cp' scalar in .npz archive")
        scale_val = float(np.asarray(raw["scale_cp"], dtype=np.float32).reshape(()))
        if not np.isfinite(scale_val) or scale_val <= 0.0:
            raise ValueError(f"Invalid scale_cp value: {scale_val}")

        self._w3_vec: NDArray[np.float32] = np.ascontiguousarray(w3.reshape(-1), dtype=np.float32)
        self._b3_scalar: float = float(b3[0])
        self._scale_cp: float = scale_val

    @property
    def scale_cp(self) -> float:
        """Return the centipawn scaling constant used by this model."""
        return self._scale_cp

    def evaluate(self, board: chess.Board) -> float:
        """Evaluate board in centipawns from the side-to-move's perspective."""
        indices = board_to_active_indices(board)
        if indices:
            h1 = self._w1[indices].sum(axis=0)
            h1 += self._b1
        else:
            h1 = self._b1.copy()
        np.clip(h1, 0.0, 1.0, out=h1)

        h2 = h1 @ self._w2
        h2 += self._b2
        np.clip(h2, 0.0, 1.0, out=h2)

        logit = float(np.dot(h2, self._w3_vec) + self._b3_scalar)
        return logit * self._scale_cp
