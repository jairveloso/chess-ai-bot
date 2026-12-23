"""Export trained NNUELite PyTorch weights to compact validated .npz archives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from chess_ai.core.encoding import NUM_FEATURES
from chess_ai.training.model import HIDDEN1_SIZE, HIDDEN2_SIZE, SCALE_CP, NNUELite


def _validate_array(name: str, arr: NDArray[np.float32], expected_shape: tuple[int, ...]) -> None:
    if arr.shape != expected_shape:
        raise ValueError(f"Invalid shape for {name}: expected {expected_shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values (NaN/Inf) detected in weight array '{name}'")


def export_model_to_npz(
    model: NNUELite,
    output_path: Path,
    scale_cp: float | None = None,
) -> Path:
    """Export NNUELite parameters to a validated float32 .npz file for CPU inference."""
    effective_scale = float(scale_cp if scale_cp is not None else model.scale_cp)
    if not np.isfinite(effective_scale) or effective_scale <= 0.0:
        raise ValueError(f"scale_cp must be a positive finite float, got {effective_scale}")

    w1 = model.ft.weight[:NUM_FEATURES].detach().cpu().numpy().astype(np.float32, copy=True)
    b1 = model.b1.detach().cpu().numpy().astype(np.float32, copy=True)
    w2 = model.fc2.weight.detach().cpu().numpy().T.astype(np.float32, copy=True)
    b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float32, copy=True)
    w3 = model.fc3.weight.detach().cpu().numpy().T.astype(np.float32, copy=True)
    b3 = model.fc3.bias.detach().cpu().numpy().astype(np.float32, copy=True)
    scale_arr = np.asarray(effective_scale, dtype=np.float32)

    _validate_array("w1", w1, (NUM_FEATURES, HIDDEN1_SIZE))
    _validate_array("b1", b1, (HIDDEN1_SIZE,))
    _validate_array("w2", w2, (HIDDEN1_SIZE, HIDDEN2_SIZE))
    _validate_array("b2", b2, (HIDDEN2_SIZE,))
    _validate_array("w3", w3, (HIDDEN2_SIZE, 1))
    _validate_array("b3", b3, (1,))
    if not np.isfinite(scale_arr):
        raise ValueError("scale_cp must be finite")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        w3=w3,
        b3=b3,
        scale_cp=scale_arr,
    )
    return output_path


def load_checkpoint_and_export(
    checkpoint_path: Path,
    output_path: Path,
    scale_cp: float = SCALE_CP,
) -> Path:
    """Load a PyTorch state_dict checkpoint and export it to .npz."""
    import torch

    model = NNUELite(scale_cp=scale_cp)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return export_model_to_npz(model, output_path, scale_cp=scale_cp)
