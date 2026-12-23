"""Hardware-agnostic supervised training CLI for NNUE-lite (CPU and CUDA)."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from chess_ai.eval.heuristic import HeuristicEvaluator
from chess_ai.eval.neural import NeuralEvaluator
from chess_ai.training.dataset import generate_synthetic_dataset, load_shard_npz
from chess_ai.training.export import export_model_to_npz
from chess_ai.training.model import SCALE_CP, NNUELite

SANITY_POSITIONS: tuple[tuple[str, str], ...] = (
    ("Startpos", chess.STARTING_FEN),
    ("Opening +Q (W)", "rnb1kbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1"),
    ("Middlegame +Q (W)", "r4rk1/ppp2ppp/2n2n2/3p4/3P4/2N2N2/PPP2PPP/R1BQR1K1 w - - 0 10"),
    ("Endgame +R (W)", "4k3/5ppp/8/8/8/8/5PPP/R3K3 w - - 0 1"),
)


@dataclass(slots=True)
class TrainSummary:
    """Metrics returned at the end of a training run."""

    device: str
    num_train: int
    num_val: int
    epochs: int
    best_val_loss: float
    final_train_loss: float
    elapsed_sec: float
    output_npz: Path
    checkpoint_pt: Path | None


def resolve_device(requested: str) -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' into a torch.device."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but no CUDA device is available.")
    return torch.device(requested)


def _split_dataset(
    indices: NDArray[np.uint16],
    targets: NDArray[np.float32],
    val_split: float,
    seed: int,
) -> tuple[
    NDArray[np.uint16],
    NDArray[np.float32],
    NDArray[np.uint16],
    NDArray[np.float32],
]:
    total = len(targets)
    if total < 2 or val_split <= 0.0:
        empty_idx = np.empty((0, indices.shape[1]), dtype=np.uint16)
        empty_tgt = np.empty((0,), dtype=np.float32)
        return indices, targets, empty_idx, empty_tgt

    rng = np.random.default_rng(seed)
    perm = rng.permutation(total)
    val_count = max(1, min(total - 1, int(round(total * val_split))))
    val_ids = perm[:val_count]
    train_ids = perm[val_count:]
    return indices[train_ids], targets[train_ids], indices[val_ids], targets[val_ids]


def train_model(
    indices: NDArray[np.uint16],
    targets: NDArray[np.float32],
    output_npz: Path,
    checkpoint_pt: Path | None = None,
    device_name: str = "auto",
    epochs: int = 10,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_split: float = 0.1,
    seed: int = 42,
    scale_cp: float = SCALE_CP,
) -> TrainSummary:
    """Train NNUELite with BCEWithLogitsLoss, saving best checkpoint and exporting .npz."""
    start_time = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = resolve_device(device_name)
    train_idx, train_tgt, val_idx, val_tgt = _split_dataset(indices, targets, val_split, seed)

    train_ds = TensorDataset(
        torch.from_numpy(train_idx.astype(np.int64)),
        torch.from_numpy(train_tgt.astype(np.float32)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    val_loader: DataLoader[tuple[torch.Tensor, ...]] | None = None
    if len(val_tgt) > 0:
        val_ds = TensorDataset(
            torch.from_numpy(val_idx.astype(np.int64)),
            torch.from_numpy(val_tgt.astype(np.float32)),
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = NNUELite(scale_cp=scale_cp).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    final_train_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for batch_idx, batch_tgt in train_loader:
            batch_idx = batch_idx.to(device, non_blocking=True)
            batch_tgt = batch_tgt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_idx)
            loss = criterion(logits, batch_tgt)
            loss.backward()
            optimizer.step()

            bs = batch_tgt.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_count += bs

        scheduler.step()
        final_train_loss = train_loss_sum / max(1, train_count)

        val_loss = final_train_loss
        if val_loader is not None:
            model.eval()
            val_loss_sum = 0.0
            val_count = 0
            with torch.no_grad():
                for batch_idx, batch_tgt in val_loader:
                    batch_idx = batch_idx.to(device, non_blocking=True)
                    batch_tgt = batch_tgt.to(device, non_blocking=True)
                    logits = model(batch_idx)
                    loss = criterion(logits, batch_tgt)
                    bs = batch_tgt.size(0)
                    val_loss_sum += float(loss.item()) * bs
                    val_count += bs
            val_loss = val_loss_sum / max(1, val_count)

        print(
            f"Epoch {epoch}/{epochs} | train_loss={final_train_loss:.5f} | "
            f"val_loss={val_loss:.5f} | lr={scheduler.get_last_lr()[0]:.6f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint_pt is not None:
                checkpoint_pt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": best_state,
                        "scale_cp": scale_cp,
                        "val_loss": best_val_loss,
                        "epoch": epoch,
                    },
                    checkpoint_pt,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()
    export_model_to_npz(model, output_npz, scale_cp=scale_cp)
    run_post_train_sanity_check(output_npz)

    elapsed = time.perf_counter() - start_time
    return TrainSummary(
        device=str(device),
        num_train=len(train_tgt),
        num_val=len(val_tgt),
        epochs=epochs,
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
        elapsed_sec=elapsed,
        output_npz=output_npz,
        checkpoint_pt=checkpoint_pt,
    )


def run_post_train_sanity_check(weights_path: Path) -> list[tuple[str, float, float]]:
    """Evaluate exported .npz weights on 4 fixed probe positions alongside HeuristicEvaluator."""
    neural = NeuralEvaluator(weights_path)
    heuristic = HeuristicEvaluator()
    results: list[tuple[str, float, float]] = []

    print("Post-training sanity check (STM centipawns):", flush=True)
    print(f"{'Position':<20} | {'Neural (cp)':>12} | {'Heuristic (cp)':>14}", flush=True)
    print("-" * 52, flush=True)
    for label, fen in SANITY_POSITIONS:
        board = chess.Board(fen)
        nn_cp = neural.evaluate(board)
        he_cp = heuristic.evaluate(board)
        results.append((label, nn_cp, he_cp))
        print(f"{label:<20} | {nn_cp:>+12.1f} | {he_cp:>+14.1f}", flush=True)
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train NNUE-lite model on .npz dataset shard.")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--data", type=Path, default=None, help="Path to .npz training shard.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("models/nnue_v1.npz"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast offline CPU smoke test (<15s) on synthetic data.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training NNUE-lite."""
    args = _build_parser().parse_args(argv)

    if args.smoke_test:
        samples = args.max_samples if args.max_samples is not None else 512
        epochs = min(args.epochs, 2) if args.epochs == 10 else args.epochs
        device_name = "cpu" if args.device == "auto" else args.device
        batch_size = min(args.batch_size, 128)
        indices, targets = generate_synthetic_dataset(num_samples=samples, seed=args.seed)
    else:
        if args.data is None:
            raise SystemExit("Error: --data <path.npz> is required unless --smoke-test is set.")
        epochs = args.epochs
        device_name = args.device
        batch_size = args.batch_size
        indices, targets = load_shard_npz(args.data, max_samples=args.max_samples)

    summary = train_model(
        indices=indices,
        targets=targets,
        output_npz=args.output,
        checkpoint_pt=args.checkpoint,
        device_name=device_name,
        epochs=epochs,
        batch_size=batch_size,
        lr=args.lr,
        val_split=args.val_split,
        seed=args.seed,
    )
    print(
        f"Training finished in {summary.elapsed_sec:.2f}s on {summary.device} | "
        f"best_val_loss={summary.best_val_loss:.5f} | exported={summary.output_npz}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
