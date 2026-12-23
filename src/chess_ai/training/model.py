"""PyTorch NNUE-lite architecture (768 -> 256 -> 32 -> 1) using sparse EmbeddingBag."""

from __future__ import annotations

import torch
from torch import nn

from chess_ai.core.encoding import NUM_FEATURES, PAD_INDEX

HIDDEN1_SIZE = 256
HIDDEN2_SIZE = 32
SCALE_CP = 400.0


class NNUELite(nn.Module):
    """Lightweight NNUE network operating on padded active feature indices (batch, 32)."""

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        hidden1: int = HIDDEN1_SIZE,
        hidden2: int = HIDDEN2_SIZE,
        scale_cp: float = SCALE_CP,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.scale_cp = scale_cp

        self.ft = nn.EmbeddingBag(
            num_embeddings=num_features + 1,
            embedding_dim=hidden1,
            mode="sum",
            padding_idx=PAD_INDEX,
        )
        self.b1 = nn.Parameter(torch.zeros(hidden1))
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.ft.weight, mean=0.0, std=0.05)
            self.ft.weight[PAD_INDEX].zero_()
            nn.init.zeros_(self.b1)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Compute raw logits of shape (batch,) from active indices of shape (batch, 32)."""
        h1 = torch.clamp(self.ft(indices) + self.b1, 0.0, 1.0)
        h2 = torch.clamp(self.fc2(h1), 0.0, 1.0)
        out: torch.Tensor = self.fc3(h2)
        return out.squeeze(-1)

    def predict_cp(self, indices: torch.Tensor) -> torch.Tensor:
        """Predict centipawn evaluations (logit * scale_cp) for a batch of active indices."""
        return self.forward(indices) * self.scale_cp
