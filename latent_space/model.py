"""The linear autoencoder: W_down (384->3) and W_up (3->384)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .embedder import EMBED_DIM

LATENT_DIM = 3


class LinearAutoencoder(nn.Module):
    """Strictly linear 384 -> 3 -> 384 autoencoder.

    No biases on either matrix: the training-set mean `mu` is subtracted
    before W_down and re-added after W_up, which plays the role a bias
    would and is what makes this exactly equivalent to PCA (see metrics.py
    for the convergence check against an exact SVD baseline). Skipping
    centering would burn one of the three latent dimensions on the mean
    vector alone -- MiniLM embeddings share a strong common component.
    """

    def __init__(self, in_dim: int = EMBED_DIM, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.W_down = nn.Linear(in_dim, latent_dim, bias=False)
        self.W_up = nn.Linear(latent_dim, in_dim, bias=False)
        self.register_buffer("mu", torch.zeros(in_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_down(x - self.mu)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.W_up(z) + self.mu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def save_npz(
        self, path: str | Path, z_scale: np.ndarray, best_epoch: int, stopped_epoch: int
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            W_down=self.W_down.weight.detach().cpu().numpy(),  # (3, 384)
            W_up=self.W_up.weight.detach().cpu().numpy(),  # (384, 3)
            mu=self.mu.detach().cpu().numpy(),  # (384,)
            z_scale=z_scale,  # (3,)
            best_epoch=np.array(best_epoch),
            stopped_epoch=np.array(stopped_epoch),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> tuple["LinearAutoencoder", dict]:
        data = np.load(path)
        model = cls()
        with torch.no_grad():
            model.W_down.weight.copy_(torch.from_numpy(data["W_down"]))
            model.W_up.weight.copy_(torch.from_numpy(data["W_up"]))
            model.mu.copy_(torch.from_numpy(data["mu"]))
        meta = {
            "z_scale": data["z_scale"],
            "best_epoch": int(data["best_epoch"]),
            "stopped_epoch": int(data["stopped_epoch"]),
        }
        return model, meta
