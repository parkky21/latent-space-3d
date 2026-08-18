"""A nonlinear MLP autoencoder -- same 384->3->384 shape as LinearAutoencoder,
but with a hidden layer and a GELU nonlinearity on each side.

Unlike the linear model (model.py), there is no known-optimal reference to
train against: gradient descent on a nonconvex loss can land in different
local minima depending on init/seed, so "did it converge correctly" can't be
answered with a PCA-style proof. Its results are instead compared empirically
against the linear model's on the exact same train/val split -- see
train_nonlinear.py and compare_nonlinear.py.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .embedder import EMBED_DIM

LATENT_DIM = 3
HIDDEN_DIM = 128


class NonlinearAutoencoder(nn.Module):
    def __init__(self, in_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "in_dim": self.in_dim,
                "hidden_dim": self.hidden_dim,
                "latent_dim": self.latent_dim,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "NonlinearAutoencoder":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(in_dim=ckpt["in_dim"], hidden_dim=ckpt["hidden_dim"], latent_dim=ckpt["latent_dim"])
        model.load_state_dict(ckpt["state_dict"])
        return model
