"""A *deep linear* autoencoder -- same 384->128->3->128->384 shape as
NonlinearAutoencoder, but with the GELU replaced by nn.Identity().

This is the fair control for the nonlinear experiment: same depth, same
hidden width, same parameter count, same training setup -- the only
variable that changes is whether there's a nonlinearity at all.

It's also a built-in correctness check. Composing two affine layers
(Linear -> Identity -> Linear) is still just one affine map, no matter how
wide the hidden layer is: for h = A1 x + b1 and z = A2 h + b2,
z = (A2 A1) x + (A2 b1 + b2), a single 384->3 affine transform. So this
model's best possible answer is *exactly* the same PCA optimum as
LinearAutoencoder's (model.py) -- just reached through a redundant,
harder-to-optimize parameterization. If it lands on that same optimum,
depth-without-nonlinearity is confirmed to buy nothing. If it doesn't,
that's a real finding about optimization difficulty in deep linear nets,
distinct from anything a nonlinearity causes.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .embedder import EMBED_DIM

LATENT_DIM = 3
HIDDEN_DIM = 128


class DeepLinearAutoencoder(nn.Module):
    def __init__(self, in_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Identity(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Identity(),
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
    def load(cls, path: str | Path) -> "DeepLinearAutoencoder":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(in_dim=ckpt["in_dim"], hidden_dim=ckpt["hidden_dim"], latent_dim=ckpt["latent_dim"])
        model.load_state_dict(ckpt["state_dict"])
        return model
