"""Reconstruction metrics + the exact-PCA baseline used to verify convergence."""
from __future__ import annotations

import numpy as np


def cosine_sim(x: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
    """Per-row cosine similarity between x and x_hat. Shapes (N, D) -> (N,)."""
    num = np.sum(x * x_hat, axis=1)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(x_hat, axis=1)
    denom = np.where(denom == 0, 1e-12, denom)
    return num / denom


def mse_per_row(x: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
    return np.mean((x - x_hat) ** 2, axis=1)


def explained_variance_ratio(x: np.ndarray, x_hat: np.ndarray, mu: np.ndarray) -> float:
    """1 - ||X - X_hat||^2_F / ||X - mu||^2_F, i.e. fraction of variance recovered."""
    resid = np.sum((x - x_hat) ** 2)
    total = np.sum((x - mu) ** 2)
    return float(1 - resid / total)


def pca_baseline(x_train: np.ndarray, k: int = 3) -> dict:
    """Exact top-k PCA via SVD on the centered training matrix.

    The linear autoencoder's global optimum *is* this solution, so comparing
    trained MSE against this baseline is a decisive convergence check.
    """
    mu = x_train.mean(axis=0)
    xc = x_train - mu
    # full_matrices=False keeps this cheap: xc is (N, 384), N ~ 7800.
    U, S, Vt = np.linalg.svd(xc, full_matrices=False)
    components = Vt[:k]  # (k, 384) principal axes
    z = xc @ components.T  # (N, k)
    x_hat = z @ components + mu
    mse = float(np.mean((x_train - x_hat) ** 2))
    return {
        "mu": mu,
        "components": components,
        "mse": mse,
        "singular_values": S,
    }


def spectrum_table(singular_values: np.ndarray, n_samples: int, top_k: int = 20) -> list[dict]:
    """Singular values -> per-k explained variance / cumulative variance table."""
    var = (singular_values**2) / n_samples
    total_var = var.sum()
    # total_var only sums the returned singular values (min(N,D) of them from
    # full_matrices=False), which for N < D equals the true total variance
    # of the centered data exactly -- no truncation error here.
    cum = np.cumsum(var)
    rows = []
    for k in range(1, min(top_k, len(singular_values)) + 1):
        rows.append(
            {
                "k": k,
                "singular_value": float(singular_values[k - 1]),
                "explained_var": float(var[k - 1] / total_var),
                "cumulative_var": float(cum[k - 1] / total_var),
            }
        )
    return rows


def cefr_breakdown(cefr: list[str], cosine: np.ndarray, mse: np.ndarray) -> list[dict]:
    order = ["A1", "A2", "B1", "B2", "C1", "C2"]
    cefr_arr = np.array(cefr)
    rows = []
    for level in order:
        mask = cefr_arr == level
        if not mask.any():
            continue
        rows.append(
            {
                "cefr": level,
                "n": int(mask.sum()),
                "mean_cosine": float(cosine[mask].mean()),
                "mean_mse": float(mse[mask].mean()),
            }
        )
    return rows
