"""Prepare corpus -> embed -> train the linear autoencoder -> write all artifacts.

Single entry point: `uv run train.py`. Safe to re-run; embedding is cached
and training is deterministic (seeded).
"""
from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from latent_space.corpus import prepare_corpus
from latent_space.embedder import embed_corpus
from latent_space.model import LinearAutoencoder
from latent_space import metrics as M

SEED = 0
VAL_FRACTION = 0.10
MAX_EPOCHS = 500
PATIENCE = 25
MIN_DELTA = 1e-7
BATCH_SIZE = 256
LR = 1e-3

RAW_CSV = "data/cefr_words_raw.csv"
CORPUS_CSV = "data/corpus_clean.csv"
EMB_CACHE = "data/embeddings.npz"
SPLIT_CSV = "data/split.csv"
LOG_CSV = "data/training_log.csv"
CLOUD_CSV = "data/cloud.csv"
MODEL_NPZ = "artifacts/model.npz"
METRICS_JSON = "artifacts/metrics.json"


def make_split(n: int, val_fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(n * val_fraction))
    split = np.array(["train"] * n, dtype=object)
    split[idx[:n_val]] = "val"
    return split


def train_model(
    x_train: np.ndarray, x_val_t: torch.Tensor
) -> tuple[LinearAutoencoder, list[dict], int, int]:
    torch.manual_seed(SEED)
    model = LinearAutoencoder()
    mu = torch.from_numpy(x_train.mean(axis=0).astype(np.float32))
    with torch.no_grad():
        model.mu.copy_(mu)

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)

    x_t = torch.from_numpy(x_train)
    n = x_t.shape[0]

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    log_rows: list[dict] = []
    stopped_epoch = MAX_EPOCHS

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, BATCH_SIZE):
            batch = x_t[perm[i : i + BATCH_SIZE]]
            opt.zero_grad()
            x_hat = model(batch)
            loss = torch.mean((x_hat - batch) ** 2)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * batch.shape[0]
        sched.step()
        train_mse = epoch_loss / n

        model.eval()
        with torch.no_grad():
            val_mse = torch.mean((model(x_val_t) - x_val_t) ** 2).item()

        is_best = val_mse < best_val - MIN_DELTA
        if is_best:
            best_val = val_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        log_rows.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "lr": sched.get_last_lr()[0],
                "is_best": int(is_best),
            }
        )

        if epochs_since_improve >= PATIENCE:
            stopped_epoch = epoch
            break

    model.load_state_dict(best_state)
    return model, log_rows, best_epoch, stopped_epoch


if __name__ == "__main__":
    t0 = time.time()

    print("== corpus ==")
    entries = prepare_corpus(RAW_CSV, CORPUS_CSV)
    print(f"{len(entries)} cleaned words")

    print("== embeddings (cached in data/embeddings.npz) ==")
    words, cefr, vecs = embed_corpus(entries, EMB_CACHE)
    print(f"embedded {len(words)} words, dim={vecs.shape[1]}")

    split = make_split(len(words), VAL_FRACTION, SEED)
    with open(SPLIT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word", "split"])
        w.writerows(zip(words, split))

    train_mask = split == "train"
    val_mask = split == "val"
    x_train = vecs[train_mask]
    x_val = vecs[val_mask]
    print(f"train={x_train.shape[0]} val={x_val.shape[0]}")

    x_val_t = torch.from_numpy(x_val)

    print("== training (early stopping, patience=%d) ==" % PATIENCE)
    model, log_rows, best_epoch, stopped_epoch = train_model(x_train, x_val_t)
    print(f"stopped at epoch {stopped_epoch}, restored best epoch {best_epoch}")

    with open(LOG_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_mse", "val_mse", "lr", "is_best"])
        w.writeheader()
        w.writerows(log_rows)

    print("== PCA convergence check ==")
    pca = M.pca_baseline(x_train, k=3)
    model.eval()
    with torch.no_grad():
        x_val_hat = model(x_val_t).numpy()
        x_train_hat = model(torch.from_numpy(x_train)).numpy()
    trained_train_mse = float(np.mean((x_train - x_train_hat) ** 2))
    gap_pct = 100 * (trained_train_mse - pca["mse"]) / pca["mse"]
    print(f"trained train MSE = {trained_train_mse:.6f}")
    print(f"exact PCA MSE     = {pca['mse']:.6f}")
    print(f"gap = {gap_pct:.3f}%  ({'OK' if abs(gap_pct) < 1.0 else 'WARNING: did not converge to PCA optimum'})")

    print("== metrics (val split) ==")
    val_cos = M.cosine_sim(x_val, x_val_hat)
    val_mse_per = M.mse_per_row(x_val, x_val_hat)
    mu_np = model.mu.detach().numpy()
    ev_ratio = M.explained_variance_ratio(x_val, x_val_hat, mu_np)
    spectrum = M.spectrum_table(pca["singular_values"], n_samples=x_train.shape[0], top_k=20)
    val_cefr = [c for c, m in zip(cefr, val_mask) if m]
    breakdown = M.cefr_breakdown(val_cefr, val_cos, val_mse_per)

    metrics = {
        "n_train": int(x_train.shape[0]),
        "n_val": int(x_val.shape[0]),
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "val_mse": float(val_mse_per.mean()),
        "val_mse_median": float(np.median(val_mse_per)),
        "val_cosine_mean": float(val_cos.mean()),
        "val_cosine_median": float(np.median(val_cos)),
        "explained_variance_ratio": ev_ratio,
        "pca_baseline_mse": pca["mse"],
        "pca_vs_trained_gap_pct": gap_pct,
        "cefr_breakdown": breakdown,
        "spectrum_top20": spectrum,
    }
    Path("artifacts").mkdir(exist_ok=True)
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"explained variance ratio (val, k=3) = {ev_ratio:.4f}")
    print(f"val cosine mean = {val_cos.mean():.4f}")

    print("== saving model + cloud ==")
    with torch.no_grad():
        z_all = model.encode(torch.from_numpy(vecs)).numpy()
        x_hat_all = model.decode(torch.from_numpy(z_all)).numpy()
    z_scale = z_all.std(axis=0)
    model.save_npz(MODEL_NPZ, z_scale=z_scale, best_epoch=best_epoch, stopped_epoch=stopped_epoch)

    cos_all = M.cosine_sim(vecs, x_hat_all)
    mse_all = M.mse_per_row(vecs, x_hat_all)
    with open(CLOUD_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word", "cefr", "split", "x", "y", "z", "cosine", "mse"])
        for word, c, s, xyz, cs, ms in zip(words, cefr, split, z_all, cos_all, mse_all):
            w.writerow([word, c, s, xyz[0], xyz[1], xyz[2], cs, ms])

    print(f"done in {time.time() - t0:.1f}s")
