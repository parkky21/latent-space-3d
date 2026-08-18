"""Train the deep-linear autoencoder (same 384->128->3->128->384 shape as
the nonlinear model, but no activation) on the exact same train/val split
as train.py's shallow-linear model and train_nonlinear.py's nonlinear one.

This is the fair control: same depth and parameter count as the nonlinear
model, isolating whether its edge comes from the GELU curve or just from
having more capacity/a deeper path. See model_deep_linear.py for why its
best possible answer is mathematically identical to the shallow-linear
model's PCA optimum.

Requires data/embeddings.npz and data/split.csv to already exist (run
train.py first). Entry point: `uv run train_deep_linear.py`.
"""
from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from latent_space.model_deep_linear import DeepLinearAutoencoder
from latent_space import metrics as M

SEED = 0
MAX_EPOCHS = 4000
PATIENCE = 150
MIN_DELTA = 1e-7
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 0.0

EMB_CACHE = "data/embeddings.npz"
SPLIT_CSV = "data/split.csv"
LOG_CSV = "data/training_log_deep_linear.csv"
CLOUD_CSV = "data/cloud_deep_linear.csv"
MODEL_PT = "artifacts/model_deep_linear.pt"
METRICS_JSON = "artifacts/metrics_deep_linear.json"
LINEAR_METRICS_JSON = "artifacts/metrics.json"


def load_split():
    if not Path(EMB_CACHE).exists() or not Path(SPLIT_CSV).exists():
        raise SystemExit("data/embeddings.npz or data/split.csv missing -- run `uv run train.py` first.")
    emb = np.load(EMB_CACHE, allow_pickle=True)
    words = list(emb["words"])
    cefr = list(emb["cefr"])
    vecs = emb["vecs"].astype(np.float32)
    split_by_word = {}
    with open(SPLIT_CSV, newline="") as f:
        for row in csv.DictReader(f):
            split_by_word[row["word"]] = row["split"]
    split = np.array([split_by_word[w] for w in words], dtype=object)
    return words, cefr, vecs, split


def train_model(x_train: np.ndarray, x_val_t: torch.Tensor):
    torch.manual_seed(SEED)
    model = DeepLinearAutoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)

    x_t = torch.from_numpy(x_train)
    n = x_t.shape[0]

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    log_rows = []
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
            {"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse,
             "lr": sched.get_last_lr()[0], "is_best": int(is_best)}
        )

        if epochs_since_improve >= PATIENCE:
            stopped_epoch = epoch
            break

    model.load_state_dict(best_state)
    return model, log_rows, best_epoch, stopped_epoch


if __name__ == "__main__":
    t0 = time.time()

    print("== loading cached embeddings + linear model's split ==")
    words, cefr, vecs, split = load_split()
    train_mask = split == "train"
    val_mask = split == "val"
    x_train = vecs[train_mask]
    x_val = vecs[val_mask]
    print(f"train={x_train.shape[0]} val={x_val.shape[0]} (same split as the linear model)")

    x_val_t = torch.from_numpy(x_val)

    print(f"== training deep-linear autoencoder (no activation) (hidden={128}, patience={PATIENCE}) ==")
    model, log_rows, best_epoch, stopped_epoch = train_model(x_train, x_val_t)
    print(f"stopped at epoch {stopped_epoch}, restored best epoch {best_epoch}")

    with open(LOG_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_mse", "val_mse", "lr", "is_best"])
        w.writeheader()
        w.writerows(log_rows)

    model.eval()
    with torch.no_grad():
        x_val_hat = model(x_val_t).numpy()

    mu_train = x_train.mean(axis=0)
    val_cos = M.cosine_sim(x_val, x_val_hat)
    val_mse_per = M.mse_per_row(x_val, x_val_hat)
    ev_ratio = M.explained_variance_ratio(x_val, x_val_hat, mu_train)
    val_cefr = [c for c, m in zip(cefr, val_mask) if m]
    breakdown = M.cefr_breakdown(val_cefr, val_cos, val_mse_per)

    metrics = {
        "architecture": f"384 -> {model.hidden_dim} -> 3 -> {model.hidden_dim} -> 384, no activation, weight_decay={WEIGHT_DECAY}",
        "n_train": int(x_train.shape[0]),
        "n_val": int(x_val.shape[0]),
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "val_mse": float(val_mse_per.mean()),
        "val_mse_median": float(np.median(val_mse_per)),
        "val_cosine_mean": float(val_cos.mean()),
        "val_cosine_median": float(np.median(val_cos)),
        "explained_variance_ratio": ev_ratio,
        "cefr_breakdown": breakdown,
    }
    Path("artifacts").mkdir(exist_ok=True)
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"explained variance ratio (val) = {ev_ratio:.4f}")
    print(f"val cosine mean = {val_cos.mean():.4f}")

    if Path(LINEAR_METRICS_JSON).exists():
        lin = json.loads(Path(LINEAR_METRICS_JSON).read_text())
        print("\n== vs. shallow-linear model (same split) ==")
        print(f"  explained variance : linear {lin['explained_variance_ratio']:.4f}  ->  nonlinear {ev_ratio:.4f}")
        print(f"  val cosine mean    : linear {lin['val_cosine_mean']:.4f}  ->  nonlinear {val_cos.mean():.4f}")
        print(f"  val MSE            : linear {lin['val_mse']:.6f}  ->  nonlinear {val_mse_per.mean():.6f}")

    print("== saving model + cloud ==")
    with torch.no_grad():
        z_all = model.encode(torch.from_numpy(vecs)).numpy()
        x_hat_all = model.decode(torch.from_numpy(z_all)).numpy()
    z_scale = z_all.std(axis=0)
    model.save(MODEL_PT)

    cos_all = M.cosine_sim(vecs, x_hat_all)
    mse_all = M.mse_per_row(vecs, x_hat_all)
    with open(CLOUD_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word", "cefr", "split", "x", "y", "z", "cosine", "mse"])
        for word, c, s, xyz, cs, ms in zip(words, cefr, split, z_all, cos_all, mse_all):
            w.writerow([word, c, s, xyz[0], xyz[1], xyz[2], cs, ms])

    print(f"done in {time.time() - t0:.1f}s")
