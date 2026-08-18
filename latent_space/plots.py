"""One function per figure. All read from artifacts/data on disk; no shared state."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CEFR_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]
CEFR_COLORS = {
    "A1": "#2b6cb0",
    "A2": "#3182ce",
    "B1": "#38a169",
    "B2": "#d69e2e",
    "C1": "#dd6b20",
    "C2": "#c53030",
}


def _read_csv(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_loss_curve(log_csv: str, metrics_json: str, out_path: str) -> None:
    rows = _read_csv(log_csv)
    epochs = [int(r["epoch"]) for r in rows]
    train_mse = [float(r["train_mse"]) for r in rows]
    val_mse = [float(r["val_mse"]) for r in rows]
    metrics = json.load(open(metrics_json))
    # Only the linear model has a closed-form optimum to plot against.
    pca_mse = metrics.get("pca_baseline_mse")
    best_epoch = metrics["best_epoch"]
    best_val = val_mse[epochs.index(best_epoch)]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_mse, label="train MSE", color="#3182ce")
    ax.plot(epochs, val_mse, label="val MSE", color="#dd6b20")
    if pca_mse is not None:
        ax.axhline(pca_mse, color="#2d3748", linestyle="--", linewidth=1, label="exact PCA MSE (train)")
    ax.scatter([best_epoch], [best_val], color="#c53030", zorder=5, label=f"restored best (epoch {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE")
    ax.set_title(
        "Training loss vs. exact PCA optimum" if pca_mse is not None
        else "Training loss (no closed-form optimum exists for this model)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_variance_spectrum(metrics_json: str, out_path: str) -> None:
    metrics = json.load(open(metrics_json))
    spec = metrics["spectrum_top20"]
    ks = [r["k"] for r in spec]
    ev = [r["explained_var"] for r in spec]
    cum = [r["cumulative_var"] for r in spec]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(ks, ev, color="#a0aec0", label="per-component variance")
    ax1.set_xlabel("component k")
    ax1.set_ylabel("explained variance (per component)")
    ax2 = ax1.twinx()
    ax2.plot(ks, cum, color="#c53030", marker="o", markersize=3, label="cumulative variance")
    ax2.set_ylabel("cumulative explained variance")
    ax2.axvline(3, color="#2d3748", linestyle="--", linewidth=1)
    ax2.annotate(
        f"k=3 -> {cum[2]:.1%}",
        xy=(3, cum[2]),
        xytext=(5, cum[2] + 0.03),
        arrowprops=dict(arrowstyle="->"),
    )
    fig.suptitle("Variance spectrum: the cost of stopping at 3 dimensions")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cosine_histogram(cloud_csv: str, out_path: str) -> None:
    rows = _read_csv(cloud_csv)
    cos = np.array([float(r["cosine"]) for r in rows])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(cos, bins=60, color="#3182ce", edgecolor="white", linewidth=0.3)
    ax.axvline(cos.mean(), color="#c53030", linestyle="--", label=f"mean = {cos.mean():.3f}")
    ax.axvline(np.median(cos), color="#dd6b20", linestyle="--", label=f"median = {np.median(cos):.3f}")
    ax.set_xlabel("cosine(x, x_hat) per word")
    ax.set_ylabel("count")
    ax.set_title("Reconstruction quality distribution (all 8.6k words)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cefr_breakdown(metrics_json: str, out_path: str, cloud_csv: str) -> None:
    rows = _read_csv(cloud_csv)
    by_level = {lvl: [] for lvl in CEFR_ORDER}
    for r in rows:
        if r["cefr"] in by_level:
            by_level[r["cefr"]].append(float(r["cosine"]))
    data = [by_level[lvl] for lvl in CEFR_ORDER]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, tick_labels=CEFR_ORDER, patch_artist=True, showfliers=False)
    for patch, lvl in zip(bp["boxes"], CEFR_ORDER):
        patch.set_facecolor(CEFR_COLORS[lvl])
        patch.set_alpha(0.7)
    ax.set_ylabel("cosine(x, x_hat)")
    ax.set_xlabel("CEFR level")
    ax.set_title("Reconstruction quality by word difficulty")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cloud_planes(cloud_csv: str, out_path: str) -> None:
    rows = _read_csv(cloud_csv)
    xyz = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    colors = [CEFR_COLORS.get(r["cefr"], "#718096") for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    pairs = [(0, 1, "X-Y"), (0, 2, "X-Z"), (1, 2, "Y-Z")]
    for ax, (i, j, title) in zip(axes, pairs):
        ax.scatter(xyz[:, i], xyz[:, j], c=colors, s=3, alpha=0.4, linewidths=0)
        ax.set_title(title)
        ax.set_xlabel("xyz"[i])
        ax.set_ylabel("xyz"[j])
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, label=lvl, markersize=8)
               for lvl, c in CEFR_COLORS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Three plane projections of the 3D latent space", y=1.1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cloud_3d(cloud_csv: str, out_path: str) -> None:
    rows = _read_csv(cloud_csv)
    xyz = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    colors = [CEFR_COLORS.get(r["cefr"], "#718096") for r in rows]

    fig = plt.figure(figsize=(18, 6.5))
    angles = [(20, 30), (20, 120), (20, 210)]
    for k, (elev, azim) in enumerate(angles, start=1):
        ax = fig.add_subplot(1, 3, k, projection="3d")
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=3, alpha=0.4, linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"elev={elev}, azim={azim}", pad=12)
        ax.set_xlabel("x", labelpad=10)
        ax.set_ylabel("y", labelpad=10)
        ax.set_zlabel("z", labelpad=10)
        ax.tick_params(pad=2)
    fig.suptitle("3D latent space from three camera angles")
    fig.subplots_adjust(left=0.03, right=0.97, wspace=0.35, top=0.88, bottom=0.05)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_distance_distortion(cloud_csv: str, out_path: str, n_pairs: int = 200_000, seed: int = 0) -> None:
    rows = _read_csv(cloud_csv)
    xyz = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    # Reconstruct approximate 384-dim cosine from stored per-word cosine is not
    # possible pairwise; instead we need original embeddings. Read from npz.
    emb = np.load("data/embeddings.npz", allow_pickle=True)
    words_order = list(emb["words"])
    row_words = [r["word"] for r in rows]
    idx_map = {w: i for i, w in enumerate(words_order)}
    order_idx = np.array([idx_map[w] for w in row_words])
    vecs = emb["vecs"].astype(np.float32)[order_idx]

    rng = np.random.default_rng(seed)
    n = len(rows)
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    mask = i != j
    i, j = i[mask], j[mask]

    cos_384 = np.sum(vecs[i] * vecs[j], axis=1)  # already unit-norm
    dist_3d = np.linalg.norm(xyz[i] - xyz[j], axis=1)

    fig, ax = plt.subplots(figsize=(8, 6))
    hb = ax.hexbin(cos_384, dist_3d, gridsize=60, cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=ax, label="pair count")
    ax.set_xlabel("384-dim cosine similarity")
    ax.set_ylabel("3-dim euclidean distance")
    ax.set_title(f"Distortion: {len(i):,} sampled word pairs")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_neighbor_overlap(cloud_csv: str, out_path: str, k: int = 10, sample_n: int = 800, seed: int = 0) -> None:
    rows = _read_csv(cloud_csv)
    xyz = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    emb = np.load("data/embeddings.npz", allow_pickle=True)
    words_order = list(emb["words"])
    row_words = [r["word"] for r in rows]
    idx_map = {w: i for i, w in enumerate(words_order)}
    order_idx = np.array([idx_map[w] for w in row_words])
    vecs = emb["vecs"].astype(np.float32)[order_idx]

    n = len(rows)
    rng = np.random.default_rng(seed)
    sample = rng.choice(n, size=min(sample_n, n), replace=False)

    sim_384_full = vecs @ vecs.T  # (n, n)
    overlaps = []
    for idx in sample:
        d3 = np.linalg.norm(xyz - xyz[idx], axis=1)
        d3[idx] = np.inf
        nn_3d = set(np.argsort(d3)[:k])

        s384 = sim_384_full[idx].copy()
        s384[idx] = -np.inf
        nn_384 = set(np.argsort(-s384)[:k])

        overlaps.append(len(nn_3d & nn_384) / k)

    overlaps = np.array(overlaps)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(overlaps, bins=np.linspace(0, 1, k + 1) - 1 / (2 * k), color="#3182ce", edgecolor="white")
    ax.axvline(overlaps.mean(), color="#c53030", linestyle="--", label=f"mean overlap@{k} = {overlaps.mean():.2f}")
    ax.set_xlabel(f"neighbor overlap@{k} (384-dim vs 3-dim)")
    ax.set_ylabel(f"count (of {len(sample)} sampled words)")
    ax.set_title("How much do a word's nearest neighbors change after the squeeze?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return overlaps, sample
