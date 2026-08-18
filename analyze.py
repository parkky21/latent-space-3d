"""Read artifacts/data -> write every CSV, figure, and the report into analysis/.

Separate from train.py so analysis can be re-run without retraining.
Entry point: `uv run analyze.py`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from latent_space import plots as P

DATA = Path("data")
ARTIFACTS = Path("artifacts")
OUT = Path("analysis")
FIGS = OUT / "figures"

CLOUD_CSV = DATA / "cloud.csv"
LOG_CSV = DATA / "training_log.csv"
METRICS_JSON = ARTIFACTS / "metrics.json"


def _read_csv(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_summary_metrics(metrics: dict, out_path: Path) -> None:
    flat = {
        "n_train": metrics["n_train"],
        "n_val": metrics["n_val"],
        "best_epoch": metrics["best_epoch"],
        "stopped_epoch": metrics["stopped_epoch"],
        "val_mse_mean": metrics["val_mse"],
        "val_mse_median": metrics["val_mse_median"],
        "val_cosine_mean": metrics["val_cosine_mean"],
        "val_cosine_median": metrics["val_cosine_median"],
        "explained_variance_ratio_k3": metrics["explained_variance_ratio"],
        "pca_baseline_mse": metrics["pca_baseline_mse"],
        "pca_vs_trained_gap_pct": metrics["pca_vs_trained_gap_pct"],
    }
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in flat.items():
            w.writerow([k, v])


def write_cefr_breakdown(metrics: dict, out_path: Path) -> None:
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cefr", "n", "mean_cosine", "mean_mse"])
        w.writeheader()
        w.writerows(metrics["cefr_breakdown"])


def write_spectrum(metrics: dict, out_path: Path) -> None:
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "singular_value", "explained_var", "cumulative_var"])
        w.writeheader()
        w.writerows(metrics["spectrum_top20"])


def write_per_word_metrics(cloud_rows: list[dict], overlaps, sample_idx, out_path: Path) -> None:
    overlap_by_idx = {int(i): float(o) for i, o in zip(sample_idx, overlaps)}
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word", "cefr", "cosine", "mse", "neighbor_overlap_at_10"])
        for idx, r in enumerate(cloud_rows):
            ov = overlap_by_idx.get(idx, "")
            w.writerow([r["word"], r["cefr"], r["cosine"], r["mse"], ov])


def write_report(metrics: dict, out_path: Path) -> None:
    ev = metrics["explained_variance_ratio"]
    cos = metrics["val_cosine_mean"]
    gap = metrics["pca_vs_trained_gap_pct"]
    spec = metrics["spectrum_top20"]
    cum20 = spec[-1]["cumulative_var"]

    md = f"""# Analysis report — MiniLM 384D → 3D linear autoencoder

## Headline numbers

- **Explained variance at k=3: {ev:.1%}.** Three dimensions capture only
  {ev:.1%} of the variance in MiniLM's 384-dim embedding space. This is a
  hard mathematical ceiling, not a training shortfall: a linear
  encoder/decoder pair's best possible solution is exactly PCA, and the
  trained matrices land within {gap:.3f}% of the exact PCA MSE — training
  converged to the optimum.
- **Mean reconstruction cosine similarity: {cos:.3f}** on held-out words.
  Cosine looks more forgiving than the variance number because MiniLM
  embeddings share a large common component that even a crude reconstruction
  partially matches.
- Even generously extending to k=20 dimensions only recovers
  **{cum20:.1%}** of variance — MiniLM's embedding space is close to
  isotropic (variance spread evenly across many directions), which is
  actually a *good* property for retrieval quality but a bad one for
  low-dimensional linear compression.

## Figures

![Loss curve](figures/01_loss_curve.png)

**01 — Loss curve.** Training and validation MSE per epoch, with the exact
PCA MSE as a reference line and the restored best epoch marked. The trained
curve settles onto the PCA line, confirming convergence; the marker shows
early stopping restored the best-observed weights rather than whatever the
final epoch left behind.

![Variance spectrum](figures/02_variance_spectrum.png)

**02 — Variance spectrum.** The most direct picture of the bottleneck: each
bar is one principal component's share of variance, the red line is the
running total. k=3 is marked — this is the single number that explains why
reconstruction can't be near-perfect.

![Cosine histogram](figures/03_cosine_histogram.png)

**03 — Cosine similarity distribution.** Not just the mean — the full spread
across all 8.6k words, including the tail of words the model reconstructs
worst.

![CEFR breakdown](figures/04_cefr_breakdown.png)

**04 — Reconstruction quality by CEFR level.** Tests whether common (A1)
words reconstruct better than rare (C2) ones.

![Cloud planes](figures/05_cloud_planes.png)

**05 — Three plane projections.** Static mirror of the live X-Y / X-Z / Y-Z
views in the web app, colored by CEFR level.

![Cloud 3D](figures/06_cloud_3d.png)

**06 — 3D scatter, three angles.** Same cloud, viewed from three camera
positions.

![Distance distortion](figures/07_distance_distortion.png)

**07 — Distance distortion.** For ~200k sampled word pairs, 384-dim cosine
similarity (x-axis) vs. 3-dim euclidean distance (y-axis). A perfect
compression would show a tight diagonal trend; the actual spread shows how
much pairwise structure survives the squeeze.

![Neighbor overlap](figures/08_neighbor_overlap.png)

**08 — Neighbor overlap@10.** For a sample of words, what fraction of a
word's 10 nearest neighbors in 384-dim space are still its 10 nearest
neighbors in 3-dim space. This is the number behind the "neighbors changed"
comparison in the interactive UI.

## What this means

Three dimensions is a hard information bottleneck for a 384-dim sentence
embedding space, and this project reports that honestly rather than
engineering the numbers to look better. The 3D visualization is genuinely
useful for seeing *some* structure (CEFR level clusters loosely, related
words often land near each other) — but it is a lossy 2D-photograph-of-a-3D-scene
view of the real embedding space, not a faithful compression of it. The
per-word cosine, the neighbor-overlap panel, and this report exist so that's
never hidden from anyone using the app.
"""
    out_path.write_text(md)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(METRICS_JSON.read_text())
    cloud_rows = _read_csv(CLOUD_CSV)

    print("== writing CSVs ==")
    write_summary_metrics(metrics, OUT / "summary_metrics.csv")
    write_cefr_breakdown(metrics, OUT / "cefr_breakdown.csv")
    write_spectrum(metrics, OUT / "spectrum.csv")

    print("== figures 1-6 ==")
    P.plot_loss_curve(str(LOG_CSV), str(METRICS_JSON), str(FIGS / "01_loss_curve.png"))
    P.plot_variance_spectrum(str(METRICS_JSON), str(FIGS / "02_variance_spectrum.png"))
    P.plot_cosine_histogram(str(CLOUD_CSV), str(FIGS / "03_cosine_histogram.png"))
    P.plot_cefr_breakdown(str(METRICS_JSON), str(FIGS / "04_cefr_breakdown.png"), str(CLOUD_CSV))
    P.plot_cloud_planes(str(CLOUD_CSV), str(FIGS / "05_cloud_planes.png"))
    P.plot_cloud_3d(str(CLOUD_CSV), str(FIGS / "06_cloud_3d.png"))

    print("== figures 7-8 (pairwise, uses embeddings.npz) ==")
    P.plot_distance_distortion(str(CLOUD_CSV), str(FIGS / "07_distance_distortion.png"))
    overlaps, sample_idx = P.plot_neighbor_overlap(str(CLOUD_CSV), str(FIGS / "08_neighbor_overlap.png"))
    print(f"mean neighbor overlap@10 = {overlaps.mean():.3f}")

    write_per_word_metrics(cloud_rows, overlaps, sample_idx, OUT / "per_word_metrics.csv")

    print("== report ==")
    write_report(metrics, OUT / "report.md")

    print("done -> analysis/")
