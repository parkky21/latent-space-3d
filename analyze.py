"""Read artifacts/data -> write every CSV, figure, and the report into analysis/.

Separate from train.py so analysis can be re-run without retraining.
Runs for either trained model:

    uv run analyze.py                  # linear   -> analysis/
    uv run analyze.py --model nonlinear  # nonlinear -> analysis/nonlinear/

The linear model's outputs keep their original top-level paths; the
nonlinear model's mirror them inside analysis/nonlinear/.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from latent_space import plots as P

DATA = Path("data")
ARTIFACTS = Path("artifacts")

MODELS = {
    "linear": {
        "cloud": DATA / "cloud.csv",
        "log": DATA / "training_log.csv",
        "metrics": ARTIFACTS / "metrics.json",
        "out": Path("analysis"),
        "title": "linear (W_down / W_up, no activation)",
    },
    "nonlinear": {
        "cloud": DATA / "cloud_nonlinear.csv",
        "log": DATA / "training_log_nonlinear.csv",
        "metrics": ARTIFACTS / "metrics_nonlinear.json",
        "out": Path("analysis/nonlinear"),
        "title": "nonlinear (384->128->3->128->384, GELU)",
    },
}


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
    }
    # Only the linear model has a closed-form optimum to compare against.
    if "pca_baseline_mse" in metrics:
        flat["pca_baseline_mse"] = metrics["pca_baseline_mse"]
        flat["pca_vs_trained_gap_pct"] = metrics["pca_vs_trained_gap_pct"]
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
    is_linear = "pca_vs_trained_gap_pct" in metrics
    arch = metrics.get("architecture", "384 → 3 → 384, two matrices, no activation")

    if is_linear:
        gap = metrics["pca_vs_trained_gap_pct"]
        title = "MiniLM 384D → 3D linear autoencoder"
        headline = f"""- **Explained variance at k=3: {ev:.1%}.** Three dimensions capture only
  {ev:.1%} of the variance in MiniLM's 384-dim embedding space. This is a
  hard mathematical ceiling, not a training shortfall: a linear
  encoder/decoder pair's best possible solution is exactly PCA, and the
  trained matrices land within {gap:.3f}% of the exact PCA MSE — training
  converged to the optimum."""
    else:
        title = "MiniLM 384D → 3D nonlinear autoencoder"
        headline = f"""- **Architecture: `{arch}`.**
- **Explained variance at k=3: {ev:.1%}.** Adding a GELU nonlinearity lets
  the encoder bend, recovering more than the linear model's ~6.3% — but the
  3-dim bottleneck still dominates by a wide margin.
- Unlike the linear model, there is **no closed-form optimum** to verify
  against here: this loss surface is nonconvex, so a smooth-looking training
  curve is not proof of a good solution. (An earlier run of this same
  architecture collapsed silently under weight decay — see
  [`../architecture_comparison.md`](../architecture_comparison.md).)"""

    spec = metrics.get("spectrum_top20")
    if spec:
        cum20 = spec[-1]["cumulative_var"]
        spectrum_note = (
            f"- Even generously extending to k=20 dimensions only recovers\n"
            f"  **{cum20:.1%}** of variance — MiniLM's embedding space is close to\n"
            f"  isotropic (variance spread evenly across many directions), which is\n"
            f"  actually a *good* property for retrieval quality but a bad one for\n"
            f"  low-dimensional compression.\n"
        )
    else:
        spectrum_note = (
            "- The PCA variance spectrum is a property of the *data*, not of any\n"
            "  model, so it is reported once in the linear run\n"
            "  ([`../spectrum.csv`](../spectrum.csv),\n"
            "  [`../figures/02_variance_spectrum.png`](../figures/02_variance_spectrum.png))\n"
            "  rather than duplicated here.\n"
        )

    if is_linear:
        fig01_note = (
            "**01 — Loss curve.** Training and validation MSE per epoch, with the\n"
            "exact PCA MSE as a reference line and the restored best epoch marked.\n"
            "The trained curve settles onto the PCA line, confirming convergence;\n"
            "the marker shows early stopping restored the best-observed weights\n"
            "rather than whatever the final epoch left behind.\n"
        )
        fig02_block = (
            "\n![Variance spectrum](figures/02_variance_spectrum.png)\n\n"
            "**02 — Variance spectrum.** The most direct picture of the bottleneck:\n"
            "each bar is one principal component's share of variance, the red line\n"
            "is the running total. k=3 is marked — this is the single number that\n"
            "explains why reconstruction can't be near-perfect.\n"
        )
    else:
        fig01_note = (
            "**01 — Loss curve.** Training and validation MSE per epoch, with the\n"
            "restored best epoch marked. There is no PCA reference line here: this\n"
            "model is nonconvex and has no closed-form optimum to plot against.\n"
            "A smooth curve confirms training was *stable*, not that it found the\n"
            "best available solution — the two are easy to confuse.\n"
        )
        fig02_block = ""

    md = f"""# Analysis report — {title}

## Headline numbers

{headline}
- **Mean reconstruction cosine similarity: {cos:.3f}** on held-out words.
  Cosine looks more forgiving than the variance number because MiniLM
  embeddings share a large common component that even a crude reconstruction
  partially matches.
{spectrum_note}
## Figures

![Loss curve](figures/01_loss_curve.png)

{fig01_note}
{fig02_block}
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


def run(model_key: str) -> None:
    spec = MODELS[model_key]
    cloud_csv, log_csv, metrics_json = spec["cloud"], spec["log"], spec["metrics"]
    out, figs = spec["out"], spec["out"] / "figures"

    missing = [str(p) for p in (cloud_csv, log_csv, metrics_json) if not p.exists()]
    if missing:
        raise SystemExit(
            f"Missing {missing} -- run the matching training script first "
            f"(`uv run train.py` for linear, `uv run train_nonlinear.py` for nonlinear)."
        )

    figs.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(metrics_json.read_text())
    cloud_rows = _read_csv(cloud_csv)

    print(f"== {model_key}: {spec['title']} ==")
    print("-- CSVs --")
    write_summary_metrics(metrics, out / "summary_metrics.csv")
    write_cefr_breakdown(metrics, out / "cefr_breakdown.csv")
    # The PCA spectrum is a property of the DATA, not of any model, so it is
    # only emitted once (with the linear run) rather than duplicated.
    if "spectrum_top20" in metrics:
        write_spectrum(metrics, out / "spectrum.csv")

    print("-- figures --")
    P.plot_loss_curve(str(log_csv), str(metrics_json), str(figs / "01_loss_curve.png"))
    if "spectrum_top20" in metrics:
        P.plot_variance_spectrum(str(metrics_json), str(figs / "02_variance_spectrum.png"))
    P.plot_cosine_histogram(str(cloud_csv), str(figs / "03_cosine_histogram.png"))
    P.plot_cefr_breakdown(str(metrics_json), str(figs / "04_cefr_breakdown.png"), str(cloud_csv))
    P.plot_cloud_planes(str(cloud_csv), str(figs / "05_cloud_planes.png"))
    P.plot_cloud_3d(str(cloud_csv), str(figs / "06_cloud_3d.png"))
    P.plot_distance_distortion(str(cloud_csv), str(figs / "07_distance_distortion.png"))
    overlaps, sample_idx = P.plot_neighbor_overlap(str(cloud_csv), str(figs / "08_neighbor_overlap.png"))
    print(f"   mean neighbor overlap@10 = {overlaps.mean():.4f}")

    write_per_word_metrics(cloud_rows, overlaps, sample_idx, out / "per_word_metrics.csv")

    print("-- report --")
    write_report(metrics, out / "report.md")
    print(f"done -> {out}/\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=[*MODELS, "all"], default="linear")
    args = ap.parse_args()
    for key in (list(MODELS) if args.model == "all" else [args.model]):
        run(key)
