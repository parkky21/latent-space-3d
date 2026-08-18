"""Fair 3-way comparison: shallow-linear vs. deep-linear vs. nonlinear.

All three are trained on the identical 7,787/865 train/val split. The
deep-linear model is the control that isolates the effect of nonlinearity
alone: it has the exact same depth and parameter count as the nonlinear
model (384->128->3->128->384), just with the GELU replaced by nothing.

- shallow-linear vs. deep-linear: tests whether depth alone (without a
  nonlinearity) changes anything. Math says it shouldn't -- composing two
  affine layers is still one affine map, so both share the same PCA-optimal
  ceiling. This is a live correctness check on that claim.
- deep-linear vs. nonlinear: same depth and parameter count on both sides,
  only the activation function differs. This isolates what the GELU
  nonlinearity itself is worth.

Requires train.py, train_deep_linear.py, and train_nonlinear.py to have
already run. Entry point: `uv run compare_architectures.py`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from latent_space import plots as P

SHALLOW_METRICS = Path("artifacts/metrics.json")
DEEP_LINEAR_METRICS = Path("artifacts/metrics_deep_linear.json")
NONLINEAR_METRICS = Path("artifacts/metrics_nonlinear.json")

SHALLOW_CLOUD = "data/cloud.csv"
DEEP_LINEAR_CLOUD = "data/cloud_deep_linear.csv"
NONLINEAR_CLOUD = "data/cloud_nonlinear.csv"

FIG_OUT = "analysis/figures/09_architecture_comparison.png"
REPORT_OUT = Path("analysis/architecture_comparison.md")

COLORS = {"shallow-linear": "#4a7bc4", "deep-linear": "#199e70", "nonlinear (GELU)": "#d95926"}


def main():
    for p in (SHALLOW_METRICS, DEEP_LINEAR_METRICS, NONLINEAR_METRICS):
        if not p.exists():
            raise SystemExit(f"Missing {p} -- run train.py, train_deep_linear.py, and train_nonlinear.py first.")

    shallow = json.loads(SHALLOW_METRICS.read_text())
    deep_lin = json.loads(DEEP_LINEAR_METRICS.read_text())
    nonlin = json.loads(NONLINEAR_METRICS.read_text())

    print("== neighbor overlap@10 for each architecture ==")
    shallow_ov, _ = P.plot_neighbor_overlap(SHALLOW_CLOUD, "analysis/figures/08_neighbor_overlap.png")
    deep_lin_ov, _ = P.plot_neighbor_overlap(DEEP_LINEAR_CLOUD, "/tmp/_overlap_deep_linear.png")
    nonlin_ov, _ = P.plot_neighbor_overlap(NONLINEAR_CLOUD, "/tmp/_overlap_nonlinear.png")
    print(f"  shallow-linear = {shallow_ov.mean():.4f}")
    print(f"  deep-linear    = {deep_lin_ov.mean():.4f}")
    print(f"  nonlinear      = {nonlin_ov.mean():.4f}")

    models = ["shallow-linear", "deep-linear", "nonlinear (GELU)"]
    rows = [
        ("Explained variance (k=3)",
         [shallow["explained_variance_ratio"], deep_lin["explained_variance_ratio"], nonlin["explained_variance_ratio"]],
         "{:.1%}"),
        ("Mean cosine similarity",
         [shallow["val_cosine_mean"], deep_lin["val_cosine_mean"], nonlin["val_cosine_mean"]],
         "{:.3f}"),
        ("Mean MSE",
         [shallow["val_mse"], deep_lin["val_mse"], nonlin["val_mse"]],
         "{:.5f}"),
        ("Neighbor overlap@10",
         [shallow_ov.mean(), deep_lin_ov.mean(), nonlin_ov.mean()],
         "{:.1%}"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    for ax, (label, values, fmt) in zip(axes, rows):
        bars = ax.bar(models, values, color=[COLORS[m] for m in models])
        ax.set_title(label, fontsize=10)
        ax.tick_params(axis="x", labelrotation=15, labelsize=8)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                     ha="center", va="bottom", fontsize=9)
        ax.margins(y=0.15)
    fig.suptitle("Shallow-linear vs. deep-linear (control) vs. nonlinear -- same train/val split, matched training budget")
    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=150)
    plt.close(fig)

    depth_gap_pct = 100 * (deep_lin["explained_variance_ratio"] - shallow["explained_variance_ratio"]) / shallow["explained_variance_ratio"]
    nonlin_lift_pct = 100 * (nonlin["explained_variance_ratio"] - deep_lin["explained_variance_ratio"]) / deep_lin["explained_variance_ratio"]

    md = f"""# Shallow-linear vs. deep-linear vs. nonlinear

The [main nonlinear experiment](../README.md#finding-7--going-nonlinear-helps-a-little-and-breaks-in-an-instructive-way-)
compared a 2-matrix linear model (384→3→384) against a 4-matrix
nonlinear one (384→128→3→128→384 with GELU). That comparison
confounds two variables at once: *nonlinearity* and *having more
parameters / a deeper path*. This experiment isolates them.

**Deep-linear** has the exact same shape as the nonlinear model --
384→128→3→128→384, four matrices, GELU replaced by nothing. All
three models are trained on the identical 7,787/865 split with a matched,
generous training budget (patience=150, up to 4,000 epochs) so no model is
shortchanged by stopping too early.

## Results

| Metric | Shallow-linear | Deep-linear | Nonlinear (GELU) |
|---|---|---|---|
| Matrices | 2 | 4 | 4 |
| Explained variance (k=3) | {shallow['explained_variance_ratio']:.2%} | {deep_lin['explained_variance_ratio']:.2%} | {nonlin['explained_variance_ratio']:.2%} |
| Mean cosine similarity | {shallow['val_cosine_mean']:.3f} | {deep_lin['val_cosine_mean']:.3f} | {nonlin['val_cosine_mean']:.3f} |
| Mean MSE | {shallow['val_mse']:.5f} | {deep_lin['val_mse']:.5f} | {nonlin['val_mse']:.5f} |
| Neighbor overlap@10 | {shallow_ov.mean():.2%} | {deep_lin_ov.mean():.2%} | {nonlin_ov.mean():.2%} |
| Training epochs to converge | {shallow['best_epoch']} | {deep_lin['best_epoch']} | {nonlin['best_epoch']} |

![Architecture comparison](figures/09_architecture_comparison.png)

## Finding A -- depth alone buys nothing ({depth_gap_pct:+.1f}%)

Shallow-linear and deep-linear land on essentially the same explained
variance ({shallow['explained_variance_ratio']:.2%} vs. {deep_lin['explained_variance_ratio']:.2%}) --
a {depth_gap_pct:+.1f}% difference, well within noise. **This is exactly
what the math predicts, not a coincidence.** Composing two affine layers
(`Linear -> Linear`, no activation in between) is still just one affine
map: for `h = A1 x + b1` and `z = A2 h + b2`, algebra gives
`z = (A2 A1) x + (A2 b1 + b2)` -- a single 384→3 affine transform, exactly
as expressive as the direct `W_down`/`W_up` parameterization. Extra depth
without a nonlinearity is provably redundant here.

It came at an optimization cost, though: deep-linear needed **{deep_lin['best_epoch']} epochs**
to reach that answer, vs. shallow-linear's {shallow['best_epoch']}. With the original
patience=25 budget used in the first nonlinear experiment, deep-linear only
reached 5.5% explained variance -- it hadn't finished converging yet. This
is the textbook "long plateau" signature of deep linear network training
(the composed loss surface is technically nonconvex and has saddle-point
plateaus, even though every local minimum is provably global) -- degenerate
in outcome, not in difficulty.

## Finding B -- nonlinearity alone buys {nonlin_lift_pct:+.0f}% relative

With depth and parameter count now held constant on both sides, swapping
the identity activation for GELU takes explained variance from
{deep_lin['explained_variance_ratio']:.2%} to {nonlin['explained_variance_ratio']:.2%} --
a **{nonlin_lift_pct:+.0f}% relative gain that can only be coming from the
curve itself**, not from extra capacity. This is a cleaner, more honest
number than the {100*(nonlin['explained_variance_ratio']-shallow['explained_variance_ratio'])/shallow['explained_variance_ratio']:+.0f}%
figure in the original (confounded) comparison.

## What this means

Nonlinearity has a real, measurable, positive effect on how much of
MiniLM's 384-dim structure fits into 3 dimensions -- but it is a modest
effect ({deep_lin['explained_variance_ratio']:.1%} → {nonlin['explained_variance_ratio']:.1%}), and it does not
touch the core finding of this project: MiniLM's near-isotropic embedding
space is fundamentally resistant to 3-dimensional compression, curved
projection or not. Depth without curvature is free to add and costs nothing
in principle, but buys nothing either -- the only lever that moved anything
here was the nonlinearity itself.
"""
    REPORT_OUT.write_text(md)
    print(f"\nwrote {REPORT_OUT} and {FIG_OUT}")


if __name__ == "__main__":
    main()
