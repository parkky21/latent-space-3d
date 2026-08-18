# Interpreting the analysis figures

`uv run analyze.py` writes 8 figures to `analysis/figures/`. This is what
each one shows, what a healthy version looks like, and what this project's
actual run produced.

## 01_loss_curve.png

Train and validation MSE per epoch, with the exact-PCA MSE as a dashed
reference line and the restored best epoch marked with a red dot.

**Healthy:** both curves decrease smoothly and flatten onto the PCA
reference line; the red dot sits at the lowest point of the val curve.
**Broken:** curves that don't converge to the PCA line (optimizer issue),
or a red dot that isn't at the visible minimum (early-stopping bug).
**This run:** stopped at epoch 146, restored epoch 121, landed within
0.0006% of the PCA line — converged correctly.

## 02_variance_spectrum.png

Bars: per-component variance. Red line: cumulative variance. k=3 marked.

**This run:** k=3 recovers 6.6% of *training-set* variance (the headline
"explained variance" number, 6.3%, is the same quantity measured on
held-out validation words — expect it close to but not identical to the
training figure). Even k=20 only reaches ~25%, confirming the spectrum is
close to flat (isotropic) rather than dominated by a few directions — this
is the direct visual explanation for why 3 dimensions is such a severe
bottleneck here.

## 03_cosine_histogram.png

Distribution of per-word cosine(x, x̂) across all 8,652 words.

**Healthy shape:** roughly bell-shaped, mean and median close together (no
long broken tail at 0). **This run:** mean 0.519, median 0.523, spread
roughly 0.3–0.7 — no words catastrophically fail (near 0 or negative
cosine), consistent with every word's reconstruction being dominated by the
same shared mean direction.

## 04_cefr_breakdown.png

Box plot of reconstruction cosine grouped by CEFR level.

**This run:** a clear monotonic trend — A1 words reconstruct best (mean
cosine 0.549), C2 words worst (mean cosine 0.489). A plausible read: common
words are closer to the corpus centroid (which the model is best at
representing), while rarer/more specific words sit further out.

## 05_cloud_planes.png / 06_cloud_3d.png

Static mirrors of the interactive app's views: the three X-Y/X-Z/Y-Z plane
projections and three camera angles of the full 3D scatter, colored by
CEFR level.

**Healthy:** a roughly spherical, filled cloud with no visible axis
collapse (a flat pancake along one axis would mean centering or training
went wrong). **This run:** roughly spherical in all three projections —
no collapse. CEFR colors are visibly mixed throughout rather than cleanly
separated, which matches the low explained-variance number: there isn't
enough room in 3 dimensions for level-based structure to dominate.

## 07_distance_distortion.png

Hexbin of 384-dim cosine similarity (x-axis) vs. 3-dim euclidean distance
(y-axis) over ~200k sampled word pairs.

**Healthy-for-a-lossy-compression:** a visible downward trend (higher
384-dim similarity tends toward lower 3D distance), but with a wide spread
rather than a tight line — a tight diagonal would imply near-perfect
compression, which a 3-dim bottleneck cannot achieve. **This run:** shows
exactly that — a loose negative trend with substantial scatter, the
expected signature of "some global structure survives, most fine detail
doesn't."

## 08_neighbor_overlap.png

For ~800 sampled words: what fraction of a word's 10 nearest neighbors in
384-dim space are still among its 10 nearest neighbors in 3-dim space
(`overlap@10`, 0 = no shared neighbors, 1 = identical top-10).

**This run:** mean overlap@10 = **0.016** — essentially none of a word's
true nearest neighbors survive as 3D nearest neighbors for a typical word.
This is the sharpest number in the whole analysis and the one the
interactive app's neighbor-comparison panel is built to demonstrate
directly: type any word and compare its two neighbor lists.

## 09_linear_vs_nonlinear.png (from `compare_nonlinear.py`, not `analyze.py`)

A separate side-experiment, not part of the core 8: does swapping the
strictly linear `W_down`/`W_up` for a small MLP with a GELU nonlinearity
recover any more variance? Four paired bars (explained variance, cosine,
MSE, neighbor overlap@10), linear vs. nonlinear, same train/val split.

**This run:** nonlinear wins on every metric (8.5% vs 6.3% explained
variance), but only after a first attempt that used standard weight decay
collapsed the model entirely — see
[`analysis/nonlinear_comparison.md`](../analysis/nonlinear_comparison.md)
for the full story, including how the collapse was caught (it looked like
ordinary convergence on the loss curve alone).

## The one-sentence summary

Every figure points at the same conclusion from a different angle: training
converged correctly (fig 1), the bottleneck is real and severe because
MiniLM's space is nearly isotropic (fig 2), no word reconstructs perfectly
but none catastrophically fail either (fig 3, 4), the cloud itself looks
healthy with no collapse (fig 5, 6), and pairwise/neighbor structure is
mostly destroyed by the squeeze (fig 7, 8). None of this is a bug to fix —
it's what a linear 384→3→384 compression of a near-isotropic embedding
space actually costs, reported honestly.
