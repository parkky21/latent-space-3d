# Analysis report — MiniLM 384D → 3D linear autoencoder

## Headline numbers

- **Explained variance at k=3: 6.3%.** Three dimensions capture only
  6.3% of the variance in MiniLM's 384-dim embedding space. This is a
  hard mathematical ceiling, not a training shortfall: a linear
  encoder/decoder pair's best possible solution is exactly PCA, and the
  trained matrices land within 0.001% of the exact PCA MSE — training
  converged to the optimum.
- **Mean reconstruction cosine similarity: 0.517** on held-out words.
  Cosine looks more forgiving than the variance number because MiniLM
  embeddings share a large common component that even a crude reconstruction
  partially matches.
- Even generously extending to k=20 dimensions only recovers
  **24.9%** of variance — MiniLM's embedding space is close to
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
