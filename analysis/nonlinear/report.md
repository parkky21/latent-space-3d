# Analysis report — MiniLM 384D → 3D nonlinear autoencoder

## Headline numbers

- **Architecture: `384 -> 128 -> 3 -> 128 -> 384, GELU, weight_decay=0.0`.**
- **Explained variance at k=3: 8.6%.** Adding a GELU nonlinearity lets
  the encoder bend, recovering more than the linear model's ~6.3% — but the
  3-dim bottleneck still dominates by a wide margin.
- Unlike the linear model, there is **no closed-form optimum** to verify
  against here: this loss surface is nonconvex, so a smooth-looking training
  curve is not proof of a good solution. (An earlier run of this same
  architecture collapsed silently under weight decay — see
  [`../architecture_comparison.md`](../architecture_comparison.md).)
- **Mean reconstruction cosine similarity: 0.534** on held-out words.
  Cosine looks more forgiving than the variance number because MiniLM
  embeddings share a large common component that even a crude reconstruction
  partially matches.
- The PCA variance spectrum is a property of the *data*, not of any
  model, so it is reported once in the linear run
  ([`../spectrum.csv`](../spectrum.csv),
  [`../figures/02_variance_spectrum.png`](../figures/02_variance_spectrum.png))
  rather than duplicated here.

## Figures

![Loss curve](figures/01_loss_curve.png)

**01 — Loss curve.** Training and validation MSE per epoch, with the
restored best epoch marked. There is no PCA reference line here: this
model is nonconvex and has no closed-form optimum to plot against.
A smooth curve confirms training was *stable*, not that it found the
best available solution — the two are easy to confuse.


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
