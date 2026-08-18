# How it works

## The model

```python
z     = W_down @ (x - mu)     # 384 -> 3
x_hat = W_up @ z + mu         # 3 -> 384
```

`W_down` is a `(3, 384)` matrix, `W_up` is `(384, 3)`. Neither has a bias
term — `mu`, the training-set mean embedding, plays that role: it's
subtracted before the down-projection and added back after the
up-projection. Both matrices are trained jointly by gradient descent to
minimize `MSE(x, x_hat)` over the training corpus.

## Why this is exactly PCA

There is no activation function anywhere in this pipeline — it's a
composition of two linear maps. For any strictly linear encoder/decoder
pair trained to minimize reconstruction MSE, the global optimum is proven
to be **PCA**: project onto the top-k principal components of the centered
data, then project back. This isn't approximately true, it's exactly true
(a classical result, sometimes stated as "linear autoencoders learn the PCA
subspace").

That gives us a free, extremely strong correctness check: compute the exact
top-3 PCA solution via SVD (`latent_space/metrics.py:pca_baseline`), and
compare its reconstruction MSE against the trained model's MSE on the same
data. If gradient descent worked correctly, the gap should be tiny. In this
project's run it converged to **0.0006%** of the exact PCA MSE — for all
practical purposes, identical. This means the reconstruction quality
reported here isn't a training artifact to be improved with more epochs or
a different learning rate; it's the mathematical ceiling for a linear
384→3→384 map on this data.

## Why centering (`mu`) is not optional

Without subtracting the mean before `W_down`, the model has to spend part
of its 3-dimensional budget just representing "the average embedding"
instead of variation between different words. MiniLM embeddings share a
large common component (this is typical of sentence embedding models), so
skipping centering measurably hurts both the reconstruction numbers and the
visual spread of the 3D cloud — points collapse toward one side instead of
spreading around the origin. Centering is also what makes the PCA
equivalence above exact, since PCA is defined on centered data.

## Why normalizing embeddings to unit length matters

`Embedder.encode()` L2-normalizes every MiniLM output. This makes cosine
similarity between two embeddings equal to their plain dot product, and
keeps every point on the unit hypersphere before projection — which is what
makes "cosine similarity between original and reconstructed vector" a
clean, comparable per-word quality metric across the whole corpus.

## What "explained variance ratio" means here

```
explained_variance_ratio = 1 - ||X - X_hat||_F^2 / ||X - mu||_F^2
```

This is the fraction of total variance in the (centered) embedding matrix
that the 3D reconstruction recovers. At k=3 this project measures **~6.3%**
on held-out words — a hard ceiling set by how MiniLM's embedding space is
shaped, not by training quality. See
[`analysis/figures/02_variance_spectrum.png`](../analysis/figures/02_variance_spectrum.png)
for the full per-component breakdown: even the top 20 components only
recover ~25%. MiniLM's contrastive training objective tends to spread
variance broadly across dimensions (near-isotropy), which is good for
retrieval quality but is precisely what makes low-dimensional linear
compression hard.

## Why reconstruction cosine similarity looks better than explained variance

Mean cosine similarity between original and reconstructed vectors is
**0.517** — much higher-looking than 6.3% explained variance. This isn't a
contradiction: cosine similarity is dominated by the shared mean direction
that even a crude reconstruction gets right (both vectors point roughly the
same way on the unit sphere), while explained variance measures how much of
the *fine-grained differences between words* survive. The neighbor-overlap
figure and the live app's neighbor-comparison panel are better instruments
for seeing what's actually lost — see
[`05-interpreting.md`](05-interpreting.md).
