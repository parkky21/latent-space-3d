# Linear vs. nonlinear autoencoder

Both models compress the same 384-dim MiniLM embeddings to 3 dimensions and
back, trained on the identical 7,787/865 train/val split. The linear model
(`W_down`/`W_up`, no activation) is what the rest of this project uses; this
is a side-experiment asking whether adding a hidden layer and a GELU
nonlinearity buys back any of the variance a linear map has to leave behind.

## Nonlinear architecture

`384 -> 128 -> 3 -> 128 -> 384, GELU, weight_decay=0.0`

## Results

| Metric | Linear | Nonlinear | Change |
|---|---|---|---|
| Explained variance (k=3) | 6.26% | 8.55% | +37% relative |
| Mean cosine similarity | 0.517 | 0.533 | +0.017 |
| Mean MSE | 0.00191 | 0.00186 | -0.00005 |
| Neighbor overlap@10 | 1.56% | 3.25% | +1.7 pts |

![Linear vs nonlinear](figures/09_linear_vs_nonlinear.png)

## What we found

**Nonlinear wins on every metric here**, but the more interesting
finding is *how fragile that win was to get*. The first nonlinear run --
otherwise identical, just with a small `weight_decay=1e-4` L2 penalty on the
Adam optimizer -- **collapsed completely**: the encoder learned to output
essentially the same point for every one of the 8,652 words (latent std
~1e-15, i.e. floating-point noise), and the decoder just learned to emit the
training-set mean. That collapsed model's explained variance was **-0.03%**
-- worse than doing nothing.

Removing the weight decay fixed it, and the model then genuinely
outperforms the linear baseline: +37% relative gain in explained
variance, from 6.3% to 8.5%.

This mirrors [Finding 1 in the main README](../README.md#finding-1--training-worked-provably-not-just-apparently):
the linear model's loss surface is convex, so gradient descent is
*guaranteed* to reach the global optimum (we verified this against exact
PCA/SVD). The nonlinear model's loss surface has no such guarantee -- it can
collapse into a bad local minimum that looks like ordinary convergence (the
loss curve is smooth, train and val track together, nothing looks broken)
unless you know to check the latent variance directly. **A model converging
smoothly is not proof it converged well.**

The nonlinear model's edge is real but modest: 8.5% of
384-dim variance still fits in 3 dimensions, up from 6.3%. The
fundamental finding of this project -- that MiniLM's near-isotropic
embedding space resists 3-dimensional compression -- holds for both
architectures. A GELU hidden layer buys back some of what curvature can
capture, but nowhere close to closing the gap to something resembling
lossless compression.
