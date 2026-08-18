# Shallow-linear vs. deep-linear vs. nonlinear

The [main nonlinear experiment](../README.md#finding-7--going-nonlinear-helps-a-little-and-breaks-in-two-instructive-ways)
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
| Explained variance (k=3) | 6.26% | 6.22% | 8.63% |
| Mean cosine similarity | 0.517 | 0.516 | 0.534 |
| Mean MSE | 0.00191 | 0.00191 | 0.00186 |
| Neighbor overlap@10 | 1.56% | 1.66% | 3.45% |
| Training epochs to converge | 121 | 515 | 341 |

![Architecture comparison](figures/09_architecture_comparison.png)

## Finding A -- depth alone buys nothing (-0.6%)

Shallow-linear and deep-linear land on essentially the same explained
variance (6.26% vs. 6.22%) --
a -0.6% difference, well within noise. **This is exactly
what the math predicts, not a coincidence.** Composing two affine layers
(`Linear -> Linear`, no activation in between) is still just one affine
map: for `h = A1 x + b1` and `z = A2 h + b2`, algebra gives
`z = (A2 A1) x + (A2 b1 + b2)` -- a single 384→3 affine transform, exactly
as expressive as the direct `W_down`/`W_up` parameterization. Extra depth
without a nonlinearity is provably redundant here.

It came at an optimization cost, though: deep-linear needed **515 epochs**
to reach that answer, vs. shallow-linear's 121. With the original
patience=25 budget used in the first nonlinear experiment, deep-linear only
reached 5.5% explained variance -- it hadn't finished converging yet. This
is the textbook "long plateau" signature of deep linear network training
(the composed loss surface is technically nonconvex and has saddle-point
plateaus, even though every local minimum is provably global) -- degenerate
in outcome, not in difficulty.

## Finding B -- nonlinearity alone buys +39% relative

With depth and parameter count now held constant on both sides, swapping
the identity activation for GELU takes explained variance from
6.22% to 8.63% --
a **+39% relative gain that can only be coming from the
curve itself**, not from extra capacity. This is a cleaner, more honest
number than the +38%
figure in the original (confounded) comparison.

## What this means

Nonlinearity has a real, measurable, positive effect on how much of
MiniLM's 384-dim structure fits into 3 dimensions -- but it is a modest
effect (6.2% → 8.6%), and it does not
touch the core finding of this project: MiniLM's near-isotropic embedding
space is fundamentally resistant to 3-dimensional compression, curved
projection or not. Depth without curvature is free to add and costs nothing
in principle, but buys nothing either -- the only lever that moved anything
here was the nonlinearity itself.
