# latent-space

**A hands-on study of what happens when you crush 384-dimensional AI word
embeddings down to just 3 dimensions — and an interactive 3D app to see it
happen.**

This README is written to be read start-to-finish by someone who has never
touched embeddings before. Every technical term is explained the first time
it appears. It doubles as the project's findings report.

---

## Table of contents

1. [The 60-second version](#the-60-second-version)
2. [Part 1 — The concepts, explained simply](#part-1--the-concepts-explained-simply)
3. [Part 2 — What we actually built](#part-2--what-we-actually-built)
4. [Part 3 — Our findings (the report)](#part-3--our-findings-the-report)
5. [Part 4 — What this teaches you](#part-4--what-this-teaches-you)
6. [Part 5 — Run it yourself](#part-5--run-it-yourself)
7. [Where everything lives](#where-everything-lives)

---

## The 60-second version

We took an AI model that turns words into **384 numbers each**. We trained
two matrices to squeeze those 384 numbers down to **3 numbers**, and then
expand them back to 384 again. Then we measured how much survived the trip.

**The short answer: not much — and that turned out to be the interesting part.**

| What we measured | Result | Plain meaning |
|---|---|---|
| Information kept in 3 dimensions | **6.3%** | ~94% of what makes words different is destroyed |
| Reconstruction similarity | **0.517** | Rebuilt vectors point *vaguely* the right way, no more |
| Did training work correctly? | **Yes — 0.0006% from perfect** | We proved it mathematically, not by guessing |
| Word's true neighbors that survive | **1.6%** | "king" ends up next to "splash" and "bean" |

The key insight: **this is not a bug or a training failure.** We proved the
model found the mathematically best possible answer. 3 dimensions simply
cannot hold 384 dimensions worth of meaning. The project reports this
honestly instead of hiding it, and the interactive app is built to let you
*see* the loss rather than just read about it.

---

## Part 1 — The concepts, explained simply

### What is an "embedding"?

Computers can't read words — they only do math. So AI models convert each
word into a **list of numbers** that captures its meaning. That list is
called an **embedding** (or a **vector**).

The model we use, `all-MiniLM-L6-v2`, turns any word into **384 numbers**:

```
"king"   →  [0.021, -0.043, 0.118, ... ]   (384 numbers)
"queen"  →  [0.019, -0.038, 0.121, ... ]   (384 numbers)
"banana" →  [-0.72,  0.201, 0.004, ... ]   (384 numbers)
```

The magic is that **similar meanings get similar numbers**. "king" and
"queen" end up with number-lists that look alike; "banana" looks completely
different. This is what powers semantic search, recommendations, and RAG
systems.

### What is a "dimension"?

Each of those 384 numbers is one **dimension** — one independent axis of
measurement.

You already understand 3 dimensions: a point in your room needs 3 numbers
(left-right, forward-back, up-down). A word embedding needs **384** numbers.
Nobody can picture 384-dimensional space, which is exactly the problem this
project attacks.

### What is an "autoencoder"?

An **autoencoder** is a model trained to do something that sounds pointless:
**reproduce its own input.** You feed it something, it has to output the same
thing.

The trick is that you force it through a narrow gap in the middle — a
**bottleneck**. To succeed, it must learn to compress the input into that
tiny space and then rebuild it. What it keeps and what it discards tells you
what actually mattered.

```
384 numbers  →  [SQUEEZE]  →  3 numbers  →  [EXPAND]  →  384 numbers
   input        W_down       bottleneck      W_up        reconstruction
                                                              ↑
                                          how close is this to the input?
```

### The two matrices

A **matrix** is just a grid of numbers that transforms one list of numbers
into another list of a different length. Our entire model is two of them:

- **`W_down`** — a 3×384 grid. Takes 384 numbers in, gives 3 numbers out.
  **This is the compressor.**
- **`W_up`** — a 384×3 grid. Takes 3 numbers in, gives 384 numbers out.
  **This is the decompressor.**

The whole model, written out:

```
z     = W_down · (x − mu)     # squeeze:  384 → 3
x_hat = W_up · z + mu         # expand:   3 → 384
```

- `x` is the original embedding (384 numbers)
- `z` is the compressed version (3 numbers) — **this is what we plot in 3D**
- `x_hat` ("x-hat") is the rebuilt embedding (384 numbers)
- `mu` ("mew") is the **average** embedding across all training words

### Why subtract `mu` (the average)? — "centering"

All MiniLM embeddings share a big common component — they all point roughly
the same general direction. If we didn't subtract that shared average first,
the model would waste one of its precious 3 dimensions just describing
"the average word," leaving only 2 for actual differences.

**Centering** means subtracting the average first, so the model spends all 3
dimensions on what makes words *different*. We add `mu` back during
expansion. This is not optional — skipping it measurably hurts results.

### What does "linear" mean, and why does it matter so much?

**Linear** means the model does only multiplication and addition — no
curves, no bends, no "if this then that." Just two flat matrix
transformations stacked together.

This constraint has a remarkable consequence, and it's the intellectual
heart of this project:

> **A linear autoencoder's best possible answer is exactly PCA.**

**PCA** (Principal Component Analysis) is a classic 100-year-old statistics
technique for finding the few most important directions in data. It has an
exact mathematical solution you can compute directly — no training, no
guessing.

This is proven mathematics, not an approximation. Which gives us something
most machine learning projects never get: **a way to verify our training is
provably correct.** We compute the exact PCA answer, then check whether
training landed on it. (Spoiler: it did — see Finding 1.)

### The three ways we measure success

| Metric | What it asks | Range | How to read it |
|---|---|---|---|
| **MSE** (Mean Squared Error) | On average, how far off is each of the 384 rebuilt numbers? | 0 = perfect | Smaller is better |
| **Cosine similarity** | Does the rebuilt vector *point* in the same direction as the original? | −1 to 1 | 1.0 = identical direction |
| **Explained variance** | What fraction of the real differences between words did we keep? | 0% to 100% | **The honest headline number** |

**Explained variance is the one that matters most.** MSE and cosine can both
look flattering while the compression is actually destroying the information
you care about. Explained variance can't be fooled that way.

---

## Part 2 — What we actually built

### The training data

We used a **CEFR wordlist** — CEFR is the international standard for English
difficulty levels, from **A1** (absolute beginner: "cat", "run") through
**C2** (near-native: "inexorably", "tranquilize").

| Stage | Count | What happened |
|---|---|---|
| Raw file | 9,935 rows | The original wordlist |
| After cleaning | **8,652 words** | Removed duplicates, kept only the first spelling variant |
| Training set | 7,787 words (90%) | What the matrices learned from |
| Validation set | 865 words (10%) | Held back — **all reported numbers come from these unseen words** |

Holding back a validation set matters: measuring on words the model trained
on would flatter it. Every headline number here is from words it had never
seen.

The CEFR difficulty level also gives us a free bonus — we can color the
visualization by it and check whether easy words behave differently from
hard ones (they do — see Finding 6).

### The pipeline

```
CEFR wordlist          →  clean & dedupe        →  data/corpus_clean.csv
     ↓
all-MiniLM-L6-v2       →  8,652 × 384 numbers   →  data/embeddings.npz
     ↓
train W_down & W_up    →  early stopping        →  artifacts/model.npz
     ↓
measure everything     →  8 charts + 4 tables   →  analysis/
     ↓
FastAPI + Three.js     →  interactive 3D app    →  localhost:8000
```

### How training worked

- **Optimizer:** Adam, learning rate 0.001, batches of 256 words
- **Loss function:** MSE — the model is rewarded purely for rebuilding accurately
- **Early stopping:** After each pass through the data (an **epoch**), we
  check performance on the held-out validation words. If it hasn't improved
  for 25 epochs straight, stop.
- **Best-weight restore:** We keep a snapshot of the single best-performing
  version and save *that* — not whatever the last epoch happened to produce.

Training stopped at epoch 146 and restored the best version from **epoch 121**.

---

## Part 3 — Our findings (the report)

### Finding 1 — Training worked provably, not just apparently ✅

We computed the exact PCA solution using SVD (a direct matrix calculation)
and compared it to what gradient descent learned:

| | Error (MSE) |
|---|---|
| What training achieved | 0.00190024 |
| Mathematically perfect answer | 0.00190021 |
| **Gap** | **0.0006%** |

**Why this matters:** every disappointing number that follows is now
credible. We cannot be accused of under-training, bad hyperparameters, or a
buggy optimizer. The model found essentially the best answer that exists for
this architecture. **Everything below is a genuine property of the data, not
a flaw in our process.**

![Loss curve](analysis/figures/01_loss_curve.png)

*The training curve flattens exactly onto the dashed PCA reference line. The
red dot marks the restored best epoch.*

### Finding 2 — 3 dimensions keeps only 6.3% of the information ⚠️

This is the headline result.

| Dimensions kept | Information retained |
|---|---|
| 1 | 2.7% |
| 2 | 4.8% |
| **3 (our model)** | **6.6%** |
| 5 | 9.5% |
| 10 | 15.6% |
| 20 | 24.9% |

*(Training-set figures; on unseen validation words k=3 measures 6.3%.)*

Going from 384 dimensions to 3 throws away roughly **94% of what
distinguishes one word from another.**

### Finding 3 — Why it's so bad: the embedding space is "isotropic" 🔍

Here's the genuinely interesting discovery. Look at that table again — the
gains are remarkably *flat*. Dimension 1 gives 2.7%, dimension 2 gives 2.0%,
dimension 3 gives 1.8%... and they keep trickling in slowly all the way out.

Compare two shapes of data:

- **Concentrated data** (what PCA loves): imagine a cloud of points shaped
  like a flat pancake. Two dimensions capture nearly everything, because the
  data barely varies in the third direction. PCA would score 95%+.
- **Isotropic data** (what we have): imagine a fuzzy ball, equally spread in
  every direction. **No small set of directions is special**, so no
  compression can win big.

MiniLM's embedding space is close to the fuzzy ball. This is a *direct
consequence of how it was trained* — contrastive learning deliberately
spreads word meanings evenly across all available dimensions to pack in as
much distinguishing information as possible.

**So the model's greatest strength for search quality is exactly what makes
it resist visualization.** That trade-off is real and unavoidable.

![Variance spectrum](analysis/figures/02_variance_spectrum.png)

*A "good" PCA target would show a steep cliff in these bars. Ours is nearly
flat — the signature of isotropy.*

### Finding 4 — Cosine similarity flatters the result 🎭

Average reconstruction cosine similarity is **0.517**, which sounds like
"about half right." It isn't.

Remember `mu`, the average embedding? Because every word shares that common
component, even a *terrible* reconstruction points roughly the right way in
384-dimensional space. Cosine similarity mostly rewards getting that shared
direction right — which is the easy part.

**The lesson:** cosine similarity is a comfortable metric that can hide real
failure. Explained variance (6.3%) is the honest one. When you see an
impressive-sounding cosine score in someone's report, ask what the explained
variance was.

Individual words ranged from **0.14** (`calorific`) to **0.71**
(`effectively`) — no word reconstructs well, and none catastrophically fails
either.

![Cosine histogram](analysis/figures/03_cosine_histogram.png)

### Finding 5 — Word neighborhoods are almost completely destroyed 💥

This is the most concrete, visceral finding — and the one the app is built
around.

For each word we asked: *of your 10 nearest neighbors in the real 384-dim
space, how many are still your 10 nearest neighbors in 3D?*

| | Result |
|---|---|
| Average neighbors surviving | **1.6%** |
| Words that kept **zero** neighbors | **688 of 800** (86%) |
| What pure random chance would give | 0.12% |

We're only **13× better than randomly scrambling the words.** Technically
above chance, practically meaningless.

Here's what that looks like for a real word:

```
"king"

  True neighbors (384 dims):   kingdom, queen, royal, royalty, prince   ✅
  After the squeeze (3 dims):  splash, boss, bean, grandson, rumble     ❌
```

**Take this away:** if you see a 2D or 3D scatter plot of embeddings, points
sitting near each other does **not** reliably mean the words are related.
This plot is a shadow, not a map.

![Neighbor overlap](analysis/figures/08_neighbor_overlap.png)

### Finding 6 — Easier words reconstruct better 📚

| CEFR level | Difficulty | Reconstruction cosine |
|---|---|---|
| A1 | beginner | **0.549** ← best |
| A2 | elementary | 0.531 |
| B1 | intermediate | 0.513 |
| B2 | upper-int. | 0.510 |
| C1 | advanced | 0.512 |
| C2 | proficient | **0.489** ← worst |

A clean downward trend. The likely reason: common everyday words sit closer
to the centre of the embedding cloud (near `mu`, which the model represents
well), while rare, specific words sit further out in their own corners —
precisely the fine detail that 3 dimensions cannot afford to keep.

![CEFR breakdown](analysis/figures/04_cefr_breakdown.png)

### The cloud itself is healthy

Worth confirming the negative results aren't caused by something broken:

![Plane projections](analysis/figures/05_cloud_planes.png)

The cloud is roughly spherical in all three projections, well-spread, and
centered on the origin — exactly as it should be. No axis collapse, no
degenerate clustering. **The compression is working correctly; it just
cannot do very much.**

### Finding 7 — Going nonlinear helps a little, and breaks in two instructive ways ⚗️

Everything above uses a strictly **linear** model on purpose — no curves, no
"if this then that" — because linearity is what let us *prove* training
found the best possible answer (Finding 1). The natural next question: does
adding a nonlinearity — a curve the model can bend — buy back any of the
94% we're throwing away?

We built a second model with a hidden layer and a **GELU** activation (a
smooth curve) on each side — `384 → 128 → 3 → 128 → 384`, four matrices
instead of two — trained on the *exact same* 7,787/865 word split.

**First break: total collapse.** With a small, standard weight-decay
setting (a common regularization technique that nudges weights toward
zero), the model learned to output almost the *same point for every one of
the 8,652 words* — its latent coordinates had a standard deviation of
0.00000000000000009, i.e. numerical noise. It had quietly given up on using
its 3 dimensions at all, just outputting the average embedding regardless
of input. The loss curve looked completely normal — smooth, no red flags —
the whole time. Removing that setting fixed it.

**Second break: an unfair comparison.** With collapse fixed, the nonlinear
model beat the linear one — but that comparison was confounded. The
nonlinear model has **4 matrices** (384→128, 128→3, 3→128, 128→384); the
linear one has only **2** (384→3, 3→384). Any improvement could have come
from the extra parameters and the deeper path, not from the curve itself.

**The fix: a deep-*linear* control.** We built a third model — same
`384 → 128 → 3 → 128 → 384` shape, same 4 matrices, same parameter count as
the nonlinear model, but with the GELU replaced by *nothing*. This isolates
the one variable that actually matters:

| Metric | Shallow-linear (2 matrices) | Deep-linear (4 matrices, no curve) | Nonlinear (4 matrices, GELU) |
|---|---|---|---|
| Explained variance (k=3) | 6.3% | 6.2% | **8.6%** |
| Mean cosine similarity | 0.517 | 0.516 | 0.534 |
| Neighbor overlap@10 | 1.6% | 1.7% | 3.5% |

![Architecture comparison](analysis/figures/09_architecture_comparison.png)

**Shallow-linear and deep-linear land on essentially the same number.**
That's not a coincidence — it's a proof, worked out in
[`analysis/architecture_comparison.md`](analysis/architecture_comparison.md):
composing two layers with no activation between them is *still just one
affine transformation*, no matter how wide the hidden layer is. Depth
without a nonlinearity is mathematically redundant here, and the numbers
confirm it. (It did need ~7× more training epochs to get there than the
2-matrix version — composing matrices makes the loss surface technically
nonconvex, with long flat plateaus, even though it has no bad local minima.
More on this in the full writeup.)

**With depth and parameter count now held constant, the GELU curve alone is
worth +39% relative explained variance** (6.2% → 8.6%) — a real, clean,
unconfounded result.

**Why this matters more than the number itself:** the linear model's loss
surface is *convex* — a single smooth bowl — so gradient descent is
mathematically guaranteed to reach the bottom, and we proved it did
(Finding 1). Neither nonlinear variant has that guarantee. One of them
collapsed into a degenerate solution that looked like ordinary convergence
from the loss curve alone — caught only by checking the latent variance
directly. **A model converging smoothly is not proof it converged well, and
a model beating a baseline is not proof of *why* it won** — you have to
control for every variable you didn't mean to change. Full writeup with all
three architectures: [`analysis/architecture_comparison.md`](analysis/architecture_comparison.md).

---

## Part 4 — What this teaches you

**1. Dimensionality reduction is lossy, and often far lossier than it looks.**
Every 2D/3D embedding plot you've ever seen — t-SNE, UMAP, PCA — is throwing
away most of the information. Those tools use non-linear tricks to preserve
*local* structure better than we do here, but the fundamental loss is the
same. Treat such plots as suggestive, never as evidence.

**2. Pick the metric that can embarrass you.** Cosine similarity said 0.517.
Explained variance said 6.3%. Both are correct; only one is informative. A
metric that makes everything look fine is not doing its job.

**3. Verify your training against a known-correct answer when you can.**
The linear-autoencoder-equals-PCA identity let us *prove* our training
converged. Most deep learning offers no such check — when your architecture
does, use it. It converts "the loss went down, seems fine" into certainty.

**4. Understand what your model's design implies.** MiniLM's isotropy isn't
an accident or a defect; it's the intended result of contrastive training
and the reason it performs well at retrieval. Knowing *why* your data looks
the way it does turns a confusing result into an explained one.

**5. Report the disappointing number.** It would have been easy to headline
"0.517 cosine similarity!" and move on. The honest framing — 6.3% variance,
1.6% neighbor survival — is more useful to everyone, including future-you.

---

## Part 5 — Run it yourself

**Requirements:** Python 3.12 (managed automatically by `uv`), and internet
access for the first run only.

```bash
uv sync
```

```bash
uv run scripts/fetch_vendor.py
```

```bash
uv run train.py
```

```bash
uv run analyze.py
```

```bash
uv run uvicorn server.app:app --port 8000
```

Then open **http://localhost:8000**.

The first `train.py` run downloads the MiniLM model (~90 MB) from Hugging
Face; everything afterwards runs fully offline. All scripts are safe to
re-run — embeddings are cached and training is seeded for reproducibility.

### Using the app

- **Type words** (comma-separated) and press Enter. Each becomes a colored
  arrow drawn from the origin to its position in the 3D latent space —
  because that's literally what the compressed word *is*: a 3-number vector.
- **Drag to orbit**, scroll to zoom, double-click to reset the camera.
- **Click a word** to open the neighbor comparison — its true 384-dim
  neighbors beside its 3-dim neighbors. This is Finding 5, live.
- **Toggle "Corpus cloud"** to show all 8,652 training words, colored by
  CEFR difficulty (dim blue = beginner → bright blue = advanced).
- The three **plane projections** (x·y, x·z, y·z) on the right show the same
  data from each axis pair.

Try `king, queen, prince, banana, happiness` and then click each one.

---

## Where everything lives

```
data/          every stage of the data, as readable CSVs
  cefr_words_raw.csv    the original wordlist
  corpus_clean.csv      after cleaning — 8,652 words
  split.csv             which words were train vs validation
  training_log.csv      per-epoch loss history
  cloud.csv             every word + its 3D coords + reconstruction quality

artifacts/     model.npz (the trained W_down & W_up) + metrics.json

analysis/      report.md, 4 data tables, and 8 charts in figures/

latent_space/  the library — corpus.py, embedder.py, model.py, metrics.py, plots.py
train.py       runs the whole training pipeline
analyze.py     regenerates every chart and table
server/app.py  the web API
web/           the interactive frontend (no build step)
```

### Deeper documentation

| Document | Covers |
|---|---|
| [`docs/01-how-it-works.md`](docs/01-how-it-works.md) | The mathematics in full — the PCA proof, why centering is required |
| [`docs/02-data-pipeline.md`](docs/02-data-pipeline.md) | Every data file, its columns, and how to regenerate it |
| [`docs/03-api.md`](docs/03-api.md) | API endpoints with copy-paste `curl` examples |
| [`docs/04-frontend.md`](docs/04-frontend.md) | How the visualization is built and how to extend it |
| [`docs/05-interpreting.md`](docs/05-interpreting.md) | How to read each of the 8 charts, and what a broken one looks like |
| [`analysis/report.md`](analysis/report.md) | The auto-generated results report |
| [`analysis/architecture_comparison.md`](analysis/architecture_comparison.md) | Side-experiment: shallow-linear vs. deep-linear vs. nonlinear, isolating what nonlinearity alone is worth |

### Glossary

| Term | Meaning |
|---|---|
| **Embedding / vector** | A list of numbers representing a word's meaning |
| **Dimension** | One number in that list; one axis of measurement |
| **384-dim** | MiniLM's output size — each word gets 384 numbers |
| **Autoencoder** | A model trained to reproduce its input through a bottleneck |
| **Bottleneck** | The narrow middle layer — 3 numbers, in our case |
| **Matrix** | A grid of numbers that transforms one vector into another |
| **`W_down` / `W_up`** | Our compressor (384→3) and decompressor (3→384) |
| **Linear** | Only multiplication and addition — no curves or conditionals |
| **PCA** | Principal Component Analysis; the classic method our model provably matches |
| **SVD** | The matrix calculation that produces the exact PCA answer |
| **`mu` (mean) / centering** | The average embedding, subtracted before compressing |
| **MSE** | Mean Squared Error — average squared difference; lower is better |
| **Cosine similarity** | Whether two vectors point the same direction; 1.0 = identical |
| **Explained variance** | Fraction of real word-to-word differences retained |
| **Isotropic** | Spread evenly in all directions — a fuzzy ball, not a pancake |
| **Epoch** | One complete pass through the training data |
| **Early stopping** | Halting training when held-out performance stops improving |
| **Validation set** | Data held back from training, used for honest measurement |
| **CEFR** | International English difficulty scale, A1 (easiest) to C2 (hardest) |
| **Nonlinear / GELU** | A model that can bend, not just scale — GELU is the specific smooth curve (activation function) we used |
| **Weight decay** | A training setting that nudges weights toward zero to prevent overfitting; too much of it collapsed our nonlinear model (Finding 7) |
| **Confound** | An uncontrolled variable that could explain a result instead of (or alongside) the one you meant to test — depth vs. nonlinearity in Finding 7 |
| **Control (experiment)** | A comparison version that changes only the one variable you care about, holding everything else fixed — the deep-linear model in Finding 7 |
| **Collapse** | When a model gives up on using its bottleneck and outputs nearly the same thing regardless of input |
| **Convex loss surface** | A loss shaped like a single smooth bowl, with one guaranteed-reachable bottom — true for our linear model, not for the nonlinear one |
