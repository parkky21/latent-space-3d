# latent-space

**We squeezed 384-dimensional AI word embeddings down to 3 dimensions, and
measured exactly how much meaning survived.**

Short answer: **about 6%.** Here is the whole project in one picture —
each bar is how much of a word's meaning fits in 3 numbers:

```
Information kept when squeezing 384 dimensions → 3

Linear model      ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   6.3%
Nonlinear model   ███░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   8.6%
                  └──────────────────────────────┘
                   what a perfect compression would be = 100%
```

Everything below explains what that means, how we proved it, and how to
poke at it yourself in a live 3D app.

---

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [What we built](#what-we-built)
3. [The findings](#the-findings)
4. [Run it yourself](#run-it-yourself)
5. [Concepts, explained simply](#concepts-explained-simply)
6. [Where everything lives](#where-everything-lives)
7. [Glossary](#glossary)

---

## Results at a glance

Three models, all trained on the same 8,652 words and the same
train/validation split:

| | Linear | Deep-linear *(control)* | Nonlinear |
|---|---|---|---|
| Shape | `384→3→384` | `384→128→3→128→384` | `384→128→3→128→384` |
| Matrices | 2 | 4 | 4 |
| Activation | none | none | **GELU** |
| **Information kept** | 6.3% | 6.2% | **8.6%** |
| Reconstruction similarity | 0.517 | 0.516 | **0.534** |
| Word neighbors preserved | 1.6% | 1.7% | **3.5%** |
| Provably optimal? | **✅ yes** | ✅ yes (same optimum) | ❌ no guarantee |

![Architecture comparison](analysis/figures/09_architecture_comparison.png)

**The three things worth taking away:**

| | |
|---|---|
| 🔒 **3 dimensions is a hard wall.** | Not a training failure. We *proved* the linear model found the mathematically best answer possible — and it still only kept 6.3%. |
| 🎭 **Nice-looking metrics can lie.** | Reconstruction similarity reads 0.517, which sounds like "half right." Information kept is 6.3%. Same model, same moment. |
| 💥 **Word neighborhoods are destroyed.** | "king" sits next to *kingdom, queen, royal* in 384-D. After the squeeze it sits next to *splash, boss, bean*. |

---

## What we built

```
   "king"
      │
      ▼
┌─────────────────┐
│ all-MiniLM-L6-v2│   an off-the-shelf AI embedding model
└─────────────────┘
      │
      ▼
  384 numbers                    ← the word's "meaning", as a vector
      │
      ▼
┌─────────────────┐
│    ENCODER      │   ← the part we trained
└─────────────────┘
      │
      ▼
   3 numbers                     ← the bottleneck. this is what we plot in 3D
      │
      ▼
┌─────────────────┐
│    DECODER      │   ← the part we trained
└─────────────────┘
      │
      ▼
  384 numbers                    ← rebuilt. how close is it to the original?
```

The two models differ only in what the encoder/decoder are made of:

```
LINEAR       x ──▶ W_down ──▶ z ──▶ W_up ──▶ x̂
                  (384→3)          (3→384)
             two matrices. no curves. provably PCA.


NONLINEAR    x ──▶ W₁ ──▶ GELU ──▶ W₂ ──▶ z ──▶ W₃ ──▶ GELU ──▶ W₄ ──▶ x̂
                (384→128)      (128→3)        (3→128)        (128→384)
             four matrices, with a curve inside each half.
```

**Training data:** 8,652 English words from a CEFR wordlist (A1 = beginner
→ C2 = near-native), 90% train / 10% held out. Every number reported here
comes from the held-out words the models never saw.

---

## The findings

### 1 · Training was provably correct ✅

Because the linear model has no curves, its best possible answer is
*exactly* PCA — a 100-year-old technique with a direct mathematical
solution. So we computed that answer and compared:

```
trained result   0.00190024  ────┐
                                 ├── gap: 0.0006%
perfect answer   0.00190021  ────┘
```

![Loss curve](analysis/figures/01_loss_curve.png)

**Why this matters:** every disappointing number below is now credible. We
can't be accused of under-training or bad settings. The model found the
best answer that exists — and the best answer still isn't good.

### 2 · 3 dimensions keeps only 6.3% 📉

```
dimensions kept →  information recovered

  1   █░░░░░░░░░░░░░░░░░░░░░░░░   2.7%
  2   █░░░░░░░░░░░░░░░░░░░░░░░░   4.8%
  3   ██░░░░░░░░░░░░░░░░░░░░░░░   6.6%   ← our bottleneck
  5   ██░░░░░░░░░░░░░░░░░░░░░░░   9.5%
 10   ████░░░░░░░░░░░░░░░░░░░░░  15.6%
 20   ██████░░░░░░░░░░░░░░░░░░░  24.9%
```

Going 384 → 3 throws away roughly **94%** of what makes one word different
from another.

### 3 · Why it's so bad: the space is a fuzzy ball 🔍

Look at that table again. The gains are *flat* — no dimension is special.

```
  CONCENTRATED data              ISOTROPIC data (what we have)
  (what PCA loves)

      ▁▁▃▅███▅▃▁▁                    ▄▄▄▄▄▄▄▄▄▄▄
   one dominant direction        no dominant direction
   → 2 dims captures ~95%        → 3 dims captures ~6%
```

![Variance spectrum](analysis/figures/02_variance_spectrum.png)

MiniLM's embedding space is close to the fuzzy ball. **This is a direct
consequence of how it was trained** — contrastive learning deliberately
spreads meaning evenly across all 384 dimensions to pack in as much
distinguishing detail as possible. The model's greatest strength for search
quality is exactly what makes it resist visualization.

### 4 · Cosine similarity flatters the result 🎭

```
"how similar is the rebuilt vector?"   cosine 0.517  ← sounds okay
"how much meaning actually survived?"  variance 6.3% ← the truth
```

Every MiniLM word shares a large common component. Even a terrible
reconstruction points roughly the right way, and cosine mostly rewards
getting that shared direction right — the easy part.

![Cosine histogram](analysis/figures/03_cosine_histogram.png)

Best word: `effectively` (0.71). Worst: `calorific` (0.14). No word
reconstructs well; none catastrophically fails.

### 5 · Word neighborhoods are wiped out 💥

For each word: how many of its 10 nearest neighbors in real 384-D space
are still its 10 nearest neighbors in 3-D?

```
"king"

  384-D  →  kingdom · queen · royal · royalty · prince      ✅ makes sense
    3-D  →  splash · boss · bean · grandson · rumble        ❌ nonsense
```

| | Linear | Nonlinear | Random shuffle |
|---|---|---|---|
| Neighbors preserved | 1.6% | 3.5% | 0.12% |
| Words keeping **zero** neighbors | 86% | — | — |

![Neighbor overlap](analysis/figures/08_neighbor_overlap.png)

The linear model is only **13× better than randomly scrambling the words**.
Technically above chance, practically meaningless.

**If you take one thing from this project:** when you see a 2-D or 3-D
scatter plot of embeddings, points sitting near each other does *not*
reliably mean the words are related. It is a shadow, not a map.

### 6 · Common words survive better than rare ones 📚

| CEFR | | Linear | Nonlinear |
|---|---|---|---|
| A1 | beginner | **0.549** | **0.567** |
| A2 | elementary | 0.531 | 0.551 |
| B1 | intermediate | 0.513 | 0.534 |
| B2 | upper-int. | 0.510 | 0.528 |
| C1 | advanced | 0.512 | 0.528 |
| C2 | proficient | **0.489** | **0.495** |

![CEFR breakdown](analysis/figures/04_cefr_breakdown.png)

A clean downward trend in both models. Common words sit near the centre of
the embedding cloud (which the model represents well); rare words sit out
in their own corners — exactly the fine detail 3 dimensions can't afford.

### 7 · Nonlinearity helps — but only once you control for it properly ⚗️

Adding a GELU curve helped. But the first two attempts were both wrong, in
ways worth knowing about:

**Break #1 — silent collapse.** With a standard weight-decay setting, the
model learned to output *almost the same point for every one of the 8,652
words* (latent spread: 0.00000000000000009 — numerical noise). It had given
up on its 3 dimensions entirely and just emitted the average. **The loss
curve looked completely normal the whole time.** Only checking the spread
of the compressed values directly caught it.

**Break #2 — an unfair comparison.** The nonlinear model has 4 matrices;
the linear one has 2. Any gain could have come from the extra capacity, not
the curve.

**The fix — a deep-*linear* control:** same 4 matrices, same parameter
count, GELU replaced by nothing.

```
Shallow-linear (2 matrices)   ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░  6.3%
Deep-linear    (4 matrices)   ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░  6.2%   ← same!
Nonlinear      (4 + GELU)     ███░░░░░░░░░░░░░░░░░░░░░░░░░░░  8.6%   ← +39%
```

Shallow and deep-linear land on the same number — **that's a proof, not a
coincidence**: stacking layers with no activation between them is still
just one flat transformation. Depth alone buys nothing. With depth held
constant, **the GELU curve alone is worth +39% relative.**

*(Deep-linear needed ~7× more epochs to get there — stacking matrices makes
the loss surface harder to traverse even though the answer is identical.)*

📄 Full write-up: [`analysis/architecture_comparison.md`](analysis/architecture_comparison.md)

### 8 · Better reconstruction ≠ better organization ⚖️

The nonlinear model wins on every reconstruction metric. So does it also
arrange words more meaningfully? We checked whether CEFR difficulty is
predictable from a word's 3-D position:

| | Linear | Nonlinear |
|---|---|---|
| R² (difficulty from position) | **0.258** | 0.199 |
| Classification accuracy | 0.293 | 0.290 |
| *(just guessing the most common level)* | *0.279* | *0.279* |

**Two honest results here.** The linear model is *slightly better* at this,
despite reconstructing worse. And both are barely above the
guess-the-common-answer baseline — neither 3-D space is genuinely useful
for predicting word difficulty.

We nearly reported the opposite. The nonlinear plot *looks* like it
separates difficulty beautifully (blue on one side, red on the other) — but
the linear plot does the same thing on a different axis, and measuring it
properly reversed the conclusion. Eyeballing a scatter plot is exactly the
mistake Finding 5 warns about.

---

## Run it yourself

```bash
uv sync
```

```bash
uv run scripts/fetch_vendor.py
```

```bash
uv run train.py && uv run train_nonlinear.py && uv run train_deep_linear.py
```

```bash
uv run analyze.py --model all && uv run compare_architectures.py
```

```bash
uv run uvicorn server.app:app --port 8000
```

Open **http://localhost:8000**.

First run downloads MiniLM (~90 MB); everything after is offline. All
scripts are seeded and safe to re-run.

### Using the app

- **Toggle Linear ⇄ Nonlinear** at the top of the sidebar — the same words
  are instantly re-projected through the other model so you can watch the
  layout rearrange.
- **Type words** (comma-separated), press Enter. Each becomes an arrow from
  the origin to its position — because a compressed word literally *is* a
  3-number vector.
- **Click a word** → see its true 384-D neighbors beside its 3-D neighbors.
  This is Finding 5, live.
- **Toggle the corpus cloud** to show all 8,652 words, shaded by CEFR level.
- **Plane projections** drops a dashed 90° perpendicular from each word onto
  all three coordinate walls, so you can see where its x, y and z actually
  come from. Pair it with the **View** buttons (`x·y`, `x·z`, `y·z`, `3D`)
  to snap the camera dead-on to an axis — head-on, the 3D stage reproduces
  the matching side panel exactly.
- **Least similar** shows the words *furthest* from your word in 384-D. Note
  they are not antonyms: cosine in this space bottoms out at 0.04 and never
  goes negative, so the "opposite" of `king` is `remittance`, and the
  opposite of `hot` is `echolocation` — not `cold`.
- Drag to orbit, scroll to zoom, double-click to reset.
- **Camera button** (top-left, or press `S`) saves the stage as a 3×
  resolution PNG with the HUD left out — handy for sharing a frame.

Try `king, queen, prince, banana, happiness`, then flip between models.

---

## Concepts, explained simply

<details>
<summary><b>What is an embedding?</b></summary>

Computers can't read words, only do math. An embedding model converts each
word into a list of numbers capturing its meaning — 384 of them, for
MiniLM. Similar meanings get similar numbers, which is what powers semantic
search and RAG.
</details>

<details>
<summary><b>What is an autoencoder?</b></summary>

A model trained to reproduce its own input — which sounds pointless until
you force it through a narrow **bottleneck** in the middle. To succeed it
must learn what's worth keeping. What survives tells you what mattered.
</details>

<details>
<summary><b>Why subtract the average ("centering")?</b></summary>

All MiniLM embeddings share a big common component. Without subtracting it
first, the model wastes one of its 3 precious dimensions describing "the
average word." We subtract it before compressing and add it back after.
Not optional — skipping it measurably hurts.
</details>

<details>
<summary><b>Why does "linear" matter so much?</b></summary>

Linear = only multiplication and addition, no curves. That constraint has a
remarkable consequence: **a linear autoencoder's best possible answer is
exactly PCA**, which has a direct mathematical solution. So we can *prove*
training worked — a luxury most machine learning doesn't offer. That proof
is what makes Finding 1 possible, and what makes every other number here
trustworthy.
</details>

<details>
<summary><b>The three metrics</b></summary>

| Metric | Asks | Read it as |
|---|---|---|
| **MSE** | How far off is each rebuilt number? | Lower = better |
| **Cosine similarity** | Does the rebuilt vector point the same way? | 1.0 = identical |
| **Explained variance** | How much real word-to-word difference survived? | **The honest one** |

MSE and cosine can both look flattering while compression destroys what you
care about. Explained variance can't be fooled that way.
</details>

---

## Where everything lives

```
data/            all training data, as readable CSVs
  cloud.csv              every word + 3-D coords + quality (linear)
  cloud_nonlinear.csv    same, nonlinear
  cloud_deep_linear.csv  same, deep-linear control

artifacts/       trained models + machine-readable metrics
analysis/        linear model: 8 figures + 4 tables + report
  nonlinear/       nonlinear model: same figure set, own report
  architecture_comparison.md   the 3-way comparison

latent_space/    the library (corpus, embedder, 3 models, metrics, plots)
train*.py        one training script per model
analyze.py       --model linear | nonlinear | all
server/app.py    web API (serves both models)
web/             the interactive frontend, no build step
```

### Deeper docs

| Document | Covers |
|---|---|
| [`docs/01-how-it-works.md`](docs/01-how-it-works.md) | The math — the PCA proof, why centering is required |
| [`docs/02-data-pipeline.md`](docs/02-data-pipeline.md) | Every data file and how to regenerate it |
| [`docs/03-api.md`](docs/03-api.md) | API endpoints with `curl` examples |
| [`docs/04-frontend.md`](docs/04-frontend.md) | How the 3D view works, how to extend it |
| [`docs/05-interpreting.md`](docs/05-interpreting.md) | How to read each figure, and what a broken one looks like |
| [`analysis/report.md`](analysis/report.md) · [`analysis/nonlinear/report.md`](analysis/nonlinear/report.md) | Generated per-model reports |
| [`analysis/architecture_comparison.md`](analysis/architecture_comparison.md) | The 3-way controlled comparison |

---

## Glossary

| Term | Meaning |
|---|---|
| **Embedding / vector** | A list of numbers representing a word's meaning |
| **Dimension** | One number in that list; one axis of measurement |
| **Autoencoder** | A model trained to reproduce its input through a bottleneck |
| **Bottleneck** | The narrow middle — 3 numbers here |
| **Matrix** | A grid of numbers that transforms one vector into another |
| **`W_down` / `W_up`** | Our compressor (384→3) and decompressor (3→384) |
| **Linear** | Only multiplication and addition — no curves |
| **GELU** | The smooth curve (activation function) the nonlinear model uses |
| **PCA** | Principal Component Analysis — the classic method our linear model provably matches |
| **SVD** | The matrix calculation that produces the exact PCA answer |
| **Centering (`mu`)** | Subtracting the average embedding before compressing |
| **MSE** | Mean Squared Error — average squared difference; lower is better |
| **Cosine similarity** | Whether two vectors point the same way; 1.0 = identical |
| **Explained variance** | Fraction of real word-to-word differences retained |
| **Isotropic** | Spread evenly in all directions — a fuzzy ball, not a pancake |
| **Epoch** | One complete pass through the training data |
| **Early stopping** | Halting when held-out performance stops improving |
| **Validation set** | Data held back from training, for honest measurement |
| **Collapse** | When a model stops using its bottleneck and outputs ~the same thing always |
| **Confound** | An uncontrolled variable that could explain your result instead |
| **Control** | A comparison that changes only the one variable you care about |
| **CEFR** | English difficulty scale, A1 (easiest) → C2 (hardest) |
