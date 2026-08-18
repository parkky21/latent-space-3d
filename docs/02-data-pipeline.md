# Data pipeline

Every stage of training data lives in `data/`, as plain CSVs you can open
directly. This is what writes each file and what its columns mean.

## `cefr_words_raw.csv`

Vendored copy of the source wordlist (untouched). Two columns:
`headword,CEFR`. 9,935 rows, including duplicate headwords (different
senses at different levels) and slash-separated spelling variants
(`analyze/analyse`).

## `corpus_clean.csv`

Written by `latent_space/corpus.py:prepare_corpus`, run automatically at
the start of `train.py`. Columns: `word,cefr`.

Cleaning rules applied to the raw file:
1. **Slash variants** (`analyze/analyse`, `a.m./A.M./am/AM`) — keep only
   the first spelling. Variants embed almost identically under MiniLM and
   would just duplicate points in the visualization.
2. **Duplicate headwords** (e.g. "above" appears at both A1 and B1 for
   different senses) — keep the single **lowest** CEFR level per word.
3. **Multi-word entries** (`air conditioning`, `according to`) are kept
   as-is; MiniLM embeds short phrases fine.
4. Sorted alphabetically for a stable, diffable ordering.

Result: 8,652 rows.

## `embeddings.npz` (gitignored — regenerated locally)

Written by `latent_space/embedder.py:embed_corpus`. A numpy archive with:
- `words` — the word list, same order as `corpus_clean.csv`
- `cefr` — matching CEFR levels
- `vecs` — `(8652, 384)` float32, L2-normalized MiniLM embeddings
- `corpus_hash` — sha256 of the word list; if `corpus_clean.csv` changes,
  the hash won't match and re-embedding happens automatically. Otherwise
  this file is reused instantly on every `train.py` run.

## `split.csv`

Written by `train.py`. Columns: `word,split` (`train` or `val`). A 90/10
random split (seeded, `numpy.random.default_rng(0)`), computed once and
reused for every downstream metric so all reported numbers are on the same
held-out set.

## `training_log.csv`

Written by `train.py`, one row per epoch: `epoch,train_mse,val_mse,lr,is_best`.
`is_best` marks the epoch(s) where validation MSE improved — the last such
epoch is the one whose weights get restored and saved (see the early
stopping details in `train.py:train_model`).

## `cloud.csv`

Written by `train.py` after training. One row per corpus word:
`word,cefr,split,x,y,z,cosine,mse`. This is:
- the background point cloud the frontend renders (`/api/cloud` reads it),
- the source data for most `analysis/` figures,
- a spreadsheet you can sort by `cosine` to see which words the 3D space
  represents best/worst.

## Regenerating everything from scratch

```bash
rm -f data/corpus_clean.csv data/embeddings.npz data/split.csv data/training_log.csv data/cloud.csv
uv run train.py
uv run analyze.py
```
