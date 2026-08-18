# API reference

FastAPI backend, `server/app.py`. Loads MiniLM, the trained matrices, and
the corpus cloud once at startup; runs on plain numpy per-request (no torch
needed at serve time). Also mounts `web/` as static files at `/`.

Base URL when running locally: `http://localhost:8000`

**Every endpoint takes a `model` parameter** (`linear` or `nonlinear`,
default `linear`) — as a query string on the GETs, and as a body field on
`POST /api/project`. `GET /api/models` lists what's loaded. Both models
share the same corpus and 384-dim embeddings, so only the 3-dim projection
differs.

## `GET /api/cloud`

The full background point cloud (all 8,652 corpus words), gzip-compressed
by middleware (~1 MB raw).

```bash
curl -s localhost:8000/api/cloud | python3 -m json.tool | head -20
```

Response shape:

```json
{
  "points": [
    {"word": "king", "cefr": "A1", "xyz": [0.00037, 0.00798, 0.03082], "cos": 0.582}
  ],
  "bounds": {"min": [-0.075, -0.065, -0.090], "max": [0.064, 0.065, 0.061]},
  "count": 8652
}
```

`cos` is that word's own reconstruction cosine similarity — used by the
frontend to (optionally) shade points by reconstruction quality.

## `GET /api/metrics`

Returns `artifacts/metrics.json` verbatim — the same numbers summarized in
`analysis/summary_metrics.csv`.

```bash
curl -s localhost:8000/api/metrics | python3 -m json.tool
```

```json
{
  "n_train": 7787,
  "n_val": 865,
  "best_epoch": 121,
  "stopped_epoch": 146,
  "val_mse": 0.00191,
  "val_cosine_mean": 0.517,
  "explained_variance_ratio": 0.0626,
  "pca_baseline_mse": 0.0019,
  "pca_vs_trained_gap_pct": 0.0006,
  "cefr_breakdown": [{"cefr": "A1", "n": 97, "mean_cosine": 0.549, "mean_mse": 0.00182}],
  "spectrum_top20": [{"k": 1, "singular_value": 4.61, "explained_var": 0.027, "cumulative_var": 0.027}]
}
```

## `POST /api/project`

Embed arbitrary text (word, phrase, anything MiniLM accepts), project it
through the trained matrices, reconstruct it, and compare its neighbors in
both spaces. This is the endpoint the interactive UI calls when you add
words.

Request:

```json
{"texts": ["king", "queen", "banana"]}
```

```bash
curl -s -X POST localhost:8000/api/project \
  -H 'Content-Type: application/json' \
  -d '{"texts":["king","queen","banana"]}' | python3 -m json.tool
```

Response — one entry per input text:

```json
{
  "results": [
    {
      "text": "king",
      "xyz": [0.00037, 0.00798, 0.03082],
      "cosine": 0.582,
      "mse": 0.00174,
      "in_corpus": true,
      "neighbors_384": [
        {"word": "king", "sim": 1.0},
        {"word": "kingdom", "sim": 0.733},
        {"word": "queen", "sim": 0.681}
      ],
      "neighbors_3d": [
        {"word": "king", "dist": 0.0},
        {"word": "splash", "dist": 0.00067},
        {"word": "boss", "dist": 0.00234}
      ]
    }
  ]
}
```

`neighbors_384` — the word's 8 nearest neighbors by cosine similarity in
the real 384-dim MiniLM space (computed against the full corpus). `sim` is
cosine similarity (1.0 = identical).

`neighbors_3d` — the word's 8 nearest neighbors by euclidean distance in
the trained 3-dim space. `dist` is euclidean distance (0.0 = identical).

Comparing these two lists is the point of the whole project: for most
words they barely overlap, because 3 dimensions cannot preserve the
384-dim neighborhood structure. See
[`01-how-it-works.md`](01-how-it-works.md) for why.

`opposites_384` — the 8 corpus words *least* similar to this one in 384-dim
space. Despite the name, these are **not antonyms**: MiniLM embeddings all
sit in a narrow positive cone, so pairwise cosine bottoms out around 0.04
and never goes negative. The "opposite" of `king` is `remittance`
(sim 0.040), not `peasant`. The UI surfaces this caveat directly.

`in_corpus` is `true` if the exact text string was part of the training
corpus (its `xyz` will then match the corresponding row in `data/cloud.csv`
exactly); `false` means it was embedded fresh by MiniLM on this request and
projected through the already-trained matrices — the model was never
optimized for this specific vector, so treat its numbers as a slightly
weaker signal than an in-corpus word's.
