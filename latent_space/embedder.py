"""Thin wrapper around all-MiniLM-L6-v2 with a disk cache for the training corpus."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384


class Embedder:
    """Loads MiniLM once; encodes text to L2-normalized 384-dim vectors.

    Normalizing makes cosine similarity equal to a plain dot product and
    keeps every vector on the unit sphere, which is what makes downstream
    reconstruction metrics (cosine, explained variance) interpretable.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 500,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)


def _corpus_hash(words: list[str]) -> str:
    return hashlib.sha256("\n".join(words).encode("utf-8")).hexdigest()


def embed_corpus(
    entries: list[dict], cache_path: str | Path, embedder: Embedder | None = None
) -> tuple[list[str], list[str], np.ndarray]:
    """Embed `entries` ({word, cefr}), using/populating an npz cache.

    Returns (words, cefr_levels, vecs) where vecs is (N, 384) float32.
    Re-embeds only if the cache is missing or its corpus hash disagrees with
    the current word list.
    """
    cache_path = Path(cache_path)
    words = [e["word"] for e in entries]
    cefr = [e["cefr"] for e in entries]
    h = _corpus_hash(words)

    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if str(cached["corpus_hash"]) == h:
            return (
                list(cached["words"]),
                list(cached["cefr"]),
                cached["vecs"].astype(np.float32),
            )

    if embedder is None:
        embedder = Embedder()
    vecs = embedder.encode(words)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        words=np.array(words, dtype=object),
        cefr=np.array(cefr, dtype=object),
        vecs=vecs,
        corpus_hash=np.array(h),
    )
    return words, cefr, vecs
