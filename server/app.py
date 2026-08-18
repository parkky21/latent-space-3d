"""FastAPI backend: embed text, project to 3D, reconstruct, compare neighbors.

Loads the SentenceTransformer, the trained W matrices, and the precomputed
corpus cloud once at startup. Projection/reconstruction at request time is
plain numpy -- no torch needed once the checkpoint is loaded into arrays.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
CLOUD_CSV = ROOT / "data" / "cloud.csv"
MODEL_NPZ = ROOT / "artifacts" / "model.npz"
METRICS_JSON = ROOT / "artifacts" / "metrics.json"
EMBEDDINGS_NPZ = ROOT / "data" / "embeddings.npz"
WEB_DIR = ROOT / "web"

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_state()
    yield


app = FastAPI(title="latent-space", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)


def load_state() -> None:
    model_data = np.load(MODEL_NPZ)
    W_down = model_data["W_down"]  # (3, 384)
    W_up = model_data["W_up"]  # (384, 3)
    mu = model_data["mu"]  # (384,)

    cloud_rows = []
    with open(CLOUD_CSV, newline="") as f:
        cloud_rows = list(csv.DictReader(f))
    cloud_words = [r["word"] for r in cloud_rows]
    cloud_xyz = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in cloud_rows], dtype=np.float32)
    cloud_cos = np.array([float(r["cosine"]) for r in cloud_rows], dtype=np.float32)
    cloud_cefr = [r["cefr"] for r in cloud_rows]

    emb_data = np.load(EMBEDDINGS_NPZ, allow_pickle=True)
    emb_words = list(emb_data["words"])
    emb_vecs = emb_data["vecs"].astype(np.float32)
    word_to_idx = {w: i for i, w in enumerate(emb_words)}
    # align embeddings to cloud order for fast neighbor lookup
    order = np.array([word_to_idx[w] for w in cloud_words])
    cloud_vecs_384 = emb_vecs[order]

    from sentence_transformers import SentenceTransformer

    _state["embedder"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    _state["W_down"] = W_down
    _state["W_up"] = W_up
    _state["mu"] = mu
    _state["cloud_words"] = cloud_words
    _state["cloud_xyz"] = cloud_xyz
    _state["cloud_cos"] = cloud_cos
    _state["cloud_cefr"] = cloud_cefr
    _state["cloud_vecs_384"] = cloud_vecs_384
    _state["metrics"] = json.loads(METRICS_JSON.read_text())
    _state["word_set"] = set(cloud_words)
    print(f"loaded {len(cloud_words)} cloud words, model dims W_down={W_down.shape} W_up={W_up.shape}")


def project(x: np.ndarray) -> np.ndarray:
    """x: (N, 384) -> (N, 3)"""
    return (x - _state["mu"]) @ _state["W_down"].T


def reconstruct(z: np.ndarray) -> np.ndarray:
    """z: (N, 3) -> (N, 384)"""
    return z @ _state["W_up"].T + _state["mu"]


def top_k_neighbors_384(vec: np.ndarray, k: int = 8) -> list[dict]:
    sims = _state["cloud_vecs_384"] @ vec  # both unit-norm -> cosine
    idx = np.argsort(-sims)[:k]
    return [{"word": _state["cloud_words"][i], "sim": float(sims[i])} for i in idx]


def top_k_neighbors_3d(xyz: np.ndarray, k: int = 8) -> list[dict]:
    d = np.linalg.norm(_state["cloud_xyz"] - xyz, axis=1)
    idx = np.argsort(d)[:k]
    return [{"word": _state["cloud_words"][i], "dist": float(d[i])} for i in idx]


class ProjectRequest(BaseModel):
    texts: list[str]


@app.get("/api/cloud")
def get_cloud():
    xyz = _state["cloud_xyz"]
    points = [
        {"word": w, "cefr": c, "xyz": [float(x), float(y), float(z)], "cos": float(cs)}
        for w, c, (x, y, z), cs in zip(
            _state["cloud_words"], _state["cloud_cefr"], xyz, _state["cloud_cos"]
        )
    ]
    return {
        "points": points,
        "bounds": {"min": xyz.min(axis=0).tolist(), "max": xyz.max(axis=0).tolist()},
        "count": len(points),
    }


@app.get("/api/metrics")
def get_metrics():
    return _state["metrics"]


@app.post("/api/project")
def post_project(req: ProjectRequest):
    texts = [t.strip() for t in req.texts if t.strip()]
    if not texts:
        return {"results": []}

    vecs = _state["embedder"].encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    z = project(vecs)
    x_hat = reconstruct(z)

    results = []
    for i, text in enumerate(texts):
        cos = float(np.dot(vecs[i], x_hat[i]) / (np.linalg.norm(vecs[i]) * np.linalg.norm(x_hat[i])))
        mse = float(np.mean((vecs[i] - x_hat[i]) ** 2))
        results.append(
            {
                "text": text,
                "xyz": z[i].tolist(),
                "cosine": cos,
                "mse": mse,
                "in_corpus": text in _state["word_set"],
                "neighbors_384": top_k_neighbors_384(vecs[i]),
                "neighbors_3d": top_k_neighbors_3d(z[i]),
            }
        )
    return {"results": results}


app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
