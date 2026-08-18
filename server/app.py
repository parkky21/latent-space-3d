"""FastAPI backend: embed text, project to 3D, reconstruct, compare neighbors.

Serves BOTH trained models behind a `model` query/body parameter:
  - "linear"    -- the 2-matrix W_down/W_up model (provably PCA-optimal)
  - "nonlinear" -- the 384->128->3->128->384 GELU MLP

Both share the same corpus, the same 384-dim MiniLM embeddings, and the
same train/val split, so their 3-dim outputs are directly comparable --
only the projection differs. Everything loads once at startup.
"""
from __future__ import annotations

import csv
import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_NPZ = ROOT / "data" / "embeddings.npz"
WEB_DIR = ROOT / "web"

MODEL_SPECS = {
    "linear": {
        "label": "Linear",
        "detail": "384 → 3 → 384, two matrices, no activation (provably PCA-optimal)",
        "cloud": ROOT / "data" / "cloud.csv",
        "metrics": ROOT / "artifacts" / "metrics.json",
        "weights": ROOT / "artifacts" / "model.npz",
    },
    "nonlinear": {
        "label": "Nonlinear",
        "detail": "384 → 128 → 3 → 128 → 384, GELU on each side",
        "cloud": ROOT / "data" / "cloud_nonlinear.csv",
        "metrics": ROOT / "artifacts" / "metrics_nonlinear.json",
        "weights": ROOT / "artifacts" / "model_nonlinear.pt",
    },
}

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_state()
    yield


app = FastAPI(title="latent-space", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)


def _read_cloud(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    words = [r["word"] for r in rows]
    xyz = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows], dtype=np.float32)
    cos = np.array([float(r["cosine"]) for r in rows], dtype=np.float32)
    cefr = [r["cefr"] for r in rows]
    return words, xyz, cos, cefr


def load_state() -> None:
    emb_data = np.load(EMBEDDINGS_NPZ, allow_pickle=True)
    emb_words = list(emb_data["words"])
    emb_vecs = emb_data["vecs"].astype(np.float32)
    word_to_idx = {w: i for i, w in enumerate(emb_words)}

    models = {}
    for key, spec in MODEL_SPECS.items():
        missing = [p.name for p in (spec["cloud"], spec["metrics"], spec["weights"]) if not p.exists()]
        if missing:
            print(f"[warn] skipping model '{key}': missing {missing}")
            continue

        words, xyz, cos, cefr = _read_cloud(spec["cloud"])
        # align the 384-dim matrix to this cloud's word order for neighbor lookup
        order = np.array([word_to_idx[w] for w in words])
        vecs_384 = emb_vecs[order]

        entry = {
            "key": key,
            "label": spec["label"],
            "detail": spec["detail"],
            "words": words,
            "word_set": set(words),
            "xyz": xyz,
            "cos": cos,
            "cefr": cefr,
            "vecs_384": vecs_384,
            "metrics": json.loads(spec["metrics"].read_text()),
        }

        if key == "linear":
            w = np.load(spec["weights"])
            entry["W_down"], entry["W_up"], entry["mu"] = w["W_down"], w["W_up"], w["mu"]
        else:
            from latent_space.model_nonlinear import NonlinearAutoencoder

            net = NonlinearAutoencoder.load(spec["weights"])
            net.eval()
            entry["net"] = net

        models[key] = entry
        print(f"loaded model '{key}': {len(words)} cloud words")

    if not models:
        raise RuntimeError("No models available -- run `uv run train.py` (and train_nonlinear.py) first.")

    from sentence_transformers import SentenceTransformer

    _state["embedder"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    _state["models"] = models
    _state["default"] = "linear" if "linear" in models else next(iter(models))


def get_model(key: str) -> dict:
    m = _state["models"].get(key)
    if m is None:
        raise HTTPException(404, f"unknown model '{key}'; available: {sorted(_state['models'])}")
    return m


def project_and_reconstruct(m: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x: (N, 384) -> (z (N, 3), x_hat (N, 384))"""
    if m["key"] == "linear":
        z = (x - m["mu"]) @ m["W_down"].T
        return z, z @ m["W_up"].T + m["mu"]
    with torch.no_grad():
        xt = torch.from_numpy(x)
        z = m["net"].encode(xt)
        return z.numpy(), m["net"].decode(z).numpy()


def top_k_neighbors_384(m: dict, vec: np.ndarray, k: int = 8) -> list[dict]:
    sims = m["vecs_384"] @ vec  # both unit-norm -> cosine
    idx = np.argsort(-sims)[:k]
    return [{"word": m["words"][i], "sim": float(sims[i])} for i in idx]


def bottom_k_opposites_384(m: dict, vec: np.ndarray, k: int = 8) -> list[dict]:
    """The k *least* similar corpus words in 384-dim space.

    Note these are not antonyms. MiniLM embeddings all sit in a narrow
    positive cone -- pairwise cosine bottoms out around 0.04, never below
    zero -- so the "most opposite" word is merely the most unrelated one,
    not a semantic opposite. The UI says so explicitly.
    """
    sims = m["vecs_384"] @ vec
    idx = np.argsort(sims)[:k]
    return [{"word": m["words"][i], "sim": float(sims[i])} for i in idx]


def top_k_neighbors_3d(m: dict, xyz: np.ndarray, k: int = 8) -> list[dict]:
    d = np.linalg.norm(m["xyz"] - xyz, axis=1)
    idx = np.argsort(d)[:k]
    return [{"word": m["words"][i], "dist": float(d[i])} for i in idx]


class ProjectRequest(BaseModel):
    texts: list[str]
    model: str = "linear"


@app.get("/api/models")
def get_models():
    """What models this server has loaded, for the UI toggle."""
    return {
        "default": _state["default"],
        "models": [
            {
                "key": m["key"],
                "label": m["label"],
                "detail": m["detail"],
                "explained_variance_ratio": m["metrics"]["explained_variance_ratio"],
                "val_cosine_mean": m["metrics"]["val_cosine_mean"],
            }
            for m in _state["models"].values()
        ],
    }


@app.get("/api/cloud")
def get_cloud(model: str = Query("linear")):
    m = get_model(model)
    xyz = m["xyz"]
    points = [
        {"word": w, "cefr": c, "xyz": [float(x), float(y), float(z)], "cos": float(cs)}
        for w, c, (x, y, z), cs in zip(m["words"], m["cefr"], xyz, m["cos"])
    ]
    return {
        "model": m["key"],
        "points": points,
        "bounds": {"min": xyz.min(axis=0).tolist(), "max": xyz.max(axis=0).tolist()},
        "count": len(points),
    }


@app.get("/api/metrics")
def get_metrics(model: str = Query("linear")):
    return get_model(model)["metrics"]


@app.post("/api/project")
def post_project(req: ProjectRequest):
    m = get_model(req.model)
    texts = [t.strip() for t in req.texts if t.strip()]
    if not texts:
        return {"model": m["key"], "results": []}

    vecs = _state["embedder"].encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    z, x_hat = project_and_reconstruct(m, vecs)

    results = []
    for i, text in enumerate(texts):
        cos = float(np.dot(vecs[i], x_hat[i]) / (np.linalg.norm(vecs[i]) * np.linalg.norm(x_hat[i])))
        results.append(
            {
                "text": text,
                "xyz": z[i].tolist(),
                "cosine": cos,
                "mse": float(np.mean((vecs[i] - x_hat[i]) ** 2)),
                "in_corpus": text in m["word_set"],
                "neighbors_384": top_k_neighbors_384(m, vecs[i]),
                "neighbors_3d": top_k_neighbors_3d(m, z[i]),
                "opposites_384": bottom_k_opposites_384(m, vecs[i]),
            }
        )
    return {"model": m["key"], "results": results}


app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
