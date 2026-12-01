"""Dense text embedders.

* ``HashingEmbedder`` (default) - deterministic, offline, dependency-free. Uses the signed feature
  hashing trick over stemmed unigrams, bigrams and character n-grams (sub-word features give fuzzy
  matching across morphology and spelling variants that exact-term BM25 misses), with sub-linear TF
  weighting and L2 normalisation, so cosine similarity is a dot product.
* ``SentenceTransformerEmbedder`` - neural sentence embeddings (e.g. all-MiniLM-L6-v2) when the
  optional ``sentence-transformers`` package is installed (``requirements-ml.txt``).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from functools import lru_cache
from typing import Protocol

import numpy as np

from ..text import content_tokens, stem


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


@lru_cache(maxsize=262144)
def _hash(feature: str) -> int:
    return int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "little")


class HashingEmbedder:
    UNIGRAM_W = 1.0
    BIGRAM_W = 0.6
    CHAR_W = 0.5

    def __init__(self, dim: int = 768):
        self.dim = dim
        self.name = f"hashing-v1-{dim}"

    def _features(self, text: str) -> Counter[str]:
        toks = [stem(t) for t in content_tokens(text)]
        feats: Counter[str] = Counter()
        for t in toks:
            feats["w:" + t] += 1
        for a, b in zip(toks, toks[1:]):
            feats[f"b:{a}_{b}"] += 1
        for t in toks:
            if len(t) < 4:
                continue
            padded = f"<{t}>"
            grams = [padded[i : i + n] for n in (3, 4) for i in range(len(padded) - n + 1)]
            share = 1.0 / len(grams)
            for g in grams:
                feats["c:" + g] += share
        return feats

    def embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, count in self._features(text).items():
            kind = feat[0]
            weight = self.UNIGRAM_W if kind == "w" else self.BIGRAM_W if kind == "b" else self.CHAR_W
            h = _hash(feat)
            sign = 1.0 if (h >> 63) & 1 else -1.0
            tf = (1.0 + math.log(count)) if count >= 1 else count
            vec[h % self.dim] += sign * weight * tf
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed_one(t) for t in texts]).astype(np.float32)


class SentenceTransformerEmbedder:  # pragma: no cover - optional heavy dependency
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.name = f"st:{model_name}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def build_embedder(backend: str, model_name: str, hashing_dim: int) -> Embedder:
    if backend == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(model_name)
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "EMBEDDING_BACKEND=sentence-transformers requires `pip install -r requirements-ml.txt`"
            ) from exc
    return HashingEmbedder(hashing_dim)
