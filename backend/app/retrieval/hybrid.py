"""Hybrid retriever: BM25 (FTS5) + dense vectors, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from ..database import Database
from .dense import DenseIndex
from .embeddings import Embedder
from .fusion import max_rrf_score, reciprocal_rank_fusion
from .sparse import sparse_search

Mode = Literal["hybrid", "sparse", "dense"]


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    filename: str
    document_title: str
    chunk_index: int
    text: str
    section_title: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    rank: int
    score: float  # normalised fused relevance in [0, 1]
    rrf_score: float
    sparse_rank: int | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    dense_score: float | None = None
    rerank_score: float | None = None


@dataclass
class RetrievalOutput:
    results: list[RetrievedChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)


class HybridRetriever:
    def __init__(
        self,
        db: Database,
        embedder: Embedder,
        rrf_k: int = 60,
        sparse_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_pool: int = 40,
        reranker=None,
    ):
        self.db = db
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.weights = {"sparse": sparse_weight, "dense": dense_weight}
        self.candidate_pool = candidate_pool
        self.reranker = reranker
        self.dense_index = DenseIndex()

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Mode = "hybrid",
        document_ids: list[int] | None = None,
    ) -> RetrievalOutput:
        timings: dict[str, float] = {}
        pool = max(self.candidate_pool, top_k)
        rankings: dict[str, list[int]] = {}
        sparse_scores: dict[int, float] = {}
        dense_scores: dict[int, float] = {}

        with self.db.connect() as conn:
            if mode in ("hybrid", "sparse"):
                t = time.perf_counter()
                hits = sparse_search(conn, query, pool, document_ids)
                timings["sparse_ms"] = (time.perf_counter() - t) * 1000
                rankings["sparse"] = [cid for cid, _ in hits]
                sparse_scores = dict(hits)
            if mode in ("hybrid", "dense"):
                t = time.perf_counter()
                qvec = self.embedder.embed([query])[0]
                hits = self.dense_index.search(conn, qvec, pool, document_ids)
                timings["dense_ms"] = (time.perf_counter() - t) * 1000
                rankings["dense"] = [cid for cid, _ in hits]
                dense_scores = dict(hits)

            t = time.perf_counter()
            fused = reciprocal_rank_fusion(rankings, k=self.rrf_k, weights=self.weights)
            timings["fusion_ms"] = (time.perf_counter() - t) * 1000
            upper = max_rrf_score([self.weights[n] for n in rankings], self.rrf_k) or 1.0

            candidates = fused[: pool if self.reranker else top_k]
            rows = {}
            if candidates:
                ids = [int(f.id) for f in candidates]
                q = (
                    "SELECT c.*, d.filename, d.title AS document_title FROM chunks c "
                    f"JOIN documents d ON d.id = c.document_id WHERE c.id IN ({','.join('?' * len(ids))})"
                )
                rows = {r["id"]: r for r in conn.execute(q, ids)}

        results: list[RetrievedChunk] = []
        for f in candidates:
            r = rows.get(int(f.id))
            if r is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=r["id"],
                    document_id=r["document_id"],
                    filename=r["filename"],
                    document_title=r["document_title"],
                    chunk_index=r["chunk_index"],
                    text=r["text"],
                    section_title=r["section_title"],
                    page_start=r["page_start"],
                    page_end=r["page_end"],
                    char_start=r["char_start"],
                    char_end=r["char_end"],
                    rank=0,
                    score=round(f.score / upper, 6),
                    rrf_score=f.score,
                    sparse_rank=f.ranks.get("sparse"),
                    dense_rank=f.ranks.get("dense"),
                    sparse_score=sparse_scores.get(int(f.id)),
                    dense_score=dense_scores.get(int(f.id)),
                )
            )

        if self.reranker and results:
            t = time.perf_counter()
            scores = self.reranker.scores(query, [r.text for r in results])
            for r, s in zip(results, scores):
                r.rerank_score = s
            results.sort(key=lambda r: (-(r.rerank_score or 0.0), -r.rrf_score))
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000

        results = results[:top_k]
        for i, r in enumerate(results, start=1):
            r.rank = i
        timings["total_ms"] = sum(v for k, v in timings.items())
        return RetrievalOutput(results, timings)
