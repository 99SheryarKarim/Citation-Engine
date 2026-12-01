"""Exact (brute-force) dense vector search over embeddings stored in SQLite.

Embeddings are L2-normalised float32 vectors, so cosine similarity is a matrix-vector product.
The matrix is cached in memory and transparently reloaded when the corpus version changes.
Exact search is O(N*d) per query, which is sub-10ms for tens of thousands of chunks; an ANN index
(HNSW/FAISS) could replace this class without touching the rest of the system.
"""

from __future__ import annotations

import sqlite3
import threading

import numpy as np

from ..database import Database


class DenseIndex:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._version: int | None = None
        self._ids = np.zeros(0, dtype=np.int64)
        self._docs = np.zeros(0, dtype=np.int64)
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def _ensure_loaded(self, conn: sqlite3.Connection) -> None:
        version = Database.corpus_version(conn)
        if version == self._version:
            return
        with self._lock:
            if version == self._version:
                return
            rows = conn.execute(
                "SELECT id, document_id, embedding FROM chunks WHERE embedding IS NOT NULL ORDER BY id"
            ).fetchall()
            if rows:
                self._ids = np.fromiter((r["id"] for r in rows), dtype=np.int64, count=len(rows))
                self._docs = np.fromiter((r["document_id"] for r in rows), dtype=np.int64, count=len(rows))
                self._matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            else:
                self._ids = np.zeros(0, dtype=np.int64)
                self._docs = np.zeros(0, dtype=np.int64)
                self._matrix = np.zeros((0, 0), dtype=np.float32)
            self._version = version

    def search(
        self,
        conn: sqlite3.Connection,
        query_vec: np.ndarray,
        limit: int,
        document_ids: list[int] | None = None,
    ) -> list[tuple[int, float]]:
        self._ensure_loaded(conn)
        if self._matrix.size == 0:
            return []
        if self._matrix.shape[1] != query_vec.shape[0]:
            raise RuntimeError("Embedding dimension mismatch: re-index the corpus")
        sims = self._matrix @ query_vec.astype(np.float32)
        if document_ids:
            mask = np.isin(self._docs, np.asarray(document_ids, dtype=np.int64))
            sims = np.where(mask, sims, -np.inf)
        n = min(limit, int(np.isfinite(sims).sum()))
        if n <= 0:
            return []
        top = np.argpartition(-sims, n - 1)[:n]
        # stable ordering: similarity desc, chunk id asc
        order = sorted(top.tolist(), key=lambda i: (-float(sims[i]), int(self._ids[i])))
        return [(int(self._ids[i]), float(sims[i])) for i in order]
