"""Service container wiring the database, embedder, ingestion pipeline, retriever and generator."""

from __future__ import annotations

import logging

from .config import Settings
from .database import Database
from .ingestion import IngestionPipeline, RecursiveChunker
from .llm import AnswerGenerator
from .retrieval import HybridRetriever, build_embedder

log = logging.getLogger(__name__)


class Services:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db = Database(settings.database_path)
        self.embedder = build_embedder(settings.embedding_backend, settings.embedding_model, settings.hashing_dim)
        self.chunker = RecursiveChunker(settings.chunk_size, settings.chunk_overlap)
        self.pipeline = IngestionPipeline(self.db, self.embedder, self.chunker, settings.max_upload_mb * 1024 * 1024)
        reranker = None
        if settings.reranker == "cross-encoder":  # pragma: no cover - optional dependency
            from .retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker(settings.reranker_model)
        self.retriever = HybridRetriever(
            self.db,
            self.embedder,
            rrf_k=settings.rrf_k,
            sparse_weight=settings.sparse_weight,
            dense_weight=settings.dense_weight,
            candidate_pool=settings.candidate_pool,
            reranker=reranker,
        )
        self.generator = AnswerGenerator(settings)
        self._sync_embeddings()

    def _sync_embeddings(self) -> None:
        with self.db.connect() as conn:
            stored = Database.get_meta(conn, "embedding_model")
            count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if count and stored != self.embedder.name:
            log.warning("Embedding model changed (%s -> %s); re-embedding %d chunks", stored, self.embedder.name, count)
            self.pipeline.reembed_all()
