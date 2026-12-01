"""Ingestion pipeline: validate -> parse -> chunk -> embed -> persist (single transaction)."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..database import Database
from ..retrieval.embeddings import Embedder
from .chunker import RecursiveChunker
from .parsers import SUPPORTED_EXTENSIONS, UnsupportedFileType, parse_document


class DuplicateDocument(Exception):
    def __init__(self, document_id: int):
        super().__init__(f"Document already ingested (id={document_id})")
        self.document_id = document_id


class EmptyDocument(ValueError):
    pass


class DocumentTooLarge(ValueError):
    pass


@dataclass
class IngestResult:
    document_id: int
    num_chunks: int
    num_pages: int
    timings_ms: dict[str, float]


class IngestionPipeline:
    def __init__(self, db: Database, embedder: Embedder, chunker: RecursiveChunker, max_bytes: int):
        self.db = db
        self.embedder = embedder
        self.chunker = chunker
        self.max_bytes = max_bytes

    def ingest(self, filename: str, data: bytes) -> IngestResult:
        timings: dict[str, float] = {}
        filename = Path(filename or "upload").name
        if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileType(
                f"Unsupported file type '{Path(filename).suffix or '(none)'}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        if len(data) > self.max_bytes:
            raise DocumentTooLarge(f"File exceeds the {self.max_bytes // (1024 * 1024)} MB upload limit")
        if not data:
            raise EmptyDocument("File is empty")

        sha = hashlib.sha256(data).hexdigest()
        with self.db.connect() as conn:
            row = conn.execute("SELECT id FROM documents WHERE sha256 = ?", (sha,)).fetchone()
            if row:
                raise DuplicateDocument(row["id"])

        t = time.perf_counter()
        parsed = parse_document(filename, data)
        timings["parse_ms"] = (time.perf_counter() - t) * 1000
        if not parsed.text.strip():
            raise EmptyDocument("No extractable text found (scanned PDFs need OCR before upload)")

        t = time.perf_counter()
        chunks = self.chunker.chunk(parsed)
        timings["chunk_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        # Prefix the section title so the embedding captures local context.
        vectors = self.embedder.embed([f"{c.section_title}\n{c.text}" if c.section_title else c.text for c in chunks])
        timings["embed_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        with self.db.connect() as conn:
            dup = conn.execute("SELECT id FROM documents WHERE sha256 = ?", (sha,)).fetchone()
            if dup:  # lost a race with a concurrent upload
                raise DuplicateDocument(dup["id"])
            cur = conn.execute(
                "INSERT INTO documents(filename, title, mime_type, sha256, size_bytes, num_pages, num_chunks, content) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (filename, parsed.title, parsed.mime_type, sha, len(data), parsed.num_pages, len(chunks), parsed.text),
            )
            doc_id = int(cur.lastrowid)
            conn.executemany(
                "INSERT INTO pages(document_id, page_number, char_start, char_end) VALUES (?, ?, ?, ?)",
                [(doc_id, p.number, p.start, p.end) for p in parsed.pages],
            )
            conn.executemany(
                "INSERT INTO chunks(document_id, chunk_index, text, section_title, page_start, page_end, "
                "char_start, char_end, token_count, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        doc_id, c.index, c.text, c.section_title, c.page_start, c.page_end,
                        c.char_start, c.char_end, c.token_count, np.asarray(v, dtype=np.float32).tobytes(),
                    )
                    for c, v in zip(chunks, vectors)
                ],
            )
            Database.set_meta(conn, "embedding_model", self.embedder.name)
            Database.bump_corpus_version(conn)
        timings["store_ms"] = (time.perf_counter() - t) * 1000
        return IngestResult(doc_id, len(chunks), parsed.num_pages, timings)

    def reembed_all(self, batch_size: int = 128) -> int:
        """Recompute every chunk embedding (used when the embedding model changes)."""
        with self.db.connect() as conn:
            rows = conn.execute("SELECT id, section_title, text FROM chunks ORDER BY id").fetchall()
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            vecs = self.embedder.embed(
                [f"{r['section_title']}\n{r['text']}" if r["section_title"] else r["text"] for r in batch]
            )
            with self.db.connect() as conn:
                conn.executemany(
                    "UPDATE chunks SET embedding = ? WHERE id = ?",
                    [(np.asarray(v, dtype=np.float32).tobytes(), r["id"]) for r, v in zip(batch, vecs)],
                )
        with self.db.connect() as conn:
            Database.set_meta(conn, "embedding_model", self.embedder.name)
            Database.bump_corpus_version(conn)
        return len(rows)
