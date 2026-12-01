"""Sparse lexical retrieval with SQLite FTS5 (Okapi BM25, Porter-stemmed unicode tokenizer)."""

from __future__ import annotations

import re
import sqlite3

from ..text import STOPWORDS

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def build_match_query(query: str) -> str | None:
    """Turn free text into a safe FTS5 MATCH expression: quoted terms OR-ed together.

    Quoting every term neutralises FTS5 syntax (AND/OR/NOT/NEAR, ``*``, ``:``, parentheses, quotes).
    """
    tokens = [t.lower() for t in _TOKEN.findall(query)]
    terms = [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())] or tokens
    seen: list[str] = []
    for t in terms:
        if t not in seen:
            seen.append(t)
    if not seen:
        return None
    return " OR ".join(f'"{t}"' for t in seen[:64])


def sparse_search(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    document_ids: list[int] | None = None,
) -> list[tuple[int, float]]:
    """Return ``[(chunk_id, bm25_score)]`` best first. Higher score = more relevant.

    FTS5's ``bm25()`` returns negated scores (smaller is better), so we flip the sign. The section
    title column is down-weighted relative to the body text.
    """
    match = build_match_query(query)
    if match is None:
        return []
    sql = (
        "SELECT c.id AS id, bm25(chunks_fts, 1.0, 0.5) AS score "
        "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
        "WHERE chunks_fts MATCH ?"
    )
    params: list[object] = [match]
    if document_ids:
        sql += f" AND c.document_id IN ({','.join('?' * len(document_ids))})"
        params.extend(document_ids)
    sql += " ORDER BY score ASC, c.id ASC LIMIT ?"
    params.append(limit)
    return [(int(r["id"]), -float(r["score"])) for r in conn.execute(sql, params)]
