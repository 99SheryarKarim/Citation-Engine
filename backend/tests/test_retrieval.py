import numpy as np
import pytest

from app.database import Database
from app.ingestion import IngestionPipeline, RecursiveChunker
from app.retrieval import HashingEmbedder, HybridRetriever, build_match_query, sparse_search
from tests.conftest import MARKDOWN_DOC, TEXT_DOC


@pytest.fixture
def stack(tmp_path):
    db = Database(tmp_path / "r.db")
    emb = HashingEmbedder(256)
    pipe = IngestionPipeline(db, emb, RecursiveChunker(300, 50), max_bytes=10**7)
    solar = pipe.ingest("solar.md", MARKDOWN_DOC)
    bees = pipe.ingest("bees.txt", TEXT_DOC)
    return db, emb, HybridRetriever(db, emb, candidate_pool=20), solar.document_id, bees.document_id


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(128)
    a, b = e.embed(["solar panel efficiency", "solar panel efficiency"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0)
    assert e.embed([]).shape == (0, 128)


def test_hashing_embedder_similarity_ordering():
    e = HashingEmbedder(512)
    q, near, far = e.embed(["photovoltaic panel efficiency", "efficient photovoltaic panels", "honey bee queen eggs"])
    assert q @ near > q @ far


@pytest.mark.parametrize(
    "query,expected",
    [
        ("what is the efficiency?", '"efficiency"'),
        ('panel" OR (NEAR x*', '"panel" OR "near"'),
        ("the of and", '"the" OR "of" OR "and"'),
        ("?!", None),
    ],
)
def test_build_match_query_is_safe(query, expected):
    assert build_match_query(query) == expected


def test_sparse_search_handles_fts_syntax(stack):
    db, *_ = stack
    with db.connect() as conn:
        assert sparse_search(conn, 'efficiency" AND (NOT *', 5)  # must not raise
        assert sparse_search(conn, "zzzunknownterm", 5) == []


def test_sparse_finds_keyword(stack):
    db, *_ = stack
    with db.connect() as conn:
        hits = sparse_search(conn, "monocrystalline", 5)
        top = conn.execute("SELECT text FROM chunks WHERE id = ?", (hits[0][0],)).fetchone()["text"]
    assert "monocrystalline" in top
    assert all(hits[i][1] >= hits[i + 1][1] for i in range(len(hits) - 1))


@pytest.mark.parametrize("mode", ["hybrid", "sparse", "dense"])
def test_modes_return_ranked_results_with_offsets(stack, mode):
    db, _, retriever, *_ = stack
    out = retriever.search("How many eggs can the queen lay?", top_k=3, mode=mode)
    assert out.results and out.results[0].filename == "bees.txt"
    assert [r.rank for r in out.results] == list(range(1, len(out.results) + 1))
    with db.connect() as conn:
        for r in out.results:
            content = conn.execute("SELECT content FROM documents WHERE id = ?", (r.document_id,)).fetchone()[0]
            assert content[r.char_start : r.char_end] == r.text
            assert 0 < r.score <= 1
    if mode == "hybrid":
        assert out.results[0].sparse_rank is not None or out.results[0].dense_rank is not None
        assert {"sparse_ms", "dense_ms", "fusion_ms"} <= set(out.timings_ms)
    if mode == "sparse":
        assert all(r.dense_rank is None for r in out.results)


def test_hybrid_scores_are_rrf(stack):
    _, _, retriever, *_ = stack
    for r in retriever.search("panel cleaning brush", top_k=5).results:
        expected = sum(1 / (60 + rank) for rank in (r.sparse_rank, r.dense_rank) if rank is not None)
        assert abs(r.rrf_score - expected) < 1e-12


def test_document_filter(stack):
    _, _, retriever, solar_id, bees_id = stack
    for mode in ("hybrid", "sparse", "dense"):
        out = retriever.search("queen eggs honey", top_k=5, mode=mode, document_ids=[solar_id])
        assert all(r.document_id == solar_id for r in out.results)


def test_dense_index_refreshes_after_ingest(stack, tmp_path):
    db, emb, retriever, *_ = stack
    assert not any("glacier" in r.text for r in retriever.search("glacier", mode="dense").results)
    IngestionPipeline(db, emb, RecursiveChunker(300, 50), 10**7).ingest("ice.txt", b"Glaciers are rivers of ice that flow slowly downhill.")
    assert retriever.search("glacier ice", mode="dense").results[0].filename == "ice.txt"


def test_empty_corpus(tmp_path):
    db = Database(tmp_path / "e.db")
    out = HybridRetriever(db, HashingEmbedder(64)).search("anything", top_k=5)
    assert out.results == []
