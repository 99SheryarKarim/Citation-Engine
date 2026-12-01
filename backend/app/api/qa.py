from __future__ import annotations

import json
import time
from dataclasses import asdict

from fastapi import APIRouter, Depends

from ..schemas import (
    CitationOut,
    GroundingOut,
    LatencyOut,
    LLMInfo,
    QueryRequest,
    QueryResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SentenceGroundingOut,
    Span,
)
from ..services import Services
from .deps import get_services

router = APIRouter(prefix="/api", tags=["question answering"])


def _hits(results) -> list[SearchHit]:
    return [SearchHit(**asdict(r)) for r in results]


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, svc: Services = Depends(get_services)) -> SearchResponse:
    """Retrieval only: hybrid (RRF), sparse (BM25) or dense ranking of chunks."""
    out = svc.retriever.search(req.query, req.top_k, req.mode, req.document_ids or None)
    return SearchResponse(
        query=req.query, mode=req.mode, results=_hits(out.results),
        timings_ms={k: round(v, 3) for k, v in out.timings_ms.items()},
    )


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, svc: Services = Depends(get_services)) -> QueryResponse:
    """Retrieve, generate a grounded answer with inline citations, score its grounding and log it."""
    t0 = time.perf_counter()
    retrieval = svc.retriever.search(req.question, req.top_k, req.mode, req.document_ids or None)
    retrieval_ms = (time.perf_counter() - t0) * 1000
    gen = svc.generator.generate(req.question, retrieval.results, req.llm_mode)
    total_ms = (time.perf_counter() - t0) * 1000

    citations = [
        CitationOut(
            number=c.number, chunk_id=c.chunk.chunk_id, document_id=c.chunk.document_id, filename=c.chunk.filename,
            document_title=c.chunk.document_title, section_title=c.chunk.section_title, page_start=c.chunk.page_start,
            page_end=c.chunk.page_end, char_start=c.chunk.char_start, char_end=c.chunk.char_end, text=c.chunk.text,
            highlights=[Span(start=a, end=b) for a, b in c.highlights], support=c.support,
        )
        for c in gen.citations
    ]
    with svc.db.connect() as conn:
        cur = conn.execute(
            "INSERT INTO query_logs(question, mode, top_k, provider, num_results, retrieval_ms, generation_ms, total_ms, "
            "grounding_score, abstained, retrieved_chunk_ids, cited_chunk_ids) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                req.question, req.mode, req.top_k, gen.provider, len(retrieval.results), retrieval_ms,
                gen.generation_ms, total_ms, gen.grounding.score, int(gen.abstained),
                json.dumps([r.chunk_id for r in retrieval.results]), json.dumps([c.chunk_id for c in citations]),
            ),
        )
        query_id = int(cur.lastrowid)

    return QueryResponse(
        query_id=query_id,
        question=req.question,
        answer=gen.answer,
        abstained=gen.abstained,
        citations=citations,
        retrieved=_hits(retrieval.results),
        grounding=GroundingOut(
            score=gen.grounding.score,
            citation_coverage=gen.grounding.citation_coverage,
            sentences=[SentenceGroundingOut(**asdict(s)) for s in gen.grounding.sentences],
        ),
        llm=LLMInfo(provider=gen.provider, model=gen.model, fallback_reason=gen.fallback_reason,
                    invalid_citations=gen.invalid_citations),
        latency=LatencyOut(
            retrieval_ms=round(retrieval_ms, 3), generation_ms=round(gen.generation_ms, 3), total_ms=round(total_ms, 3),
            breakdown={k: round(v, 3) for k, v in retrieval.timings_ms.items()},
        ),
    )
