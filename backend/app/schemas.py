"""Pydantic request/response models (the public API contract)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid", "sparse", "dense"]
LLMMode = Literal["auto", "openai", "extractive"]


class DocumentOut(BaseModel):
    id: int
    filename: str
    title: str
    mime_type: str
    size_bytes: int
    num_pages: int
    num_chunks: int
    created_at: str


class IngestOut(DocumentOut):
    timings_ms: dict[str, float]


class ChunkOut(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    text: str
    section_title: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    token_count: int


class Span(BaseModel):
    start: int = Field(description="Inclusive character offset in the document text")
    end: int = Field(description="Exclusive character offset in the document text")


class ChunkContextOut(BaseModel):
    chunk: ChunkOut
    document: DocumentOut
    context_start: int
    before: str
    after: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=50)
    mode: RetrievalMode = "hybrid"
    document_ids: list[int] | None = None


class SearchHit(BaseModel):
    rank: int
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
    score: float = Field(description="Fused relevance normalised to [0, 1]")
    rrf_score: float
    sparse_rank: int | None
    dense_rank: int | None
    sparse_score: float | None
    dense_score: float | None
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    results: list[SearchHit]
    timings_ms: dict[str, float]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    document_ids: list[int] | None = None
    llm_mode: LLMMode | None = None


class CitationOut(BaseModel):
    number: int
    chunk_id: int
    document_id: int
    filename: str
    document_title: str
    section_title: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    text: str
    highlights: list[Span]
    support: float | None


class SentenceGroundingOut(BaseModel):
    text: str
    citations: list[int]
    support: float
    label: str


class GroundingOut(BaseModel):
    score: float | None = Field(description="Mean lexical support of answer sentences by their citations (0-1)")
    citation_coverage: float | None
    sentences: list[SentenceGroundingOut]


class LatencyOut(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    breakdown: dict[str, float]


class LLMInfo(BaseModel):
    provider: str
    model: str
    fallback_reason: str | None
    invalid_citations: list[int]


class QueryResponse(BaseModel):
    query_id: int
    question: str
    answer: str
    abstained: bool
    citations: list[CitationOut]
    retrieved: list[SearchHit]
    grounding: GroundingOut
    llm: LLMInfo
    latency: LatencyOut


class QueryLogOut(BaseModel):
    id: int
    question: str
    mode: str
    top_k: int
    provider: str
    num_results: int
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    grounding_score: float | None
    abstained: bool
    retrieved_chunk_ids: list[int]
    cited_chunk_ids: list[int]
    relevant_chunk_ids: list[int] | None
    precision_at_k: float | None
    created_at: str


class FeedbackRequest(BaseModel):
    relevant_chunk_ids: list[int] = Field(default_factory=list)


class LatencyStats(BaseModel):
    mean: float | None
    p50: float | None
    p95: float | None


class MetricsSummary(BaseModel):
    documents: int
    chunks: int
    total_queries: int
    k: int
    retrieval_latency_ms: LatencyStats
    generation_latency_ms: LatencyStats
    total_latency_ms: LatencyStats
    mean_grounding: float | None
    abstention_rate: float | None
    judged_queries: int
    online_precision_at_k: float | None
    online_hit_rate: float | None
    latency_series: list[dict]
    latest_eval: dict | None


class EvalRunRequest(BaseModel):
    k: int = Field(5, ge=1, le=20)


class EvalRunOut(BaseModel):
    id: int
    k: int
    created_at: str
    results: dict
