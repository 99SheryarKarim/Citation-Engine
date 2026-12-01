export type RetrievalMode = "hybrid" | "sparse" | "dense";
export type LLMMode = "auto" | "openai" | "extractive";

export interface DocumentInfo {
  id: number;
  filename: string;
  title: string;
  mime_type: string;
  size_bytes: number;
  num_pages: number;
  num_chunks: number;
  created_at: string;
}

export interface Span {
  start: number;
  end: number;
}

export interface SearchHit {
  rank: number;
  chunk_id: number;
  document_id: number;
  filename: string;
  document_title: string;
  chunk_index: number;
  text: string;
  section_title: string;
  page_start: number;
  page_end: number;
  char_start: number;
  char_end: number;
  score: number;
  rrf_score: number;
  sparse_rank: number | null;
  dense_rank: number | null;
  sparse_score: number | null;
  dense_score: number | null;
  rerank_score: number | null;
}

export interface Citation {
  number: number;
  chunk_id: number;
  document_id: number;
  filename: string;
  document_title: string;
  section_title: string;
  page_start: number;
  page_end: number;
  char_start: number;
  char_end: number;
  text: string;
  highlights: Span[];
  support: number | null;
}

export interface SentenceGrounding {
  text: string;
  citations: number[];
  support: number;
  label: "supported" | "partial" | "unsupported";
}

export interface QueryResponse {
  query_id: number;
  question: string;
  answer: string;
  abstained: boolean;
  citations: Citation[];
  retrieved: SearchHit[];
  grounding: { score: number | null; citation_coverage: number | null; sentences: SentenceGrounding[] };
  llm: { provider: string; model: string; fallback_reason: string | null; invalid_citations: number[] };
  latency: { retrieval_ms: number; generation_ms: number; total_ms: number; breakdown: Record<string, number> };
}

export interface ChunkContext {
  chunk: {
    id: number;
    document_id: number;
    chunk_index: number;
    text: string;
    section_title: string;
    page_start: number;
    page_end: number;
    char_start: number;
    char_end: number;
    token_count: number;
  };
  document: DocumentInfo;
  context_start: number;
  before: string;
  after: string;
}

export interface QueryLog {
  id: number;
  question: string;
  mode: string;
  top_k: number;
  provider: string;
  num_results: number;
  retrieval_ms: number;
  generation_ms: number;
  total_ms: number;
  grounding_score: number | null;
  abstained: boolean;
  retrieved_chunk_ids: number[];
  cited_chunk_ids: number[];
  relevant_chunk_ids: number[] | null;
  precision_at_k: number | null;
  created_at: string;
}

export interface LatencyStats {
  mean: number | null;
  p50: number | null;
  p95: number | null;
}

export interface ModeMetrics {
  hit_rate: number;
  mrr: number;
  precision: number;
  recall: number;
  ndcg: number;
  latency_ms_p50: number;
  latency_ms_p95: number;
}

export interface BenchmarkResults {
  k: number;
  num_questions: number;
  num_documents: number;
  num_chunks: number;
  embedder: string;
  modes: Record<string, ModeMetrics>;
  by_type: Record<string, Record<string, number>>;
  generation: { answer_rate: number; citation_precision: number; mean_grounding: number };
  duration_s: number;
  created_at?: string;
}

export interface MetricsSummary {
  documents: number;
  chunks: number;
  total_queries: number;
  k: number;
  retrieval_latency_ms: LatencyStats;
  generation_latency_ms: LatencyStats;
  total_latency_ms: LatencyStats;
  mean_grounding: number | null;
  abstention_rate: number | null;
  judged_queries: number;
  online_precision_at_k: number | null;
  online_hit_rate: number | null;
  latency_series: { id: number; retrieval_ms: number; generation_ms: number; total_ms: number }[];
  latest_eval: BenchmarkResults | null;
}

export interface AppConfig {
  embedder: string;
  llm_mode: string;
  effective_llm: string;
  llm_model: string;
  chunk_size: number;
  chunk_overlap: number;
  rrf_k: number;
  default_top_k: number;
  max_upload_mb: number;
}
