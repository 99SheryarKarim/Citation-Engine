import type {
  AppConfig,
  BenchmarkResults,
  ChunkContext,
  DocumentInfo,
  LLMMode,
  MetricsSummary,
  QueryLog,
  QueryResponse,
  RetrievalMode,
} from "./types";

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError("Can't reach the API server. Check that the backend is running on port 8000.", 0);
  }
  if (!res.ok) {
    let message = `Request failed (HTTP ${res.status})`;
    try {
      const body = await res.json();
      const detail = body?.detail;
      if (typeof detail === "string") message = detail;
      else if (detail?.message) message = detail.message;
      else if (Array.isArray(detail) && detail[0]?.msg) message = detail[0].msg;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(message, res.status);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  config: () => request<AppConfig>("/api/config"),
  listDocuments: () => request<DocumentInfo[]>("/api/documents"),
  uploadDocument: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<DocumentInfo>("/api/documents", { method: "POST", body: form });
  },
  deleteDocument: (id: number) => request<void>(`/api/documents/${id}`, { method: "DELETE" }),
  query: (body: {
    question: string;
    top_k: number;
    mode: RetrievalMode;
    document_ids?: number[];
    llm_mode?: LLMMode;
  }) => request<QueryResponse>("/api/query", json(body)),
  chunk: (id: number, context = 500) => request<ChunkContext>(`/api/chunks/${id}?context=${context}`),
  feedback: (queryId: number, relevant: number[]) =>
    request<QueryLog>(`/api/queries/${queryId}/feedback`, json({ relevant_chunk_ids: relevant })),
  queries: (limit = 50) => request<QueryLog[]>(`/api/queries?limit=${limit}`),
  metrics: (k = 5) => request<MetricsSummary>(`/api/metrics/summary?k=${k}`),
  runEval: (k = 5) =>
    request<{ id: number; k: number; created_at: string; results: BenchmarkResults }>("/api/eval/run", json({ k })),
};
