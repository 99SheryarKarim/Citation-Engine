# Hybrid Document Q&A & Citation Engine

Ask questions about your own PDF, Markdown and text files and get answers in which **every sentence carries an inline citation** (`[1]`, `[2]`) that resolves to an exact passage, page number and character range in the source document. Retrieval fuses **BM25 (SQLite FTS5)** with **dense vector search** using **Reciprocal Rank Fusion**, and every answer is scored for **grounding** against the passages it cites.

The whole system, including the test suite and the evaluation benchmark, runs **offline with no API keys**: a deterministic extractive generator and a hashing-trick embedder stand in for the LLM and the neural encoder. Set `OPENAI_API_KEY` (or point `OPENAI_BASE_URL` at any OpenAI-compatible server) to use a language model; install `requirements-ml.txt` to use sentence-transformers embeddings.

| | |
|---|---|
| Backend | FastAPI, Python 3.11+, SQLite + FTS5, NumPy, pypdf |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS |
| Retrieval | BM25 + dense vectors, fused with RRF; optional cross-encoder re-ranking |
| Generation | Any OpenAI-compatible chat API, or the offline extractive fallback |
| Quality | 97 pytest tests; benchmark with Hit Rate@k, MRR, Precision@k, Recall@k, nDCG@k |
| Deployment | Docker Compose (FastAPI + nginx) |

A formal write-up (design, method, results, limitations) is in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

---

## Quick start

### Docker (recommended)

```bash
cp .env.example .env          # optional: add OPENAI_API_KEY
docker compose up --build -d
```

Open **http://localhost:8080**. The API is also exposed on http://localhost:8000 (interactive docs at `/docs`). The bundled sample documents are loaded on first start; set `SEED_SAMPLE_DATA=false` to start empty. Build with `INSTALL_ML=true docker compose up --build` to include sentence-transformers (CPU PyTorch, a much larger image).

### Local development

Requirements: Python 3.11+, Node.js 20+.

```bash
make install        # backend dev deps + frontend deps
make seed           # load the six sample documents (optional)
make api            # FastAPI on :8000 (terminal 1)
make ui             # Vite on :5173, proxies /api -> :8000 (terminal 2)
```

Then open **http://localhost:5173**.

### Tests and evaluation

```bash
make test           # cd backend && python -m pytest       -> 97 passed
make eval           # cd backend && python eval/run_eval.py --min-hit-rate 0.9
```

---

## Architecture

```mermaid
flowchart LR
    subgraph Browser["React + TypeScript UI"]
        DS[Document sidebar]
        CH[Chat with citation badges]
        SI[Source inspector<br/>highlighted passage]
        EV[Evaluation dashboard]
    end

    subgraph API["FastAPI"]
        UP["/api/documents"]
        Q["/api/query"]
        S["/api/search"]
        M["/api/metrics, /api/eval"]
    end

    subgraph Ingest["Ingestion pipeline"]
        P["Parse<br/>PDF / MD / TXT<br/>pages + headings"] --> C["Recursive chunker<br/>exact char offsets"] --> E["Embed"]
    end

    subgraph Store["SQLite (WAL)"]
        D[(documents + pages)]
        K[(chunks + embeddings)]
        F[(FTS5 index<br/>porter, unicode61)]
        L[(query_logs, eval_runs)]
    end

    subgraph Retrieve["Hybrid retrieval"]
        B["BM25 via FTS5"] --> R["Reciprocal Rank Fusion"]
        V["Dense cosine<br/>(in-memory matrix)"] --> R
        R --> RR["Optional cross-encoder"]
    end

    subgraph Gen["Grounded generation"]
        G1["OpenAI-compatible LLM"] --> PP["Citation validation<br/>+ renumbering"]
        G2["Offline extractive<br/>fallback"] --> PP
        PP --> GS["Grounding score<br/>+ evidence spans"]
    end

    DS --> UP --> P
    E --> K
    K -. triggers .-> F
    CH --> Q --> Retrieve
    B --- F
    V --- K
    RR --> Gen
    GS --> Q
    Q --> L
    SI --> UP
    EV --> M --> L
```

A query flows through four stages:

1. **Retrieve candidates.** The question goes to FTS5 (BM25) and to the dense index in parallel; each returns its top `CANDIDATE_POOL` (default 40) chunk ids.
2. **Fuse.** The two rankings are merged with RRF (below). Each hit keeps its rank in each list, which the UI shows.
3. **Generate.** The top-k chunks are numbered `[1]..[k]` in a prompt that requires a citation on every sentence. Without an API key, the extractive generator selects the best-covering sentences instead.
4. **Verify.** Citations to non-existent passages are removed, the rest are renumbered by order of appearance, and each answer sentence is scored against the passages it cites. The best-matching sentence in each cited passage becomes the highlight shown in the inspector.

### Reciprocal Rank Fusion

For ranked lists $R_1, \dots, R_m$ (here: BM25 and dense), the fused score of chunk $d$ is

$$
\mathrm{RRF}(d) \;=\; \sum_{i=1}^{m} \frac{w_i}{k + \mathrm{rank}_i(d)}
$$

where $\mathrm{rank}_i(d)$ is the 1-based rank of $d$ in $R_i$ (the term is 0 if $d$ is absent), $k$ is a smoothing constant (`RRF_K`, default 60) and $w_i$ are optional per-retriever weights (`SPARSE_WEIGHT`, `DENSE_WEIGHT`, default 1). RRF uses only ranks, so it needs no calibration between BM25 scores (unbounded) and cosine similarities (in $[-1, 1]$). The score shown in the UI is normalised by its maximum $\sum_i w_i / (k+1)$, reached by a chunk ranked first by every retriever. Ties are broken by best individual rank, then by the number of lists containing the item, then by id, so results are deterministic. See [`backend/app/retrieval/fusion.py`](backend/app/retrieval/fusion.py).

### Grounding score

For an answer sentence $s$ with content-stem set $T(s)$ that cites chunks $C(s)$:

$$
\mathrm{support}(s) = \max_{c \in C(s)} \frac{|T(s) \cap T(c)|}{|T(s)|} \quad(0 \text{ if } C(s)=\varnothing), \qquad
\mathrm{grounding} = \frac{1}{|S|}\sum_{s \in S}\mathrm{support}(s)
$$

over sentences with at least three content terms. **Citation coverage** is the share of those sentences with at least one valid citation. This is a lexical, reference-free proxy: cheap, deterministic and explainable, but it cannot detect a contradiction phrased with the same words. It is a ceiling of 1.0 for extractive answers by construction; its value lies in auditing LLM answers. See the technical report, section 3.6.

---

## Retrieval results (bundled benchmark)

36 hand-labelled questions (20 keyword-matching, 16 paraphrased) over 6 documents (52 chunks of up to 800 characters). A chunk counts as relevant if it comes from the gold document and contains a gold evidence phrase, a definition that does not depend on how documents are chunked.

| Embedder | Retriever | Hit@1 | Hit@5 | MRR@5 | nDCG@5 | Median latency |
|---|---|---|---|---|---|---|
| Hashing (offline default) | BM25 | **0.861** | **1.000** | **0.912** | **0.934** | 0.8 ms |
| | Dense | 0.694 | 0.917 | 0.783 | 0.817 | 0.8 ms |
| | Hybrid RRF | 0.806 | **1.000** | 0.881 | 0.910 | 1.0 ms |
| MiniLM-L6-v2 | BM25 | 0.861 | **1.000** | 0.912 | 0.934 | 0.7 ms |
| | Dense | 0.833 | **1.000** | 0.905 | 0.929 | 10.0 ms |
| | Hybrid RRF | **0.917** | **1.000** | **0.954** | **0.966** | 10.5 ms |

With a neural encoder, hybrid fusion ranks best on every metric (paraphrased questions, Hit@1: 0.81 vs 0.69 for either retriever alone). With the offline hashing encoder, which is essentially a fuzzy lexical model, BM25 alone is slightly better than fusion. On 36 questions the MiniLM hybrid's MRR gains are directional rather than significant (paired bootstrap 95% CIs cross zero); the report discusses this. Reproduce with `python eval/run_eval.py` and `python eval/run_ablations.py`.

Example output of `make eval`:

```
mode        Hit@5      MRR      P@5      R@5   nDCG@5   p50 ms   p95 ms
-----------------------------------------------------------------------
sparse      1.000    0.912    0.200    1.000    0.934     0.76     0.88
dense       0.917    0.783    0.183    0.917    0.817     0.75     0.84
hybrid      1.000    0.881    0.200    1.000    0.910     1.02     1.17
```

Precision@5 tops out near 0.2 because most questions have exactly one relevant chunk.

---

## API reference

Base path `/api`. Interactive OpenAPI documentation is served at `/docs`.

### Documents

| Method | Path | Description |
|---|---|---|
| `POST` | `/documents` | Upload one file (`multipart/form-data`, field `file`). Parses, chunks, embeds and indexes synchronously. `201` with the document and per-stage timings. Errors: `409` duplicate (body includes `document_id`), `413` too large, `415` unsupported type, `422` empty or unreadable. |
| `GET` | `/documents` | List documents. |
| `GET` | `/documents/{id}` | One document. |
| `DELETE` | `/documents/{id}` | Remove a document, its chunks and its index entries. `204`. |
| `GET` | `/documents/{id}/chunks?offset=&limit=` | Chunks with page range, section title and character offsets. |
| `GET` | `/chunks/{id}?context=600` | A chunk plus the surrounding document text, for the source inspector. |

### Question answering

**`POST /search`** runs retrieval only.

```json
{ "query": "error code E12", "top_k": 5, "mode": "hybrid", "document_ids": null }
```

Each result carries `rank`, `chunk_id`, `filename`, `page_start`, `page_end`, `section_title`, `char_start`, `char_end`, `text`, `score` (normalised RRF), `rrf_score`, `sparse_rank`, `dense_rank`, `sparse_score` (BM25) and `dense_score` (cosine). `mode` is `hybrid`, `sparse` or `dense`.

**`POST /query`** retrieves, generates, verifies and logs.

```json
{ "question": "How long are daily backups retained?", "top_k": 5, "mode": "hybrid",
  "document_ids": null, "llm_mode": "auto" }
```

```json
{
  "query_id": 22,
  "answer": "Encrypted backups are taken daily and retained for 35 days [1].",
  "abstained": false,
  "citations": [{
    "number": 1, "chunk_id": 12, "filename": "data_retention_policy.txt",
    "page_start": 1, "page_end": 1, "section_title": "4. Backups",
    "char_start": 1411, "char_end": 1677,
    "highlights": [{ "start": 1423, "end": 1482 }], "support": 1.0, "text": "..."
  }],
  "retrieved": [ "... same shape as /search results ..." ],
  "grounding": { "score": 1.0, "citation_coverage": 1.0,
                 "sentences": [{ "text": "...", "citations": [1], "support": 1.0, "label": "supported" }] },
  "llm": { "provider": "extractive", "model": "extractive-v1", "fallback_reason": null, "invalid_citations": [] },
  "latency": { "retrieval_ms": 1.69, "generation_ms": 1.15, "total_ms": 2.85,
               "breakdown": { "sparse_ms": 0.31, "dense_ms": 0.41, "fusion_ms": 0.10, "total_ms": 0.82 } }
}
```

`highlights` are offsets into the full document text, so `document[start:end]` is exactly the supporting sentence. `llm_mode` is `auto` (LLM if a key is configured), `openai` or `extractive`; when the LLM is unavailable or fails, the response uses the extractive generator and says why in `fallback_reason`. When nothing in the context answers the question, `abstained` is `true` and `citations` is empty.

### Evaluation and analytics

| Method | Path | Description |
|---|---|---|
| `GET` | `/queries?limit=50` | Query log: timings, grounding, retrieved and cited chunk ids, judgements. |
| `POST` | `/queries/{id}/feedback` | `{"relevant_chunk_ids": [..]}`, the retrieved chunks the user judged relevant. Feeds online precision@k. |
| `GET` | `/metrics/summary?k=5` | Counts, latency mean/p50/p95, mean grounding, abstention rate, online precision@k and hit rate, recent latency series, latest benchmark. |
| `POST` | `/eval/run` | `{"k": 5}`. Runs the bundled benchmark in an isolated temporary index and stores the result. |
| `GET` | `/eval/runs?limit=10` | Previous benchmark runs. |
| `GET` | `/health`, `/config` | Liveness and the active configuration. |

---

## Configuration

All settings are environment variables (or `.env` in `backend/` or the project root for Docker). See [`.env.example`](.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_PATH` | `backend/data/rag.db` | SQLite file. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Maximum chunk length and target overlap, in characters. |
| `MAX_UPLOAD_MB` | `25` | Upload limit. |
| `EMBEDDING_BACKEND` | `hashing` | `hashing` (offline) or `sentence-transformers`. Changing it re-embeds existing chunks at startup. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model for the neural backend. |
| `HASHING_DIM` | `768` | Dimension of the hashing embedder. |
| `RRF_K` | `60` | RRF smoothing constant. |
| `SPARSE_WEIGHT` / `DENSE_WEIGHT` | `1.0` / `1.0` | RRF weights. |
| `CANDIDATE_POOL` | `40` | Candidates taken from each retriever before fusion. |
| `RERANKER` | `none` | `cross-encoder` re-ranks fused candidates (needs `requirements-ml.txt`). |
| `LLM_MODE` | `auto` | `auto`, `openai` or `extractive`. |
| `OPENAI_API_KEY` | (empty) | Enables the LLM path. |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint (vLLM, Ollama, LM Studio, OpenRouter, Azure gateways). |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model name. |
| `EXTRACTIVE_MIN_COVERAGE` | `0.3` | Abstention threshold of the offline generator. |
| `CORS_ORIGINS` | localhost ports | Comma-separated allowed origins. |

Using a local model through Ollama, for example:

```bash
OPENAI_API_KEY=ollama OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_MODEL=llama3.1 make api
```

---

## Project structure

```
hybrid-rag-citation-engine/
├── backend/
│   ├── app/
│   │   ├── main.py               # app factory, /health, /config
│   │   ├── config.py             # pydantic-settings
│   │   ├── database.py           # schema, FTS5 triggers, connection handling
│   │   ├── text.py               # tokeniser, stemmer, sentence spans
│   │   ├── api/                  # documents, qa, analytics routers
│   │   ├── ingestion/            # parsers, recursive chunker, pipeline
│   │   ├── retrieval/            # sparse (FTS5), dense, embeddings, fusion (RRF), hybrid, reranker
│   │   ├── llm/                  # prompts, OpenAI-compatible provider, extractive, grounding, generator
│   │   ├── evaluation/           # IR metrics, benchmark runner
│   │   └── utils/simple_pdf.py   # tiny PDF writer for fixtures and the sample PDF
│   ├── eval/
│   │   ├── dataset/docs/         # 6 sample documents (md, txt, multi-page pdf)
│   │   ├── dataset/qa.jsonl      # 36 labelled questions
│   │   ├── run_eval.py           # Hit Rate@k, MRR, P@k, R@k, nDCG@k
│   │   ├── run_ablations.py      # experiments in the technical report
│   │   └── results/reference_ablations.json
│   ├── scripts/seed.py
│   ├── tests/                    # 97 tests
│   ├── Dockerfile
│   └── requirements*.txt
├── frontend/
│   ├── src/components/           # DocumentSidebar, ChatPanel, AnswerText, SourceInspector, EvalDashboard, ...
│   ├── Dockerfile, nginx.conf
│   └── package.json
├── docs/TECHNICAL_REPORT.md
├── docker-compose.yml
├── Makefile
└── .env.example
```

## Using the interface

- **Documents** (left): drag files in or choose **Add documents**. Tick documents to limit a question to them; with none ticked, every document is searched.
- **Ask** (centre): choose the retriever, the number of passages and how the answer is produced. Select a numbered badge in an answer, or a source below it, to open that passage. **Show all retrieved passages** lists every candidate with its BM25 rank, vector rank and fused score; tick the relevant ones and save to contribute to precision@k.
- **Source** (right): the cited passage in its surrounding text, with the supporting sentence marked. On narrow screens it opens as a panel; press Esc to close.
- **Evaluation** (tab): run the benchmark, compare retrievers by question type, and review latency, grounding and the query log.

## Limitations

- The default offline embedder is a hashing-trick model and does not capture meaning; install the ML extras for semantic retrieval.
- Scanned PDFs without a text layer are rejected (no OCR). Tables and multi-column layouts are extracted as plain text in reading order chosen by pypdf.
- Dense search is exact (brute force), fine for tens of thousands of chunks; very large corpora would need an ANN index.
- The grounding score is lexical; see the technical report for what it can and cannot detect.

## License

MIT.
