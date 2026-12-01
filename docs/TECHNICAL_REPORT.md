# A Hybrid Retrieval and Citation-Grounded Question Answering Engine for Personal Document Collections

**Technical Report**, MSc Computer Science project

---

## Abstract

Retrieval-augmented generation (RAG) lets a language model answer questions about documents it was never trained on, but answers are only trustworthy if a reader can check them. This report describes the design, implementation and evaluation of a document question-answering system whose answers carry sentence-level inline citations that resolve to exact character ranges and page numbers in the source files. Retrieval combines Okapi BM25, implemented with SQLite FTS5, and dense vector similarity, fused with Reciprocal Rank Fusion (RRF). Generation uses any OpenAI-compatible chat model, with a deterministic extractive fallback so that the whole system, its 97 automated tests and its benchmark run without network access or API keys. Every answer is post-processed to validate and renumber citations and is scored with a lexical grounding measure that also locates the supporting sentence for display.

On a purpose-built benchmark of 36 labelled questions over six heterogeneous documents, hybrid retrieval with a MiniLM sentence encoder achieved the best score on every ranking metric (Hit@1 0.917, MRR@5 0.954, nDCG@5 0.966), against 0.861 / 0.912 / 0.934 for BM25 and 0.833 / 0.905 / 0.929 for dense retrieval alone; the gain was concentrated on paraphrased questions (Hit@1 0.81 versus 0.69). With a dependency-free hashing-trick encoder, fusion did not beat BM25. A paired bootstrap shows the MiniLM improvements to be directional rather than statistically significant at this sample size. The offline extractive generator abstains on all ten off-topic probes and attains 93% citation precision on answered benchmark questions. Hybrid query latency stays near 10 ms at 17,600 chunks on a single CPU core.

---

## Contents

1. Introduction
2. Background and related work
3. System design
4. Implementation
5. Evaluation methodology
6. Results
7. Discussion
8. Limitations and threats to validity
9. Future work
10. Conclusion
11. References
12. Appendices

---

## 1. Introduction

### 1.1 Motivation

Large language models (LLMs) produce fluent answers but may state things that are false or unsupported, a behaviour usually called hallucination. Retrieval-augmented generation [Lewis et al., 2020] reduces this by conditioning the model on passages retrieved from a trusted corpus, but it does not remove it: the model may still ignore, misread or embellish the passages. For a user working with their own policies, manuals or papers, the practical question is not "is the model right?" but "can I verify this quickly?". That requires every claim to point to the exact passage that supports it.

Two technical problems stand between a RAG prototype and that goal. First, retrieval must find the right passage for both keyword-like queries ("error code E12") and paraphrased ones ("how heavy is the unit?"), which favour lexical and semantic matching respectively. Second, citations must be precise, machine-checkable references rather than decorative footnotes.

### 1.2 Aims and objectives

The project's aim was to build a production-quality, self-contained system for grounded question answering over user-supplied PDF, Markdown and text files. The objectives were:

- **O1 Ingestion.** Parse the three formats, preserving page numbers and section titles, and split text into chunks with configurable size and overlap whose positions in the source are exact.
- **O2 Hybrid retrieval.** Combine sparse lexical (BM25) and dense vector search with Reciprocal Rank Fusion, returning scored chunks with their source offsets.
- **O3 Grounded generation.** Support OpenAI-compatible LLMs and an offline fallback; enforce inline citations mapped to chunks and pages; compute a grounding score.
- **O4 Interface.** Provide a web interface for managing documents, asking questions, inspecting the exact cited passage and viewing evaluation metrics.
- **O5 Evaluation.** Provide an automated test suite and a reproducible retrieval benchmark reporting Hit Rate@k and MRR.
- **O6 Deployment.** Package the system with Docker so that it runs without paid services.

### 1.3 Contributions

1. An offset-preserving, structure-aware recursive chunker in which every chunk is a contiguous slice of the normalised document text, so citations can be resolved to exact character ranges and pages (Section 3.3).
2. A hybrid retriever over a single SQLite file: FTS5 BM25 kept consistent by triggers, an in-memory dense matrix invalidated by a corpus version counter, and deterministic weighted RRF (Sections 3.4 and 3.5).
3. A citation post-processor and lexical grounding score that validates and renumbers model citations and identifies the supporting sentence in each cited chunk for highlighting (Section 3.6).
4. A deterministic extractive answerer with abstention, enabling fully offline operation and reproducible tests (Section 3.7).
5. A chunking-invariant relevance protocol and benchmark, with ablations over encoders, cut-offs, the RRF constant, chunk size and the abstention threshold, and paired bootstrap confidence intervals (Sections 5 and 6).

### 1.4 Report structure

Section 2 reviews the relevant literature. Section 3 presents the design and Section 4 the implementation. Section 5 describes the evaluation method and Section 6 the results, which Section 7 discusses. Section 8 covers limitations and threats to validity, Section 9 future work and Section 10 concludes.

---

## 2. Background and related work

### 2.1 Sparse lexical retrieval

The Okapi BM25 function [Robertson and Zaragoza, 2009] scores a document $D$ for query $Q$ as

$$
\mathrm{BM25}(D, Q) = \sum_{t \in Q} \mathrm{IDF}(t)\,\frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b\,\frac{|D|}{\mathrm{avgdl}}\right)}
$$

where $f(t,D)$ is the term frequency, $|D|$ the document length, avgdl the mean length, and $k_1$ and $b$ control term-frequency saturation and length normalisation. SQLite's FTS5 extension implements BM25 with $k_1 = 1.2$ and $b = 0.75$ over an inverted index, and supports per-column weights. BM25 is strong on exact terms, names, codes and numbers, and remains a hard baseline for neural methods on out-of-domain data [Thakur et al., 2021]. Its weakness is vocabulary mismatch: it cannot match "heavy" to "weight" or "airflow" to "ventilation".

### 2.2 Dense retrieval

Dense retrievers encode queries and passages into a shared vector space and rank by inner product or cosine similarity. Dense Passage Retrieval [Karpukhin et al., 2020] showed that a trained bi-encoder can outperform BM25 on open-domain QA. Sentence-BERT [Reimers and Gurevych, 2019] made sentence embeddings practical, and distilled models such as MiniLM [Wang et al., 2020] give compact encoders (all-MiniLM-L6-v2: 6 layers, 384 dimensions) suitable for CPU inference. Dense models handle paraphrase well but can miss rare exact tokens, such as product codes, that BM25 handles trivially.

A dependency-free alternative is the hashing trick [Weinberger et al., 2009], which maps sparse features into a fixed-dimensional vector through a hash function. With sub-word character n-grams it gives fuzzy matching across inflections and spelling variants, but it carries no learned semantics.

### 2.3 Rank fusion and hybrid search

Because sparse and dense retrievers make different errors, combining them often helps. Score-level fusion (e.g. a weighted sum of normalised scores) requires calibrating incomparable score distributions. Reciprocal Rank Fusion [Cormack, Clarke and Buettcher, 2009] avoids this by using ranks only:

$$
\mathrm{RRF}(d) = \sum_{i=1}^{m} \frac{1}{k + \mathrm{rank}_i(d)}
$$

with $k = 60$ found to work well across TREC collections. The constant $k$ controls how much the top ranks dominate: as $k \to 0$ the first-ranked items of each list dominate; as $k$ grows, items found by many lists are favoured. RRF is now the default fusion method in several search engines' hybrid modes.

### 2.4 Re-ranking

A cross-encoder reads the query and passage together and outputs a relevance score [Nogueira and Cho, 2019]. It is more accurate than a bi-encoder but too slow to apply to a whole corpus, so it is used to re-rank a short candidate list. This system supports an optional cross-encoder stage after fusion.

### 2.5 Retrieval-augmented generation and attribution

RAG [Lewis et al., 2020] conditions generation on retrieved passages. Work on attribution asks whether generated statements are supported by sources: Rashkin et al. [2021] define *attributable to identified sources* (AIS) and evaluate it with human annotators; Gao et al. [2023] benchmark LLMs that generate text with citations (ALCE), measuring citation recall and precision with an NLI model; Liu et al. [2023] found that a substantial share of sentences produced by commercial generative search engines were unsupported by their citations. Reference-free RAG evaluation frameworks such as RAGAS [Es et al., 2023] use an LLM to judge faithfulness. These approaches are more semantically capable than the lexical measure used here, but depend on a second model; Section 3.6 explains the trade-off made in this project.

### 2.6 Retrieval evaluation metrics

For a query with a ranked result list and binary relevance labels:

- **Hit Rate@k** is 1 if any of the top $k$ results is relevant.
- **Reciprocal rank** is $1/r$ where $r$ is the rank of the first relevant result (0 if none in the top $k$); its mean over queries is **MRR** [Voorhees, 1999].
- **Precision@k** is the fraction of the top $k$ that is relevant; **Recall@k** is the fraction of all relevant items found in the top $k$.
- **nDCG@k** [Järvelin and Kekäläinen, 2002] discounts each relevant result by $1/\log_2(\mathrm{rank}+1)$ and normalises by the ideal ordering.

---

## 3. System design

### 3.1 Requirements

Functional requirements follow from objectives O1 to O6. The main non-functional requirements were: **verifiability** (every citation resolves to an exact span), **offline operability** (no external service needed for any feature or test), **determinism** (identical inputs give identical rankings and extractive answers), **low latency** (interactive response on a laptop CPU), **portability** (a single SQLite file, a Docker Compose stack) and **replaceability** (encoders, LLMs and the vector index behind narrow interfaces).

### 3.2 Architecture

The system is a three-tier web application (Figure 1). A React single-page application talks to a FastAPI service over a JSON API. The service is organised into an ingestion pipeline, a hybrid retriever, a generation layer and an evaluation layer, sharing one SQLite database.

```mermaid
flowchart TB
    UI["React UI<br/>documents | chat | source inspector | evaluation"] -->|JSON over HTTP| API["FastAPI routers<br/>documents, qa, analytics"]
    API --> ING["Ingestion<br/>parse -> chunk -> embed -> store"]
    API --> RET["Hybrid retriever<br/>BM25 + dense -> RRF -> (re-rank)"]
    API --> GEN["Generator<br/>LLM or extractive -> citation check -> grounding"]
    API --> EVA["Evaluation<br/>metrics, benchmark, query log"]
    ING --> DB[("SQLite<br/>documents, pages, chunks + vectors,<br/>FTS5 index, query_logs, eval_runs")]
    RET --> DB
    EVA --> DB
```

*Figure 1. Component architecture.*

A single relational store was chosen over a separate vector database because it makes ingestion and deletion transactional across the text, the lexical index and the vectors, simplifies deployment to one file, and is adequate for the target scale (tens of thousands of chunks; Section 6.7).

### 3.3 Ingestion and chunking

**Parsing.** Each format is converted to a single normalised text string together with *page spans* and *section headings*, both expressed as character offsets into that string. Normalisation (newline unification, trailing-space removal, collapsing three or more newlines to two) is applied *before* offsets are computed, so offsets refer to exactly the text that is stored. For PDFs, pages are extracted with pypdf and joined with a blank line, recording each page's span. Markdown headings are taken from ATX (`#`) and Setext syntax, ignoring fenced code blocks. For PDF and plain text, a heuristic detects headings: numbered lines ("2.3 Results") with title-cased words, short all-capitals lines, Setext underlines, and short title-cased lines between a blank line and content. The numbered rule does not require a preceding blank line because pypdf discards blank lines.

**Chunking.** The chunker (Algorithm 1) has three properties: chunks never cross a section boundary; chunk boundaries fall at the coarsest available separator; and every chunk is the contiguous slice `text[char_start:char_end]`.

```
Algorithm 1  Structure-aware recursive chunking
Input: text T, section offsets S, max size N, overlap O
1  boundaries <- {0, |T|} ∪ S
2  units <- [];  hard <- {}
3  for each consecutive (a, b) in boundaries:
4      hard <- hard ∪ {len(units)}               # first unit of a section
5      units <- units ++ SPLIT(T, a, b, level=0)
6  i <- 0
7  while i < len(units):
8      j <- i; extend j while j+1 ∉ hard and units[j+1].end − units[i].start ≤ N
9      emit chunk T[units[i].start : units[j].end]
10     next <- j+1
11     if O > 0 and j+1 ∉ hard:
12         next <- smallest k in (i, j] with units[j].end − units[k].start ≤ O
13                 and units[j+1].end − units[k].start ≤ N   (else j+1)
14     i <- next

SPLIT(T, a, b, level): trim whitespace; if b − a ≤ N return [(a, b)];
   if level = 4 return fixed windows of N characters;
   split on separator[level] ∈ {blank line, newline, sentence end, whitespace}
   and recurse on each piece with level+1
```

Overlap is *unit-aligned*: the next chunk starts at the earliest trailing unit (usually a sentence) of the previous chunk that lies within $O$ characters of its end, so overlaps never begin mid-sentence. The second condition on line 13 guarantees forward progress: the new chunk must be able to include unit $j+1$, which rules out a sequence of ever-smaller redundant chunks. Each chunk records its page range (by binary search over page starts), its section title (the last heading at or before its start) and a token count.

**Embedding and storage.** Chunks are embedded with their section title prepended, giving the encoder local context. The document row, page spans and chunks (with vectors stored as float32 blobs) are written in one transaction; FTS5 is updated by triggers on the chunks table. Uploads are de-duplicated by SHA-256.

### 3.4 Retrieval

**Sparse.** The FTS5 table uses the `porter unicode61 remove_diacritics 2` tokeniser over the chunk text and section title, with column weights 1.0 and 0.5. User queries are never passed to FTS5 verbatim: they are tokenised, stopwords and single characters removed, and each term double-quoted and joined with `OR`. Quoting neutralises FTS5 operators (`AND`, `NEAR`, `*`, `:`, parentheses, quotes), so arbitrary input cannot cause syntax errors; `OR` gives BM25 its usual disjunctive behaviour.

**Dense.** Two encoders implement one interface. The default `HashingEmbedder` extracts stemmed unigrams (weight 1.0), adjacent bigrams (0.6) and character 3- and 4-grams of each word (0.5, shared equally among a word's n-grams), applies sub-linear term frequency $1 + \ln(\mathrm{tf})$, hashes each feature with BLAKE2b into 768 signed buckets and L2-normalises. A sentence-transformers encoder (all-MiniLM-L6-v2 by default) is used when installed. Search is exact: the embedding matrix is held in memory and a query costs one matrix-vector product followed by `argpartition`. The matrix is reloaded only when a `corpus_version` counter in the database changes, which every ingestion and deletion increments; this keeps several workers consistent without inter-process messaging. If the configured encoder differs from the one recorded in the database, all chunks are re-embedded at startup.

### 3.5 Fusion

The system implements weighted RRF,

$$
\mathrm{RRF}(d) = \sum_{i \in \{\text{sparse},\,\text{dense}\}} \frac{w_i}{k + \mathrm{rank}_i(d)}, \qquad k = 60,\; w_i = 1,
$$

over the top 40 candidates of each retriever. Duplicates within a list count once, at their best rank. Ties are broken by best individual rank, then by the number of lists containing the item, then by identifier, making rankings fully deterministic. The fused score is normalised for display by its upper bound $\sum_i w_i/(k+1)$. Every result keeps its per-retriever ranks and raw scores so that the interface can explain why a passage was retrieved. An optional cross-encoder re-ranks the fused candidate pool before truncation to $k$.

A worked example shows how $k$ shifts the balance between agreement and a single top rank. With $k = 60$, a chunk ranked 2nd by both retrievers scores $2/62 \approx 0.0323$, nearly twice a chunk ranked 1st by one retriever and absent from the other ($1/61 \approx 0.0164$); likewise a chunk ranked 5th and 3rd ($1/65 + 1/63 \approx 0.0313$) beats the single first place. With $k = 1$ the second comparison reverses: $1/6 + 1/4 \approx 0.417$ loses to $1/2 = 0.5$, because small $k$ lets one retriever's top result dominate. The unit tests check these cases exactly.

### 3.6 Grounded generation and citation verification

**Prompting.** The top-$k$ chunks are presented as numbered blocks, each with its file name, pages and section. The system prompt instructs the model to use only the passages, to end every sentence with bracketed passage numbers, to copy figures exactly, and to reply with a fixed token (`INSUFFICIENT_CONTEXT`) when the passages do not contain the answer. Temperature defaults to 0.

**Post-processing.** Model output is normalised before it reaches the user:

1. Grouped citations are split (`[1, 3]` becomes `[1][3]`), and citations placed after the full stop are moved before it (`claim. [1]` becomes `claim [1].`), so that each citation belongs to the sentence it follows.
2. Citations outside $1..k$ are removed and reported as `invalid_citations`. A model citing a non-existent passage is a detectable failure, so it is surfaced rather than silently repaired.
3. Remaining citations are renumbered by order of first appearance, so the reader sees `[1], [2], …` in reading order, and only cited chunks are returned as citations.

**Grounding score.** Let $T(\cdot)$ be the set of stemmed content words of a text. For an answer sentence $s$ citing chunks $C(s)$,

$$
\mathrm{support}(s) = \max_{c \in C(s)} \frac{|T(s) \cap T(c)|}{|T(s)|}, \qquad \mathrm{support}(s) = 0 \text{ if } C(s) = \varnothing,
$$

and the answer's grounding score is the mean support over sentences with at least three content words. Sentences are labelled *supported* ($\geq 0.7$), *partial* ($\geq 0.4$) or *unsupported*. Citation coverage is the fraction of such sentences with at least one valid citation. For each cited chunk the sentence with the largest term overlap (ties broken by Jaccard similarity) is recorded as the evidence span, with a second sentence added if it contributes further matched terms; these spans, translated to document offsets, are what the interface highlights.

This measure was chosen deliberately over NLI- or LLM-based faithfulness judges. It is deterministic, explainable to the user term by term, needs no second model, and runs in microseconds. It reliably catches the most common failure modes observed in RAG output: uncited sentences, citations to the wrong passage, and content imported from outside the context. Its blind spots are discussed in Section 8.

### 3.7 Offline extractive answering

When no LLM is configured, or the LLM call fails, an extractive answerer composes the answer from source sentences:

1. Sentences are taken from the retrieved chunks; headings and fragments with fewer than four content words are skipped.
2. Question terms are stemmed, and question-framing words ("how long", "what does … mean") are discarded so that they do not dilute coverage.
3. Each sentence receives an IDF-weighted coverage of the question terms, computed over the candidate sentences, and a score combining coverage, a rank prior $1/(1 + 0.12\,r)$ for the chunk's retrieval rank $r$, a small term-density bonus, and a bonus for question terms appearing in the chunk's **section title**.
4. Sentences are selected greedily (at most three, at most two per chunk, Jaccard similarity to already-selected sentences at most 0.6 to avoid repeats from overlapping chunks, score at least 55% of the best).
5. A sentence that opens with an anaphor ("This process …", "It …") is preceded by the previous sentence of the same chunk, a light coreference repair.
6. If no sentence reaches a coverage of 0.3, the system abstains.

Because it copies text verbatim, this generator cannot hallucinate, and its grounding score is 1.0 by construction. Its role is to make the complete pipeline, including the user interface and tests, usable and reproducible without a model, and to provide a conservative baseline.

### 3.8 User interface

The interface has three panes. The left pane manages documents (drag-and-drop upload with per-file status, document type, page and passage counts, two-step removal) and lets the user restrict a question to selected documents. The centre pane is the conversation: answers are set in a serif reading face with each citation rendered as a small numbered badge; beneath each answer are the grounding meter (expandable to per-sentence support), the latency, the list of cited sources, and an expandable table of every retrieved passage with its BM25 rank, vector rank and fused score, where the user can mark relevant passages. The right pane, the *source inspector*, shows the cited chunk within roughly 700 characters of surrounding text, tinted, with the evidence sentence marked by a highlighter stroke and scrolled into view. Hard-wrapped PDF lines are reflowed by replacing single newlines with spaces only after long lines, an operation that preserves string length and therefore keeps every highlight offset exact.

A second tab is the evaluation dashboard: a benchmark runner and per-retriever metric table, hit rate by question type, extractive answer statistics, live latency percentiles, mean grounding, abstention rate, online precision@k from user judgements, a stacked latency chart, and the query log. The interface supports light and dark colour schemes, keyboard focus states and narrow screens.

---

## 4. Implementation

### 4.1 Technology choices

| Layer | Choice | Rationale |
|---|---|---|
| API | FastAPI, Pydantic v2 | Typed request and response models, generated OpenAPI documentation, fast development. |
| Storage | SQLite (WAL) with FTS5 | Single file, transactional across text, index and vectors; BM25 built in. |
| Numerics | NumPy | Exact vector search as one matrix-vector product. |
| PDF | pypdf | Pure Python, per-page text extraction. |
| LLM client | httpx | One small dependency; any OpenAI-compatible endpoint. |
| Neural models (optional) | sentence-transformers | Bi-encoder and cross-encoder models with one API. |
| Frontend | React 18, TypeScript (strict), Vite, Tailwind CSS | Type-safe UI, fast builds, design tokens as CSS variables for theming. |
| Delivery | Docker, nginx | Reproducible two-container stack; nginx serves the SPA and proxies `/api`. |

### 4.2 Code organisation

The backend package `app` is split by responsibility: `ingestion/` (parsers, chunker, pipeline), `retrieval/` (sparse, dense, embeddings, fusion, hybrid, reranker), `llm/` (prompts, provider, extractive, grounding, generator), `evaluation/` (metrics, benchmark), `api/` (three routers) and shared modules for configuration, database access and text processing. A `Services` container wires these together and is attached to the application at construction, so tests create isolated applications with temporary databases through `create_app(settings)`.

### 4.3 Data model

| Table | Purpose |
|---|---|
| `documents` | File metadata, SHA-256, page and chunk counts, the normalised text. |
| `pages` | Character span of each page. |
| `chunks` | Text, section title, page range, character offsets, token count, embedding blob. |
| `chunks_fts` | FTS5 external-content index over `chunks`, maintained by insert, update and delete triggers. |
| `query_logs` | Question, retriever, provider, latencies, grounding, retrieved, cited and user-judged chunk ids. |
| `eval_runs` | Stored benchmark results. |
| `meta` | Embedding model name and corpus version counter. |

### 4.4 Engineering details

- **Deletion consistency.** Deleting a document removes its chunks explicitly first so that the FTS5 delete trigger runs for each, then the document; page rows cascade; the corpus version is bumped so the dense matrix reloads.
- **Robust uploads.** The request body is read up to the limit plus one byte, so oversized files are rejected without reading them entirely; failure classes map to specific status codes (409, 413, 415, 422), and duplicate responses include the existing document id.
- **Failure-tolerant generation.** HTTP errors, timeouts and malformed LLM responses raise a single `LLMError` that triggers the extractive fallback; the reason is returned to the client and shown in the interface.
- **Isolation of the benchmark.** The benchmark endpoint ingests the bundled dataset into a temporary database and runs in a worker thread, so it never affects user data or blocks the event loop.
- **Determinism.** Hashing uses BLAKE2b rather than Python's per-process salted `hash`, and every sort has a total tie-break order.

### 4.5 Testing

The pytest suite contains 97 tests in nine modules and runs in about two seconds:

| Module | Coverage |
|---|---|
| `test_text` | Stemming consistency across inflections and derivations, sentence spans with exact offsets, heading separation, decimals. |
| `test_parsers` | Markdown headings and code fences, plain-text heuristics, multi-page PDF page spans and headings, encoding fallback, malformed input. |
| `test_chunker` | Size bound and exact offsets across parameter grids, full coverage of non-whitespace text, overlap bounds and forward progress, hard cuts, sentence-preferring splits, section isolation, page preservation, invalid parameters. |
| `test_fusion` | Exact RRF values, per-retriever ranks, consensus versus single top rank, the effect of $k$, weights (including zero), duplicates, deterministic ties, limits, the score bound, invalid arguments. |
| `test_retrieval` | Embedder determinism and normalisation, FTS5 query sanitisation against injection, BM25 ordering, all three modes with offset checks, RRF score identity, document filters, cache refresh after ingestion, empty corpus. |
| `test_grounding` | Citation layout normalisation, renumbering and invalid-citation removal, supported versus unsupported sentences, evidence span offsets, wrong-passage citations. |
| `test_llm` | Extractive determinism, abstention, renumbering, anaphor repair; the OpenAI-compatible client against a mock transport (URL, headers, payload, context formatting), `INSUFFICIENT_CONTEXT`, HTTP failure fallback, missing key, `auto` mode. |
| `test_metrics` | Hit rate, reciprocal rank, precision, recall, nDCG, percentiles. |
| `test_api` | All endpoints end to end, including error codes, PDF page citations, highlight offsets resolving to the cited text, abstention, document filters, deletion purging both indexes, feedback validation, metrics aggregation and the benchmark endpoint. |
| `test_benchmark` | Dataset integrity, quality thresholds as a regression guard, determinism. |

The frontend is type-checked in strict mode as part of its build. The interface was reviewed with headless-browser screenshots in light and dark schemes and at a 390-pixel mobile width, which led to several fixes (Section 7.4).

---

## 5. Evaluation methodology

### 5.1 Research questions

- **RQ1.** Does RRF hybrid retrieval rank relevant passages higher than BM25 or dense retrieval alone, and does this depend on the encoder?
- **RQ2.** How does each retriever behave on keyword-matching versus paraphrased questions?
- **RQ3.** How sensitive is retrieval to the RRF constant $k$ and to chunk size?
- **RQ4.** How accurate and how cautious is the offline extractive generator?
- **RQ5.** How do ingestion throughput and query latency scale with corpus size?

### 5.2 Dataset

No public benchmark combines heterogeneous file formats, page structure and section headings at a scale suitable for a self-contained test suite, so a small dataset was built. It consists of six original documents written for this project, to rule out any memorisation by pretrained encoders:

| Document | Format | Pages | Chunks (800/120) |
|---|---|---|---|
| Raft consensus overview | Markdown | 1 | 10 |
| Corporate remote work policy | Markdown | 1 | 10 |
| Sourdough baking guide | Markdown | 1 | 8 |
| Coral reef field notes | Plain text, heuristic headings | 1 | 7 |
| Data retention standard | Plain text, numbered and Setext headings | 1 | 9 |
| Home battery manual | PDF, generated, numbered sections | 4 | 8 |

The 36 questions (six per document) are of two types, labelled before any system was run: **keyword-matching** (20), which share distinctive terms with the answer passage, and **paraphrased** (16), which deliberately use different vocabulary (e.g. "How much space must be left around the battery for airflow?" against "keep a clearance of at least 30 centimetres … to allow airflow"; "Why is my bread heavy with small holes?" against "A dense loaf with a tight crumb usually means the dough was under-fermented"). The documents act as mutual distractors.

### 5.3 Relevance protocol

Relevance judgements tied to chunk identifiers would change whenever chunking parameters change, making chunk-size ablations impossible. Instead, each question has a gold document and one or more short **evidence phrases**; a retrieved chunk is relevant if and only if it comes from the gold document and contains an evidence phrase (case- and whitespace-insensitive). Short phrases make the rule robust to line wrapping and mostly robust to chunk boundaries; Section 8.2 discusses the exception. Every question has at least one relevant chunk at every tested configuration's default, verified automatically. Recall and nDCG use the number of relevant chunks in the whole corpus as the denominator.

### 5.4 Procedure

For every configuration, the dataset is ingested into a fresh temporary database and each question is run through each retriever with no re-ranking. Metrics are averaged over questions. Latency is measured per query in-process (single CPU core, no warm-up exclusion beyond the first query). For the generator, the extractive answerer is run on the hybrid top-$k$; *answer rate* is the fraction of questions answered, and *citation precision* is the fraction of cited chunks that are relevant. To probe abstention, ten off-topic questions (e.g. "What is the capital of France?", "Who wrote Pride and Prejudice?") were also asked. Differences in MRR between retrievers were tested with a paired bootstrap over questions (10,000 resamples, percentile 95% interval) [Efron and Tibshirani, 1993]. All runs are deterministic; the scripts are `eval/run_eval.py` and `eval/run_ablations.py`.

---

## 6. Results

### 6.1 RQ1: Hybrid versus single retrievers

**Table 1.** Retrieval quality at $k = 5$ (36 questions). Best per encoder in bold.

| Encoder | Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@5 | nDCG@5 | P@5 | R@5 |
|---|---|---|---|---|---|---|---|---|
| Hashing-768 | BM25 | **0.861** | **0.944** | **1.000** | **0.912** | **0.934** | **0.200** | **1.000** |
| | Dense | 0.694 | 0.889 | 0.917 | 0.783 | 0.817 | 0.183 | 0.917 |
| | Hybrid RRF | 0.806 | 0.917 | **1.000** | 0.881 | 0.910 | **0.200** | **1.000** |
| MiniLM-L6-v2 | BM25 | 0.861 | 0.944 | **1.000** | 0.912 | 0.934 | **0.200** | **1.000** |
| | Dense | 0.833 | 0.972 | **1.000** | 0.905 | 0.929 | **0.200** | **1.000** |
| | Hybrid RRF | **0.917** | **1.000** | **1.000** | **0.954** | **0.966** | **0.200** | **1.000** |

(Hit@1 and Hit@3 are from runs with $k = 1$ and $k = 3$; ranking up to the cut-off is identical.)

With the MiniLM encoder, hybrid fusion is best on every metric: it places a relevant chunk first for 33 of 36 questions, against 31 for BM25 and 30 for dense retrieval, and in the top three for all 36. With the hashing encoder, fusion improves substantially on dense retrieval (MRR +0.097) but falls slightly below BM25 (MRR −0.031). Precision@5 is capped near 0.2 because most questions have a single relevant chunk; Hit@k, MRR and nDCG are the informative metrics here.

**Table 2.** Paired bootstrap of the MRR@5 difference (hybrid minus comparator), 95% percentile intervals.

| Encoder | Comparison | ΔMRR | 95% CI | Hybrid better / worse / tied |
|---|---|---|---|---|
| Hashing | vs BM25 | −0.032 | [−0.073, −0.001] | 0 / 4 / 32 |
| Hashing | vs Dense | +0.097 | [+0.041, +0.164] | 10 / 0 / 26 |
| MiniLM | vs BM25 | +0.042 | [−0.019, +0.111] | 4 / 1 / 31 |
| MiniLM | vs Dense | +0.049 | [−0.014, +0.118] | 5 / 2 / 29 |

The MiniLM hybrid's advantages are consistent in direction but their intervals include zero: with 36 questions, most of which every method answers correctly at rank 1, the test has little power. The hashing results are clearer: fusion reliably repairs the weak dense ranking, and reliably costs a little against BM25.

### 6.2 RQ2: Keyword-matching versus paraphrased questions

**Table 3.** Hit@1 and Hit@3 by question type.

| Encoder | Type (n) | BM25 @1 | Dense @1 | Hybrid @1 | BM25 @3 | Dense @3 | Hybrid @3 |
|---|---|---|---|---|---|---|---|
| Hashing | Keyword (20) | 1.000 | 0.800 | 0.950 | 1.000 | 1.000 | 1.000 |
| Hashing | Paraphrased (16) | 0.688 | 0.563 | 0.625 | 0.875 | 0.750 | 0.813 |
| MiniLM | Keyword (20) | 1.000 | 0.950 | 1.000 | 1.000 | 1.000 | 1.000 |
| MiniLM | Paraphrased (16) | 0.688 | 0.688 | **0.813** | 0.875 | 0.938 | **1.000** |

All differences between retrievers arise on paraphrased questions. BM25 is perfect on keyword questions at rank 1, as expected. On paraphrased questions, BM25 and MiniLM dense retrieval reach the same Hit@1 (0.688) but **fail on different questions**, which is precisely the situation in which rank fusion helps: hybrid retrieval answers 13 of 16 at rank 1 and all 16 in the top three. The hashing encoder, by contrast, fails on largely the same paraphrased questions as BM25, so fusion has little complementary signal to exploit.

### 6.3 RQ3a: Sensitivity to the RRF constant

**Table 4.** Hybrid Hit@5 / MRR@5 as $k$ varies.

| $k$ | 1 | 10 | 30 | 60 | 100 | 200 |
|---|---|---|---|---|---|---|
| Hashing | 0.944 / 0.868 | 0.972 / 0.874 | 1.000 / 0.881 | 1.000 / 0.881 | 1.000 / 0.881 | 1.000 / 0.881 |
| MiniLM | 1.000 / 0.940 | 1.000 / 0.954 | 1.000 / 0.954 | 1.000 / 0.954 | 1.000 / 0.954 | 1.000 / 0.954 |

Results are flat for $k \geq 30$ (hashing) and $k \geq 10$ (MiniLM), and degrade only at very small $k$, where a single retriever's first place dominates. With two lists of 40 candidates, once $k$ is moderately large the fused order depends mainly on rank sums, which change little with $k$. This supports the conventional default of 60 and shows that, at this scale, $k$ needs no tuning.

### 6.4 RQ3b: Sensitivity to chunk size

**Table 5.** Hit@5 / MRR@5 by maximum chunk size (overlap 15% of size).

| Size (chunks) | Hashing BM25 | Hashing Dense | Hashing Hybrid | MiniLM Dense | MiniLM Hybrid |
|---|---|---|---|---|---|
| 300 (97) | 0.889 / 0.799 | 0.833 / 0.782 | 0.861 / 0.808 | 0.944 / 0.843 | 0.944 / 0.861 |
| 500 (65) | 1.000 / 0.908 | 0.889 / 0.778 | 0.944 / 0.870 | 1.000 / 0.890 | **1.000 / 0.958** |
| 800 (52) | 1.000 / 0.912 | 0.917 / 0.783 | 1.000 / 0.881 | 1.000 / 0.905 | 1.000 / 0.954 |
| 1200 (50) | 1.000 / 0.917 | 0.917 / 0.807 | 1.000 / 0.898 | 1.000 / 0.921 | 1.000 / 0.954 |

Very small chunks (300 characters) hurt every retriever. Part of the drop is genuine (less context per chunk, more near-duplicate competitors) and part is a measurement effect: a few evidence phrases are split across chunk boundaries at this size (Section 8.2). From 500 characters upwards, results are stable. The chunk count barely changes between 800 and 1200 because the sample documents' sections are mostly shorter than 1200 characters, and chunks never cross sections. The default of 800 characters balances retrieval quality against the amount of context sent to an LLM and the precision of the highlighted region.

### 6.5 RQ4: Extractive generation

**Table 6.** Abstention threshold sweep (hashing encoder, hybrid top-5).

| Min. coverage | Answer rate | Citation precision | Off-topic answered |
|---|---|---|---|
| 0.20 | 0.889 | 0.744 | 3 / 10 |
| 0.25 | 0.861 | 0.848 | 1 / 10 |
| **0.30** | 0.750 | 0.931 | **0 / 10** |
| 0.35 | 0.722 | 0.963 | 0 / 10 |
| 0.40 | 0.639 | 0.958 | 0 / 10 |

The threshold trades coverage for caution. At 0.30, the default, the generator answers three questions in four, nine out of ten of its citations point to a relevant passage, and it declines all ten off-topic questions. Lower thresholds answer more benchmark questions but begin to answer off-topic ones from weakly related passages. The section-title bonus raised citation precision from 0.900 to 0.931 at an unchanged answer rate, and was kept at weight 0.3 (0.6 gave the same result). With the MiniLM encoder's better rankings, the answer rate at the default threshold rose to 0.806 with citation precision 0.903. As expected, the grounding score of every extractive answer was 1.0, confirming the post-processing pipeline is consistent with the generator rather than providing evidence of quality.

Qualitatively, the generator answers factual look-ups well ("How long are daily backups retained?" gives "Encrypted backups are taken daily and retained for 35 days [1]."). Its limit is questions whose best answer sentence shares few words with the question: for "How does Raft elect a new leader?" the sentence that describes the procedure ("To begin an election, a follower increments its current term …") shares only one stem with the question, so the answer assembled from higher-overlap sentences is accurate but indirect. These are exactly the cases an LLM handles, which is why the extractive generator is positioned as a fallback.

### 6.6 Latency on the benchmark

Median per-query retrieval latency on the 52-chunk benchmark was 0.7 ms for BM25 and 0.8 ms for hashing dense search; hybrid adds fusion and a row fetch for 1.0 ms. With MiniLM, query encoding dominates: about 10 ms for dense and hybrid alike. Extractive generation and grounding add 1 to 2 ms. End-to-end API responses in the interface were typically 2 to 5 ms with the offline components.

### 6.7 RQ5: Scalability

**Table 7.** Ingestion throughput and hybrid query latency (hashing encoder, single CPU core), using replicated sample documents.

| Chunks | Ingestion | Throughput | Query p50 | Query p95 |
|---|---|---|---|---|
| 440 | 0.3 s | 1,259 chunks/s | 1.4 ms | 2.1 ms |
| 4,400 | 4.2 s | 1,035 chunks/s | 3.3 ms | 5.3 ms |
| 17,600 | 15.1 s | 1,164 chunks/s | 10.3 ms | 19.3 ms |

Ingestion throughput is constant at roughly 1,100 chunks per second, dominated by the pure-Python hashing embedder. Query latency grows roughly linearly, as expected from exact vector search plus BM25 over a larger posting list, and remains well within interactive limits at 17,600 chunks, about 6.6 million characters of source text. Replicated documents are a pessimistic case for BM25 (many identical postings), so these figures are conservative.

---

## 7. Discussion

### 7.1 When does hybrid retrieval pay off?

The central finding is that RRF's benefit depends on the **complementarity** of the fused retrievers, not on fusion itself. With MiniLM, the dense retriever fails on different paraphrased questions from BM25, and fusion converts two retrievers with Hit@1 of 0.688 on paraphrases into one with 0.813. With the hashing encoder, which is itself a fuzzy lexical model, the two retrievers fail together and the weaker one pulls fused rankings slightly down. Two practical conclusions follow. First, the offline default should be understood as a functional stand-in that keeps the system self-contained, not as a semantic retriever; deployments wanting the full benefit should enable the neural encoder (a single configuration change). Second, a system designer can cheaply predict whether fusion will help by measuring the overlap of the retrievers' failures on a small labelled set, as done here.

### 7.2 The role of the grounding score

For extractive answers the score is trivially 1.0, so its value lies in auditing LLM answers, where the post-processor flags uncited sentences, citations to irrelevant passages (low term support), and citations to non-existent passages (removed and reported). It is intentionally conservative in one direction: an accurate paraphrase that uses different words from the source receives *partial* rather than *supported*. That errs towards prompting the reader to check, which suits a verification tool. Because the score is lexical, it must not be read as a measure of factual correctness (Section 8.1).

### 7.3 Design trade-offs

Using SQLite for both the inverted index and the vectors kept ingestion and deletion atomic and reduced deployment to one file, at the cost of exact vector search that scales linearly; Table 7 suggests this is comfortable up to tens of thousands of chunks. Keeping chunk boundaries contiguous in the source text made exact citation offsets trivial and made the highlight feature robust, at the cost of not being able to strip markup or repair hyphenation inside the stored text. Building an extractive fallback rather than depending on a hosted model made the system testable and free to run, at the cost of answer fluency in offline mode.

### 7.4 Lessons from iterative evaluation

Running real questions through the full pipeline exposed problems that unit tests had not. A suggested demo question was answered with an abstention, which revealed that question-framing words diluted coverage; a light stemmer did not conflate "election" with "elect" (fixed with Porter-style derivational rules and step 1b); a PDF heading without punctuation merged into the following sentence and was extracted as part of the answer (fixed by heading-aware sentence segmentation and a heading filter); and a sentence beginning "This process is known as coral bleaching" was extracted without the sentence it refers to (fixed by anaphor repair). Each fix was guarded by a regression test and measured on the benchmark before being kept; changes that could have been tuned to the demo questions alone were rejected. Screenshot review of the interface likewise led to reflowing PDF line breaks without disturbing offsets, tighter citation badges, and touch-friendly controls.

---

## 8. Limitations and threats to validity

### 8.1 Limitations of the system

- **Lexical grounding.** The grounding score counts shared content words. It does not detect a negated or numerically altered claim that reuses the source's vocabulary (e.g. "retained for 53 days" against "35 days" scores high on all words except the number), and it under-rates faithful paraphrases. An NLI model or LLM judge could be added as an optional second stage.
- **Offline semantic retrieval.** The hashing encoder has no learned semantics (Section 7.1).
- **Document parsing.** Scanned PDFs are rejected (no OCR); tables and multi-column layouts are flattened in pypdf's reading order; heading detection in PDFs and plain text is heuristic and will miss unconventional styles.
- **Extractive answers.** They cannot synthesise across sentences, resolve most references or answer questions phrased very differently from the source.
- **Scale and concurrency.** Exact dense search and SQLite's single writer suit a personal or small-team deployment, not a large multi-tenant service. There is no authentication or per-user isolation.

### 8.2 Threats to validity

- **Construct validity.** The evidence-phrase relevance rule is an approximation of human judgement. It can miss a chunk that answers the question in other words (penalising all methods equally) and is sensitive to phrases split by a chunk boundary, which partly explains the drop at 300-character chunks.
- **Internal validity.** The documents and questions were written by the author, who also built the system. To limit bias, question types and evidence phrases were fixed before any retrieval run, and system changes were evaluated against the whole benchmark rather than individual questions. The abstention threshold and section weight were nonetheless selected on this same data, so their reported values are optimistic.
- **Statistical conclusion validity.** With 36 questions, one question corresponds to 2.8 percentage points of Hit@1, and several MRR differences are not significant (Table 2). Conclusions about the MiniLM hybrid are therefore stated as directional.
- **External validity.** Six short, clean, English documents are not representative of large, noisy or multilingual collections. The latency figures come from one machine and a synthetic replicated corpus.

---

## 9. Future work

1. **Larger and external evaluation.** Evaluate on public benchmarks (e.g. BEIR subsets for retrieval, ALCE for citation quality) and on a larger in-domain set with independent annotators, enabling significance testing with adequate power.
2. **Semantic faithfulness.** Add an optional NLI or LLM-judge stage and compare it with the lexical score against human judgements of support.
3. **Learned fusion and re-ranking.** Evaluate the cross-encoder stage already implemented, and fusion weights tuned per query type.
4. **Scaling.** Replace exact search with an approximate index (HNSW or IVF) behind the existing interface, and move ingestion to a background job queue with progress reporting.
5. **Richer parsing.** Layout-aware PDF parsing, OCR for scanned documents, and table extraction, with highlights rendered on the PDF page image.
6. **Conversation.** Query rewriting for follow-up questions, and streaming answers.
7. **Multi-user deployment.** Authentication, per-user collections and audit logs.

---

## 10. Conclusion

This project set out to make document question answering verifiable. The resulting system ingests PDF, Markdown and text files into exact-offset chunks, retrieves with BM25 and dense vectors fused by Reciprocal Rank Fusion, generates answers whose every sentence must cite a numbered passage, verifies and renumbers those citations, scores grounding, and shows the reader the exact supporting sentence in its context. It runs entirely offline by default, with an LLM and a neural encoder available by configuration, and is covered by 97 automated tests and a reproducible benchmark.

All six objectives were met. The evaluation answered the research questions as follows. Hybrid retrieval was best on every metric with a neural encoder, driven by paraphrased questions on which lexical and dense retrieval fail differently, although the margin is not significant at this sample size (RQ1, RQ2). With a non-semantic encoder, fusion did not beat BM25, showing that fusion helps only when the fused retrievers are complementary. The RRF constant needed no tuning above small values, and chunks of 500 characters or more performed stably (RQ3). The offline extractive generator was cautious and precise, abstaining on every off-topic probe and citing a relevant passage nine times in ten (RQ4), and the system remained interactive at nearly eighteen thousand chunks (RQ5).

---

## 11. References

- Cormack, G. V., Clarke, C. L. A. and Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *Proceedings of SIGIR 2009*, pp. 758–759.
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Es, S., James, J., Espinosa-Anke, L. and Schockaert, S. (2023). RAGAS: Automated evaluation of retrieval augmented generation. *arXiv:2309.15217*.
- Gao, T., Yen, H., Yu, J. and Chen, D. (2023). Enabling large language models to generate text with citations. *Proceedings of EMNLP 2023*.
- Järvelin, K. and Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), pp. 422–446.
- Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D. and Yih, W. (2020). Dense passage retrieval for open-domain question answering. *Proceedings of EMNLP 2020*.
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S. and Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in NeurIPS 33*.
- Liu, N. F., Zhang, T. and Liang, P. (2023). Evaluating verifiability in generative search engines. *Findings of EMNLP 2023*.
- Nogueira, R. and Cho, K. (2019). Passage re-ranking with BERT. *arXiv:1901.04085*.
- Porter, M. F. (1980). An algorithm for suffix stripping. *Program*, 14(3), pp. 130–137.
- Rashkin, H., Nikolaev, V., Lamm, M., Aroyo, L., Collins, M., Das, D., Petrov, S., Tomar, G. S., Turc, I. and Reitter, D. (2021). Measuring attribution in natural language generation models. *arXiv:2112.12870* (published in *Computational Linguistics*, 2023).
- Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of EMNLP-IJCNLP 2019*.
- Robertson, S. and Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), pp. 333–389.
- Thakur, N., Reimers, N., Rücklé, A., Srivastava, A. and Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. *NeurIPS Datasets and Benchmarks Track*.
- Voorhees, E. M. (1999). The TREC-8 question answering track report. *Proceedings of TREC-8*.
- Wang, W., Wei, F., Dong, L., Bao, H., Yang, N. and Zhou, M. (2020). MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. *Advances in NeurIPS 33*.
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A. and Attenberg, J. (2009). Feature hashing for large scale multitask learning. *Proceedings of ICML 2009*.

---

## 12. Appendices

### Appendix A. Reproducing the results

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest                       # 97 tests
python eval/run_eval.py                # Table 1 (hashing rows, k = 5)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ml.txt
EMBEDDING_BACKEND=sentence-transformers python eval/run_eval.py   # Table 1 (MiniLM rows)
python eval/run_ablations.py           # Tables 1, 3, 4, 5 -> eval/results/reference_ablations.json
```

Environment used for the reported figures: Python 3.12, SQLite 3.45 with FTS5, NumPy 2.5, sentence-transformers 6.3 with CPU PyTorch 2.15, a single CPU core in a Linux container. All results except latencies are deterministic.

### Appendix B. Configuration defaults

| Parameter | Value |
|---|---|
| Chunk size / overlap | 800 / 120 characters |
| FTS5 tokeniser, column weights | porter unicode61, text 1.0, section 0.5 |
| Hashing dimension and features | 768; unigrams 1.0, bigrams 0.6, char 3–4-grams 0.5 |
| Neural encoder | sentence-transformers/all-MiniLM-L6-v2 (384 dimensions) |
| Candidate pool per retriever | 40 |
| RRF $k$, weights | 60; 1.0 and 1.0 |
| Top-$k$ passages for answering | 5 |
| LLM temperature | 0.0 |
| Extractive: max sentences, min coverage, section weight | 3, 0.30, 0.3 |
| Grounding labels | supported ≥ 0.7, partial ≥ 0.4 |

### Appendix C. API summary

| Method and path | Purpose |
|---|---|
| `POST /api/documents` | Upload and index a file. |
| `GET /api/documents`, `GET /api/documents/{id}` | List or fetch documents. |
| `DELETE /api/documents/{id}` | Remove a document and its index entries. |
| `GET /api/documents/{id}/chunks` | Chunks with offsets, pages and sections. |
| `GET /api/chunks/{id}?context=n` | Chunk with surrounding text. |
| `POST /api/search` | Retrieval only (hybrid, sparse or dense). |
| `POST /api/query` | Retrieve, answer with citations, verify, log. |
| `GET /api/queries`, `POST /api/queries/{id}/feedback` | Query log and relevance judgements. |
| `GET /api/metrics/summary` | Latency, grounding, online precision@k. |
| `POST /api/eval/run`, `GET /api/eval/runs` | Run or list benchmark evaluations. |
| `GET /api/health`, `GET /api/config` | Liveness and configuration. |

Full request and response schemas are given in the README and in the generated OpenAPI documentation at `/docs`.
