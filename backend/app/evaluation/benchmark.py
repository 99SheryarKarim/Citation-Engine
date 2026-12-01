"""Offline retrieval benchmark over the bundled dataset (``eval/dataset``).

Relevance is defined in a chunking-invariant way: a retrieved chunk is relevant to a question iff
it comes from the gold document AND contains at least one of the gold evidence phrases
(case/whitespace-insensitive). The benchmark ingests the dataset into an isolated temporary
database, so it never touches user data.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ..database import Database
from ..ingestion import IngestionPipeline, RecursiveChunker
from ..llm.extractive import ExtractiveAnswerer
from ..llm.grounding import compute_grounding, renumber_citations
from ..retrieval import HybridRetriever
from ..retrieval.embeddings import Embedder
from .metrics import hit_at_k, mean, ndcg_at_k, percentile, precision_at_k, recall_at_k, reciprocal_rank

MODES = ("sparse", "dense", "hybrid")


@dataclass
class Question:
    id: str
    question: str
    document: str
    evidence: list[str]
    type: str = "lexical"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def load_dataset(dataset_dir: Path) -> tuple[list[Path], list[Question]]:
    docs = sorted(p for p in (dataset_dir / "docs").iterdir() if p.is_file() and not p.name.startswith("."))
    questions = []
    with open(dataset_dir / "qa.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                questions.append(Question(d["id"], d["question"], d["document"], d["evidence"], d.get("type", "lexical")))
    return docs, questions


def is_relevant(q: Question, filename: str, text: str) -> bool:
    if filename != q.document:
        return False
    body = _norm(text)
    return any(_norm(ev) in body for ev in q.evidence)


def run_benchmark(
    dataset_dir: Path,
    embedder: Embedder,
    k: int = 5,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    rrf_k: int = 60,
    candidate_pool: int = 40,
    modes: tuple[str, ...] = MODES,
) -> dict:
    docs, questions = load_dataset(dataset_dir)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "bench.db")
        pipeline = IngestionPipeline(db, embedder, RecursiveChunker(chunk_size, chunk_overlap), max_bytes=50 * 2**20)
        for path in docs:
            pipeline.ingest(path.name, path.read_bytes())
        retriever = HybridRetriever(db, embedder, rrf_k=rrf_k, candidate_pool=candidate_pool)

        with db.connect() as conn:
            all_chunks = conn.execute(
                "SELECT c.text, d.filename FROM chunks c JOIN documents d ON d.id = c.document_id"
            ).fetchall()
            num_chunks = len(all_chunks)
        total_relevant = {
            q.id: sum(1 for r in all_chunks if is_relevant(q, r["filename"], r["text"])) for q in questions
        }

        per_mode: dict[str, dict[str, list[float]]] = {m: {} for m in modes}
        per_question = []
        by_type: dict[str, dict[str, list[float]]] = {}
        extractive = ExtractiveAnswerer()
        gen = {"answered": 0, "cited": 0, "cited_relevant": 0, "grounding": []}

        for q in questions:
            row = {"id": q.id, "question": q.question, "type": q.type, "first_relevant_rank": {}}
            for mode in modes:
                t = time.perf_counter()
                out = retriever.search(q.question, top_k=k, mode=mode)
                latency = (time.perf_counter() - t) * 1000
                rels = [is_relevant(q, r.filename, r.text) for r in out.results]
                m = per_mode[mode]
                m.setdefault("hit_rate", []).append(hit_at_k(rels, k))
                m.setdefault("mrr", []).append(reciprocal_rank(rels, k))
                m.setdefault("precision", []).append(precision_at_k(rels, k))
                m.setdefault("recall", []).append(recall_at_k(rels, k, total_relevant[q.id]))
                m.setdefault("ndcg", []).append(ndcg_at_k(rels, k, total_relevant[q.id]))
                m.setdefault("latency", []).append(latency)
                by_type.setdefault(q.type, {}).setdefault(mode, []).append(hit_at_k(rels, k))
                first = next((i for i, r in enumerate(rels, start=1) if r), None)
                row["first_relevant_rank"][mode] = first

                if mode == "hybrid":
                    raw = extractive.answer(q.question, out.results)
                    if raw:
                        gen["answered"] += 1
                        text, order, _ = renumber_citations(raw, len(out.results))
                        cited = {d: out.results[s - 1] for d, s in enumerate(order, start=1)}
                        report = compute_grounding(text, cited)
                        if report.score is not None:
                            gen["grounding"].append(report.score)
                        for c in cited.values():
                            gen["cited"] += 1
                            gen["cited_relevant"] += int(is_relevant(q, c.filename, c.text))
            per_question.append(row)

    def summarise(m: dict[str, list[float]]) -> dict[str, float | None]:
        return {
            "hit_rate": round(mean(m["hit_rate"]) or 0.0, 4),
            "mrr": round(mean(m["mrr"]) or 0.0, 4),
            "precision": round(mean(m["precision"]) or 0.0, 4),
            "recall": round(mean(m["recall"]) or 0.0, 4),
            "ndcg": round(mean(m["ndcg"]) or 0.0, 4),
            "latency_ms_p50": round(percentile(m["latency"], 50) or 0.0, 3),
            "latency_ms_p95": round(percentile(m["latency"], 95) or 0.0, 3),
        }

    return {
        "k": k,
        "num_questions": len(questions),
        "num_documents": len(docs),
        "num_chunks": num_chunks,
        "embedder": embedder.name,
        "config": {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap, "rrf_k": rrf_k, "candidate_pool": candidate_pool},
        "modes": {mode: summarise(per_mode[mode]) for mode in modes},
        "by_type": {t: {mode: round(mean(v) or 0.0, 4) for mode, v in d.items()} for t, d in by_type.items()},
        "generation": {
            "answer_rate": round(gen["answered"] / len(questions), 4) if questions else 0.0,
            "citation_precision": round(gen["cited_relevant"] / gen["cited"], 4) if gen["cited"] else 0.0,
            "mean_grounding": round(mean(gen["grounding"]) or 0.0, 4),
        },
        "per_question": per_question,
        "duration_s": round(time.perf_counter() - started, 3),
    }
