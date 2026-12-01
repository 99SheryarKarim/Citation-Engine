from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool

from ..evaluation.benchmark import run_benchmark
from ..evaluation.metrics import mean, percentile
from ..schemas import EvalRunOut, EvalRunRequest, FeedbackRequest, LatencyStats, MetricsSummary, QueryLogOut
from ..services import Services
from .deps import get_services

router = APIRouter(prefix="/api", tags=["evaluation & analytics"])


def _precision(retrieved: list[int], relevant: list[int] | None, k: int) -> float | None:
    if relevant is None:
        return None
    rel = set(relevant)
    return sum(1 for cid in retrieved[:k] if cid in rel) / k


def _log_out(r) -> QueryLogOut:
    retrieved = json.loads(r["retrieved_chunk_ids"])
    relevant = json.loads(r["relevant_chunk_ids"]) if r["relevant_chunk_ids"] is not None else None
    return QueryLogOut(
        id=r["id"], question=r["question"], mode=r["mode"], top_k=r["top_k"], provider=r["provider"],
        num_results=r["num_results"], retrieval_ms=r["retrieval_ms"], generation_ms=r["generation_ms"],
        total_ms=r["total_ms"], grounding_score=r["grounding_score"], abstained=bool(r["abstained"]),
        retrieved_chunk_ids=retrieved, cited_chunk_ids=json.loads(r["cited_chunk_ids"]),
        relevant_chunk_ids=relevant, precision_at_k=_precision(retrieved, relevant, r["top_k"]),
        created_at=r["created_at"],
    )


def _stats(values: list[float]) -> LatencyStats:
    def rnd(v):
        return round(v, 3) if v is not None else None

    return LatencyStats(mean=rnd(mean(values)), p50=rnd(percentile(values, 50)), p95=rnd(percentile(values, 95)))


@router.get("/queries", response_model=list[QueryLogOut])
def list_queries(limit: int = Query(50, ge=1, le=1000), svc: Services = Depends(get_services)) -> list[QueryLogOut]:
    with svc.db.connect() as conn:
        rows = conn.execute("SELECT * FROM query_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_log_out(r) for r in rows]


@router.post("/queries/{query_id}/feedback", response_model=QueryLogOut)
def submit_feedback(query_id: int, body: FeedbackRequest, svc: Services = Depends(get_services)) -> QueryLogOut:
    """Record which retrieved chunks the user judged relevant (powers online precision@k)."""
    with svc.db.connect() as conn:
        row = conn.execute("SELECT * FROM query_logs WHERE id = ?", (query_id,)).fetchone()
        if row is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Query not found")
        retrieved = set(json.loads(row["retrieved_chunk_ids"]))
        unknown = [c for c in body.relevant_chunk_ids if c not in retrieved]
        if unknown:
            raise HTTPException(422, f"Chunks {unknown} were not retrieved for this query")
        conn.execute(
            "UPDATE query_logs SET relevant_chunk_ids = ? WHERE id = ?",
            (json.dumps(sorted(set(body.relevant_chunk_ids))), query_id),
        )
        row = conn.execute("SELECT * FROM query_logs WHERE id = ?", (query_id,)).fetchone()
    return _log_out(row)


@router.get("/metrics/summary", response_model=MetricsSummary)
def metrics_summary(k: int = Query(5, ge=1, le=50), svc: Services = Depends(get_services)) -> MetricsSummary:
    with svc.db.connect() as conn:
        docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        rows = conn.execute("SELECT * FROM query_logs ORDER BY id").fetchall()
        latest = conn.execute("SELECT * FROM eval_runs ORDER BY id DESC LIMIT 1").fetchone()
    logs = [_log_out(r) for r in rows]
    judged = [q for q in logs if q.relevant_chunk_ids is not None]
    precisions = [_precision(q.retrieved_chunk_ids, q.relevant_chunk_ids, k) for q in judged]
    hits = [1.0 if set(q.retrieved_chunk_ids[:k]) & set(q.relevant_chunk_ids or []) else 0.0 for q in judged]
    groundings = [q.grounding_score for q in logs if q.grounding_score is not None]
    return MetricsSummary(
        documents=docs,
        chunks=chunks,
        total_queries=len(logs),
        k=k,
        retrieval_latency_ms=_stats([q.retrieval_ms for q in logs]),
        generation_latency_ms=_stats([q.generation_ms for q in logs]),
        total_latency_ms=_stats([q.total_ms for q in logs]),
        mean_grounding=round(mean(groundings), 4) if groundings else None,
        abstention_rate=round(sum(q.abstained for q in logs) / len(logs), 4) if logs else None,
        judged_queries=len(judged),
        online_precision_at_k=round(mean(precisions), 4) if precisions else None,
        online_hit_rate=round(mean(hits), 4) if hits else None,
        latency_series=[
            {"id": q.id, "retrieval_ms": round(q.retrieval_ms, 2), "generation_ms": round(q.generation_ms, 2),
             "total_ms": round(q.total_ms, 2)}
            for q in logs[-50:]
        ],
        latest_eval={"id": latest["id"], "created_at": latest["created_at"], **json.loads(latest["results"])}
        if latest else None,
    )


@router.post("/eval/run", response_model=EvalRunOut)
async def run_eval(body: EvalRunRequest, svc: Services = Depends(get_services)) -> EvalRunOut:
    """Run the bundled retrieval benchmark (isolated temporary index) and store the results."""
    s = svc.settings
    if not (s.benchmark_dir / "qa.jsonl").exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Benchmark dataset not found at {s.benchmark_dir}")
    results = await run_in_threadpool(
        run_benchmark, s.benchmark_dir, svc.embedder, body.k, s.chunk_size, s.chunk_overlap, s.rrf_k, s.candidate_pool
    )
    with svc.db.connect() as conn:
        cur = conn.execute("INSERT INTO eval_runs(k, results) VALUES (?, ?)", (body.k, json.dumps(results)))
        row = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (cur.lastrowid,)).fetchone()
    return EvalRunOut(id=row["id"], k=row["k"], created_at=row["created_at"], results=results)


@router.get("/eval/runs", response_model=list[EvalRunOut])
def list_eval_runs(limit: int = Query(10, ge=1, le=100), svc: Services = Depends(get_services)) -> list[EvalRunOut]:
    with svc.db.connect() as conn:
        rows = conn.execute("SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [EvalRunOut(id=r["id"], k=r["k"], created_at=r["created_at"], results=json.loads(r["results"])) for r in rows]
