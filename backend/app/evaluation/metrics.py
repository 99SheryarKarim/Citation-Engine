"""Information-retrieval metrics over binary relevance vectors (``rels[i]`` = result i+1 relevant?)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def hit_at_k(rels: Sequence[bool], k: int) -> float:
    """1.0 if any of the top-k results is relevant (Hit Rate@k when averaged over queries)."""
    return 1.0 if any(rels[:k]) else 0.0


def reciprocal_rank(rels: Sequence[bool], k: int | None = None) -> float:
    """1/rank of the first relevant result within the top-k (MRR when averaged)."""
    for i, rel in enumerate(rels[:k] if k else rels, start=1):
        if rel:
            return 1.0 / i
    return 0.0


def precision_at_k(rels: Sequence[bool], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(1 for r in rels[:k] if r) / k


def recall_at_k(rels: Sequence[bool], k: int, total_relevant: int) -> float:
    if total_relevant <= 0:
        return 0.0
    return min(1.0, sum(1 for r in rels[:k] if r) / total_relevant)


def ndcg_at_k(rels: Sequence[bool], k: int, total_relevant: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(rels[:k], start=1) if r)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, total_relevant) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None
