"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

Given ranked lists R_1..R_m produced by different retrievers, the fused score of a document d is

    RRF(d) = sum_i  w_i / (k + rank_i(d))

where rank_i(d) is the 1-based rank of d in list R_i (the term is 0 when d is absent from R_i),
w_i >= 0 is an optional per-retriever weight (1 in the original formulation) and k > 0 is a
smoothing constant (60 by default) that dampens the influence of top ranks.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FusedItem:
    id: Hashable
    score: float
    ranks: dict[str, int | None] = field(default_factory=dict)

    @property
    def best_rank(self) -> int:
        present = [r for r in self.ranks.values() if r is not None]
        return min(present) if present else 10**9


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[Hashable]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
    limit: int | None = None,
) -> list[FusedItem]:
    """Fuse ranked lists of ids with (weighted) RRF.

    Duplicate ids within one list only count at their first (best) position. Ties are broken
    deterministically by best individual rank, then by the number of lists containing the item,
    then by the string form of the id.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    weights = dict(weights or {})
    names = list(rankings)
    scores: dict[Hashable, float] = {}
    ranks: dict[Hashable, dict[str, int | None]] = {}
    for name in names:
        w = float(weights.get(name, 1.0))
        if w < 0:
            raise ValueError("weights must be non-negative")
        seen: set[Hashable] = set()
        for position, item in enumerate(rankings[name], start=1):
            if item in seen:
                continue
            seen.add(item)
            ranks.setdefault(item, {n: None for n in names})[name] = position
            scores[item] = scores.get(item, 0.0) + w / (k + position)

    fused = [FusedItem(item, scores[item], ranks[item]) for item in scores]
    fused.sort(
        key=lambda f: (
            -f.score,
            f.best_rank,
            -sum(r is not None for r in f.ranks.values()),
            str(f.id),
        )
    )
    return fused[:limit] if limit is not None else fused


def max_rrf_score(weights: Sequence[float], k: int = 60) -> float:
    """Upper bound of the RRF score: an item ranked first by every retriever."""
    return sum(weights) / (k + 1)
