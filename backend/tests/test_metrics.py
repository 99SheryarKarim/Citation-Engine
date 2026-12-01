import math

import pytest

from app.evaluation.metrics import hit_at_k, ndcg_at_k, percentile, precision_at_k, recall_at_k, reciprocal_rank

RELS = [False, True, False, True, False]


def test_hit_rate():
    assert hit_at_k(RELS, 1) == 0.0
    assert hit_at_k(RELS, 2) == 1.0
    assert hit_at_k([], 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RELS) == 0.5
    assert reciprocal_rank(RELS, k=1) == 0.0
    assert reciprocal_rank([True]) == 1.0
    assert reciprocal_rank([False] * 3) == 0.0


def test_precision_and_recall():
    assert precision_at_k(RELS, 5) == pytest.approx(0.4)
    assert precision_at_k(RELS[:2], 5) == pytest.approx(0.2)  # missing results count as non-relevant
    assert recall_at_k(RELS, 5, total_relevant=4) == pytest.approx(0.5)
    assert recall_at_k(RELS, 5, total_relevant=0) == 0.0
    with pytest.raises(ValueError):
        precision_at_k(RELS, 0)


def test_ndcg():
    assert ndcg_at_k([True, False], 2, 1) == 1.0
    expected = (1 / math.log2(3)) / 1.0
    assert ndcg_at_k([False, True], 2, 1) == pytest.approx(expected)


def test_percentile_interpolates():
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([0, 10], 95) == pytest.approx(9.5)
