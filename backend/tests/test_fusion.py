import math

import pytest

from app.retrieval import max_rrf_score, reciprocal_rank_fusion


def score_of(fused, item):
    return next(f.score for f in fused if f.id == item)


def test_rrf_textbook_values():
    fused = reciprocal_rank_fusion({"bm25": ["a", "b", "c"], "dense": ["b", "c", "d"]}, k=60)
    assert math.isclose(score_of(fused, "a"), 1 / 61)
    assert math.isclose(score_of(fused, "b"), 1 / 62 + 1 / 61)
    assert math.isclose(score_of(fused, "c"), 1 / 63 + 1 / 62)
    assert math.isclose(score_of(fused, "d"), 1 / 63)
    assert [f.id for f in fused] == ["b", "c", "a", "d"]


def test_ranks_are_reported_per_retriever():
    fused = reciprocal_rank_fusion({"sparse": ["x", "y"], "dense": ["y"]}, k=10)
    by_id = {f.id: f for f in fused}
    assert by_id["x"].ranks == {"sparse": 1, "dense": None}
    assert by_id["y"].ranks == {"sparse": 2, "dense": 1}


def test_consensus_beats_single_top_rank():
    # appearing 2nd in both lists beats 1st in only one list
    fused = reciprocal_rank_fusion({"s": ["solo", "both"], "d": ["other", "both"]}, k=60)
    assert fused[0].id == "both"


def test_small_k_emphasises_top_ranks():
    lists = {"s": ["a", "x1", "x2", "x3", "b"], "d": ["y1", "y2", "b", "y3", "y4"]}
    # k=1:  a = 1/2 = .500 > b = 1/6 + 1/4 = .417   (a single top rank dominates)
    # k=60: b = 1/65 + 1/63 = .0313 > a = 1/61 = .0164 (consensus dominates)
    assert reciprocal_rank_fusion(lists, k=60)[0].id == "b"
    assert reciprocal_rank_fusion(lists, k=1)[0].id == "a"


def test_weights_scale_contributions():
    fused = reciprocal_rank_fusion({"s": ["a"], "d": ["b"]}, k=60, weights={"s": 2.0, "d": 1.0})
    assert fused[0].id == "a"
    assert math.isclose(score_of(fused, "a"), 2 / 61)
    zero = reciprocal_rank_fusion({"s": ["a"], "d": ["b"]}, k=60, weights={"s": 0.0})
    assert zero[0].id == "b" and score_of(zero, "a") == 0.0


def test_duplicates_count_once_at_best_rank():
    fused = reciprocal_rank_fusion({"s": ["a", "a", "b"]}, k=60)
    assert math.isclose(score_of(fused, "a"), 1 / 61)
    assert math.isclose(score_of(fused, "b"), 1 / 63)


def test_deterministic_tie_breaking_and_limit():
    fused = reciprocal_rank_fusion({"s": ["b", "c"], "d": ["c", "b"]}, k=60, limit=1)
    assert len(fused) == 1 and fused[0].id == "b"  # equal score & best rank -> id order


def test_empty_and_single_list():
    assert reciprocal_rank_fusion({}, k=60) == []
    assert reciprocal_rank_fusion({"s": []}, k=60) == []
    assert [f.id for f in reciprocal_rank_fusion({"s": [3, 1, 2]})] == [3, 1, 2]


def test_max_score_bound():
    assert math.isclose(max_rrf_score([1.0, 1.0], 60), 2 / 61)
    fused = reciprocal_rank_fusion({"s": ["a"], "d": ["a"]}, k=60)
    assert math.isclose(fused[0].score, max_rrf_score([1, 1], 60))


@pytest.mark.parametrize("k", [0, -5])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"s": ["a"]}, k=k)


def test_negative_weight_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"s": ["a"]}, weights={"s": -1})
