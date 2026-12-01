"""Regression guard for retrieval quality on the bundled dataset (offline hashing embedder)."""

import json

from app.evaluation.benchmark import load_dataset, run_benchmark
from app.retrieval import HashingEmbedder
from tests.conftest import DATASET


def test_dataset_is_well_formed():
    docs, questions = load_dataset(DATASET)
    names = {d.name for d in docs}
    assert len(docs) == 6 and any(n.endswith(".pdf") for n in names)
    assert len({q.id for q in questions}) == len(questions) >= 30
    assert all(q.document in names and q.evidence for q in questions)
    assert {q.type for q in questions} == {"lexical", "paraphrase"}


def test_benchmark_quality_thresholds():
    res = run_benchmark(DATASET, HashingEmbedder(768), k=5, chunk_size=800, chunk_overlap=120)
    json.dumps(res)  # serialisable
    for mode in ("sparse", "dense", "hybrid"):
        m = res["modes"][mode]
        assert 0 <= m["mrr"] <= m["hit_rate"] <= 1
    assert res["modes"]["hybrid"]["hit_rate"] >= 0.9
    assert res["modes"]["hybrid"]["mrr"] >= 0.75
    assert res["by_type"]["lexical"]["hybrid"] >= 0.95
    assert res["generation"]["citation_precision"] >= 0.8


def test_benchmark_is_deterministic():
    a = run_benchmark(DATASET, HashingEmbedder(768), k=3)
    b = run_benchmark(DATASET, HashingEmbedder(768), k=3)
    strip = lambda r: {m: {k: v for k, v in s.items() if not k.startswith("latency")} for m, s in r["modes"].items()}  # noqa: E731
    assert strip(a) == strip(b)
