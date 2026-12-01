"""Ablation study used in docs/TECHNICAL_REPORT.md.

Runs the benchmark for each embedder (hashing; MiniLM if sentence-transformers is installed)
across cut-offs k, RRF constants, fusion weights and chunk sizes, and writes
eval/results/reference_ablations.json.   Usage:  python eval/run_ablations.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.evaluation.benchmark import run_benchmark  # noqa: E402
from app.retrieval.embeddings import HashingEmbedder  # noqa: E402

DATASET = ROOT / "eval" / "dataset"


def strip(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "per_question"}


def main() -> int:
    embedders = {"hashing": HashingEmbedder(768)}
    try:
        from app.retrieval.embeddings import SentenceTransformerEmbedder

        embedders["minilm"] = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:  # pragma: no cover
        print(f"MiniLM unavailable ({exc}); running hashing only")

    out: dict = {}
    for name, emb in embedders.items():
        e: dict = {"by_k": {}, "rrf_k": {}, "chunk_size": {}}
        for k in (1, 3, 5, 10):
            e["by_k"][k] = strip(run_benchmark(DATASET, emb, k=k))
        for rk in (1, 10, 30, 60, 100, 200):
            e["rrf_k"][rk] = run_benchmark(DATASET, emb, k=5, rrf_k=rk, modes=("hybrid",))["modes"]["hybrid"]
        for cs, ov in ((300, 50), (500, 80), (800, 120), (1200, 180)):
            r = run_benchmark(DATASET, emb, k=5, chunk_size=cs, chunk_overlap=ov)
            e["chunk_size"][cs] = {"num_chunks": r["num_chunks"], "modes": r["modes"]}
        out[name] = e
        print(f"done: {name}")
    path = ROOT / "eval" / "results" / "reference_ablations.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
