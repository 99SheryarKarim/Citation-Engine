"""Retrieval evaluation CLI: Hit Rate@k, MRR, Precision@k, Recall@k and nDCG@k for sparse (BM25),
dense and hybrid (RRF) retrieval on the bundled dataset, plus extractive-generation citation quality.

Usage (from ``backend/``):
    python eval/run_eval.py                    # k=5, prints a table, writes eval/results/latest.json
    python eval/run_eval.py --k 3 --json       # machine-readable output
    python eval/run_eval.py --min-hit-rate 0.8 # non-zero exit code if hybrid Hit Rate@k falls below
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.evaluation.benchmark import run_benchmark  # noqa: E402
from app.retrieval.embeddings import build_embedder  # noqa: E402


def format_table(results: dict) -> str:
    k = results["k"]
    header = f"{'mode':<8} {'Hit@' + str(k):>8} {'MRR':>8} {'P@' + str(k):>8} {'R@' + str(k):>8} {'nDCG@' + str(k):>8} {'p50 ms':>8} {'p95 ms':>8}"
    lines = [header, "-" * len(header)]
    for mode, m in results["modes"].items():
        lines.append(
            f"{mode:<8} {m['hit_rate']:>8.3f} {m['mrr']:>8.3f} {m['precision']:>8.3f} {m['recall']:>8.3f} "
            f"{m['ndcg']:>8.3f} {m['latency_ms_p50']:>8.2f} {m['latency_ms_p95']:>8.2f}"
        )
    lines.append("")
    lines.append(f"Hit@{k} by query type:")
    for qtype, by_mode in results["by_type"].items():
        lines.append("  " + f"{qtype:<11}" + "  ".join(f"{m}={v:.3f}" for m, v in by_mode.items()))
    g = results["generation"]
    lines.append("")
    lines.append(
        f"Extractive generation (hybrid context): answer rate={g['answer_rate']:.3f}  "
        f"citation precision={g['citation_precision']:.3f}  mean grounding={g['mean_grounding']:.3f}"
    )
    lines.append(
        f"{results['num_questions']} questions, {results['num_documents']} documents, {results['num_chunks']} chunks, "
        f"embedder={results['embedder']}, {results['duration_s']}s"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "dataset")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument("--rrf-k", type=int, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "results" / "latest.json")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    parser.add_argument("--min-hit-rate", type=float, default=None, help="fail if hybrid Hit Rate@k is lower")
    args = parser.parse_args(argv)

    s = Settings()
    embedder = build_embedder(s.embedding_backend, s.embedding_model, s.hashing_dim)
    results = run_benchmark(
        args.dataset,
        embedder,
        k=args.k,
        chunk_size=args.chunk_size or s.chunk_size,
        chunk_overlap=args.chunk_overlap if args.chunk_overlap is not None else s.chunk_overlap,
        rrf_k=args.rrf_k or s.rrf_k,
        candidate_pool=s.candidate_pool,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2) if args.json else format_table(results))

    if args.min_hit_rate is not None and results["modes"]["hybrid"]["hit_rate"] < args.min_hit_rate:
        print(f"FAIL: hybrid Hit Rate@{args.k} {results['modes']['hybrid']['hit_rate']:.3f} < {args.min_hit_rate}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
