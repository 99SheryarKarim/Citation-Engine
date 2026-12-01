"""Load the bundled sample documents into the configured database (idempotent).

Usage (from backend/):  python scripts/seed.py [--dir PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.ingestion import DuplicateDocument  # noqa: E402
from app.services import Services  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "eval" / "dataset" / "docs")
    args = parser.parse_args()
    svc = Services(get_settings())
    for path in sorted(args.dir.iterdir()):
        if path.suffix.lower() not in {".pdf", ".md", ".markdown", ".txt"}:
            continue
        try:
            res = svc.pipeline.ingest(path.name, path.read_bytes())
            print(f"added   {path.name}: {res.num_chunks} chunks, {res.num_pages} pages")
        except DuplicateDocument as exc:
            print(f"skipped {path.name}: already indexed (id={exc.document_id})")
    print(f"database: {svc.settings.database_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
