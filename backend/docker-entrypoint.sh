#!/bin/sh
set -e
if [ "${SEED_SAMPLE_DATA:-false}" = "true" ]; then
  echo "Seeding bundled sample documents..."
  python scripts/seed.py || echo "Seeding failed; continuing"
fi
exec "$@"
