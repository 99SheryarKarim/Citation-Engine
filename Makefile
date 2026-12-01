.PHONY: install install-ml test eval seed api ui dev build docker-up docker-down clean

PY ?= python3

install:            ## Install backend (dev) and frontend dependencies
	cd backend && $(PY) -m pip install -r requirements-dev.txt
	cd frontend && npm ci

install-ml:         ## Optional neural embeddings / cross-encoder
	cd backend && $(PY) -m pip install -r requirements-ml.txt

test:               ## Backend test suite
	cd backend && $(PY) -m pytest

eval:               ## Retrieval benchmark (Hit Rate@5, MRR, P@5, R@5, nDCG@5)
	cd backend && $(PY) eval/run_eval.py --min-hit-rate 0.9

seed:               ## Load the bundled sample documents
	cd backend && $(PY) scripts/seed.py

api:                ## Backend on :8000 with reload
	cd backend && $(PY) -m uvicorn app.main:app --reload --port 8000

ui:                 ## Frontend dev server on :5173 (proxies /api to :8000)
	cd frontend && npm run dev

build:              ## Type-check and build the frontend
	cd frontend && npm run build

docker-up:          ## Full stack: UI on http://localhost:8080, API on :8000
	docker compose up --build -d

docker-down:
	docker compose down

clean:
	rm -rf backend/data backend/.pytest_cache frontend/dist frontend/*.tsbuildinfo
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
