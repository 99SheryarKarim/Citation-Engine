"""FastAPI application factory and entry point (``uvicorn app.main:app``)."""

from __future__ import annotations

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .api import analytics, documents, qa
from .config import Settings, get_settings
from .services import Services

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Hybrid (BM25 + dense, RRF-fused) document Q&A with grounded inline citations.",
    )
    app.state.services = Services(settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(documents.router)
    app.include_router(qa.router)
    app.include_router(analytics.router)

    @app.get("/api/health", tags=["system"])
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/api/config", tags=["system"])
    def config() -> dict:
        svc: Services = app.state.services
        gen = svc.generator
        return {
            "embedder": svc.embedder.name,
            "llm_mode": settings.llm_mode,
            "effective_llm": "openai-compatible" if (settings.llm_mode != "extractive" and gen.provider) else "extractive",
            "llm_model": gen.provider.model if gen.provider else "extractive-v1",
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "rrf_k": settings.rrf_k,
            "weights": {"sparse": settings.sparse_weight, "dense": settings.dense_weight},
            "candidate_pool": settings.candidate_pool,
            "reranker": settings.reranker,
            "default_top_k": settings.default_top_k,
            "max_upload_mb": settings.max_upload_mb,
        }

    return app


app = create_app()
