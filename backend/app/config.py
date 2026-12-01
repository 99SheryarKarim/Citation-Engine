"""Application configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Hybrid RAG Citation Engine"
    database_path: Path = BACKEND_ROOT / "data" / "rag.db"

    # Ingestion
    chunk_size: int = Field(800, ge=50, le=10_000, description="Maximum chunk length in characters")
    chunk_overlap: int = Field(120, ge=0, description="Target overlap between consecutive chunks (characters)")
    max_upload_mb: int = Field(25, ge=1)

    # Embeddings / retrieval
    embedding_backend: Literal["hashing", "sentence-transformers"] = "hashing"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hashing_dim: int = Field(768, ge=64, le=8192)
    reranker: Literal["none", "cross-encoder"] = "none"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = Field(60, ge=1)
    sparse_weight: float = Field(1.0, ge=0)
    dense_weight: float = Field(1.0, ge=0)
    candidate_pool: int = Field(40, ge=1, le=1000)
    default_top_k: int = Field(5, ge=1, le=50)

    # Generation
    llm_mode: Literal["auto", "openai", "extractive"] = "auto"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_timeout_s: float = 60.0
    llm_temperature: float = 0.0
    max_answer_sentences: int = Field(3, ge=1, le=10)
    extractive_min_coverage: float = Field(0.3, ge=0.0, le=1.0)

    # Misc
    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://localhost:8080"
    benchmark_dir: Path = BACKEND_ROOT / "eval" / "dataset"

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def effective_llm_mode(self) -> Literal["openai", "extractive"]:
        if self.llm_mode == "auto":
            return "openai" if self.openai_api_key else "extractive"
        return self.llm_mode


@lru_cache
def get_settings() -> Settings:
    return Settings()
