"""RAG module settings, read from ``RAG_*`` environment variables (and the repo-root .env).

Kept inside the module so the RAG provider needs no change to ``app/core/config.py``.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    # --- Models -------------------------------------------------------------------------------
    embedding_model: str = "BAAI/bge-m3"
    # bge-m3 supports 8192 tokens; chunks are ~1.2k model tokens, 2048 leaves room for the
    # title/section prefix while bounding memory.
    embedding_max_seq_length: int = Field(default=2048, ge=128, le=8192)
    embed_batch_size: int = Field(default=8, ge=1, le=256)
    # Empty or "none" disables reranking.
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_max_length: int = Field(default=1024, ge=128, le=8192)
    # Measured on CPU with ~1k-token chunks: batch 1 is faster than padded batches.
    rerank_batch_size: int = Field(default=1, ge=1, le=256)
    # Reranking stops (falling back to the RRF order) once a query has used this much time,
    # so the request finishes inside the backend's INTEGRATION_TIMEOUT_SECONDS (75 s). Keep the
    # budget at least ~15 s below that timeout: one pair can take ~2 s on CPU after the check.
    rerank_time_budget_seconds: float = Field(default=60.0, gt=0, le=3600)
    device: str = "cpu"
    cache_dir: str | None = None
    # Start loading the models in a background thread when the provider is created.
    preload: bool = True
    max_concurrent_inference: int = Field(default=1, ge=1, le=16)

    # --- Search -------------------------------------------------------------------------------
    vector_candidates: int = Field(default=50, ge=1, le=1000)
    lexical_candidates: int = Field(default=50, ge=1, le=1000)
    # Pairs scored by the cross-encoder per query: max(rerank_candidates, top_k).
    rerank_candidates: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    hnsw_ef_search: int = Field(default=200, ge=10, le=1000)
    default_max_per_paper: int = Field(default=3, ge=1, le=50)
    # Chunks shorter than this (headings split off by the chunker) are never returned.
    min_chunk_chars: int = Field(default=40, ge=0, le=10_000)

    @property
    def reranker_enabled(self) -> bool:
        return self.reranker_model.strip().lower() not in ("", "none", "disabled")
