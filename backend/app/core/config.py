"""Application configuration, loaded from environment variables / .env files."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_SECRET = "change-me-to-a-long-random-string-at-least-32-chars"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore"
    )

    # --- General ---------------------------------------------------------
    app_env: Literal["development", "test", "production"] = "development"
    app_secret: str = _DEFAULT_SECRET
    access_token_ttl_minutes: int = 60 * 8
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"

    # --- Database --------------------------------------------------------
    database_url: str = "postgresql+psycopg://supportpilot:supportpilot@localhost:5432/supportpilot"
    test_database_url: str = (
        "postgresql+psycopg://supportpilot:supportpilot@localhost:5432/supportpilot_test"
    )

    # --- Bootstrap admin (created on startup if no user exists) ----------
    admin_email: str = "admin@supportpilot.local"
    admin_password: str = ""

    # --- LLM providers ---------------------------------------------------
    llm_provider: Literal["groq", "ollama"] = "groq"
    llm_timeout_seconds: float = 60.0
    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 900
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    # Answer grounding: an inferred ("derived") claim is delivered only if a second, strict model call confirms it.
    claim_verification: bool = True
    # After the retries are used up, deliver the claims that DID pass (plus a note that the rest could not be
    # confirmed) instead of discarding the whole answer. Failed claims are never shown.
    partial_answers: bool = True
    max_generation_attempts: int = 2  # first draft + regenerations after the fact-checker rejects claims
    # Evaluation pacing. Evaluation fires several LLM calls per question back to back, so it paces itself under
    # the provider's per-minute limits instead of finding them by hitting 429. Set these a little BELOW your
    # plan's limits (see console.groq.com -> Settings -> Limits). 0 disables that dimension.
    eval_rpm_limit: int = 20  # requests per minute
    eval_tpm_limit: int = 5000  # tokens per minute (prompt + completion)
    eval_max_retries: int = 6  # per LLM call, on 429, with the provider's retry-after / exponential backoff
    eval_case_retries: int = 2  # whole-question retries after a cool-down if a call still fails
    # Optional pricing (USD per 1M tokens) used only for cost *estimates* in evaluation.
    llm_price_input_per_1m: float | None = None
    llm_price_output_per_1m: float | None = None

    # --- Embeddings ------------------------------------------------------
    # "sentence-transformers": real semantic embeddings (downloads the model on first use).
    # "hash": deterministic feature-hashing embeddings. Offline/test use only - NOT semantic.
    embedding_provider: Literal["sentence-transformers", "hash"] = "sentence-transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 32

    # --- Ingestion -------------------------------------------------------
    upload_dir: str = "./storage/uploads"
    max_upload_mb: int = 15
    chunk_size_tokens: int = 384
    chunk_overlap_tokens: int = 70
    quarantine_suspicious_chunks: bool = True

    # --- Retrieval defaults (admins can override in the dashboard) -------
    retrieval_vector_candidates: int = 20
    retrieval_keyword_candidates: int = 20
    retrieval_final_context_size: int = 5
    retrieval_similarity_threshold: float = 0.30
    retrieval_rerank_enabled: bool = False
    retrieval_reranker: Literal["bm25", "cross_encoder"] = "bm25"
    retrieval_max_context_tokens: int = 3000
    retrieval_rrf_k: int = 60
    retrieval_rerank_pool: int = 30
    retrieval_rerank_admit_score: float = 2.0  # set 20 to switch admission off (the reranker then only reorders)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Rate limiting (in-memory, single process) -----------------------
    rate_limit_chat_per_minute: int = 30
    rate_limit_login_per_minute: int = 10

    @field_validator("llm_price_input_per_1m", "llm_price_output_per_1m", mode="before")
    @classmethod
    def _blank_price_is_unset(cls, value: object) -> object:
        # .env.example ships these as `NAME=`; an empty string must mean "not set", not a startup crash.
        return None if isinstance(value, str) and not value.strip() else value

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @model_validator(mode="after")
    def _check_production_safety(self) -> "Settings":
        if self.app_env == "production":
            if self.app_secret == _DEFAULT_SECRET or len(self.app_secret) < 32:
                raise ValueError("APP_SECRET must be set to a random string of >= 32 characters in production")
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
