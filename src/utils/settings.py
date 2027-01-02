"""
utils/settings.py

Fail-fast, typed runtime settings using pydantic-settings.
Loads configuration from environment variables and optional .env file.
Enforces strict safety gates when ENV=prod (refuses startup without auth/keys).
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


class Settings(BaseSettings):
    """Validated application configuration for cloud-only differential diagnosis."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Deployment environment
    env: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"

    # Cloud LLM provider selection
    #   auto          -> Groq -> Gemini -> OpenRouter (skips any unset key; mock in dev if all empty)
    #   groq          -> Groq primary (+ Gemini/OpenRouter fallbacks if set)
    #   gemini        -> Gemini primary (+ OpenRouter fallback if set)
    #   openrouter    -> OpenRouter primary
    #   openai_compat -> custom OpenAI-compatible endpoint (LLM_BASE_URL + LLM_API_KEY + LLM_MODEL)
    #   mock          -> deterministic offline synthetic outputs (tests / UI demo without API key)
    llm_provider: Literal["auto", "groq", "gemini", "openrouter", "openai_compat", "mock"] = "auto"

    # Groq (primary free-tier cloud provider — fastest)
    groq_api_key: str = ""
    groq_base_url: str = DEFAULT_GROQ_BASE_URL
    groq_model: str = DEFAULT_GROQ_MODEL

    # Google Gemini (2nd fallback free-tier via OpenAI-compatible endpoint)
    gemini_api_key: str = ""
    gemini_base_url: str = DEFAULT_GEMINI_BASE_URL
    gemini_model: str = DEFAULT_GEMINI_MODEL

    # OpenRouter (3rd fallback / model switcher free-tier provider)
    openrouter_api_key: str = ""
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    openrouter_site_url: str = ""
    openrouter_app_name: str = "Clinical-Differential-Diagnosis"

    # Generic OpenAI-compatible override (optional)
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_model: str = ""

    # Cloud HTTP reliability
    llm_timeout_s: float = Field(default=60.0, ge=5.0, le=300.0)
    llm_connect_timeout_s: float = Field(default=10.0, ge=1.0, le=60.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_tokens: int = Field(default=4096, ge=128, le=8192)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.5)

    # Paths & Retrieval (Step 5: optional Hybrid BM25 + Gemini embeddings + RRF)
    config_path: str = "configs/pipeline_config.yaml"
    model_config_path: str = "configs/model_config.yaml"
    kb_index_dir: str = "data/knowledge_base/kb_index"
    disease_kb_path: str = "data/knowledge_base/disease_descriptions.jsonl"
    icd10_codebook_path: str = "data/external/icd10cm_codes.txt"
    icd10_require_codebook: bool = False  # Set true in ENV=prod to forbid syntax-only fallback
    retrieval_mode: Literal["tfidf", "bm25", "hybrid"] = "tfidf"
    embedding_model: str = "models/gemini-embedding-001"
    cohere_api_key: str = ""
    cohere_embed_model: str = "embed-v5.0-pro"
    cohere_fallback_embed_model: str = "embed-v5.0-fast"
    hybrid_strict: bool = True  # True -> return HTTP 503 overload message if all 3 dense models fail
    rrf_k: int = Field(default=60, ge=1, le=500)
    hybrid_sparse_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    hybrid_dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)

    # Security & networking
    api_key: str = ""
    cors_origins: str = "http://localhost:7860,http://localhost:3000,http://localhost:8000"
    metrics_public: bool = False  # Keep /metrics & /metrics/prometheus protected by default in prod

    # Optional Redis cache & rate-limit storage
    redis_url: str = ""
    redis_ttl: int = Field(default=3600, ge=0)

    # Server
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_workers: int = Field(default=1, ge=1, le=16)

    # Demo UI
    gradio_port: int = Field(default=7860, ge=1, le=65535)
    api_url: str = "http://localhost:8000"

    @field_validator(
        "groq_api_key",
        "gemini_api_key",
        "cohere_api_key",
        "openrouter_api_key",
        "llm_api_key",
        "api_key",
        "redis_url",
        mode="before",
    )
    @classmethod
    def _strip_and_clean_placeholder(cls, v):
        if v is None:
            return ""
        val = str(v).strip()
        # Treat obvious template placeholders as unset so we don't make doomed 401 calls
        lower = val.lower()
        if lower in (
            "your_secret_api_key_here",
            "gsk_your_groq_key_here",
            "your_gemini_api_key_here",
            "your_cohere_api_key_here",
            "sk-or-v1-your_openrouter_key_here",
            "hf_your_token_here",
        ):
            return ""
        return val

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins

    def validate_for_startup(self) -> None:
        """Fail fast on insecure or broken production configuration."""
        if self.env == "prod":
            if not self.api_key:
                raise RuntimeError(
                    "ENV=prod requires API_KEY to be set. Refusing to start with auth disabled."
                )
            if "*" in self.cors_origin_list:
                raise RuntimeError(
                    "ENV=prod does not allow wildcard '*' in CORS_ORIGINS."
                )
            if self.llm_provider == "mock":
                raise RuntimeError(
                    "ENV=prod does not allow LLM_PROVIDER=mock."
                )
            has_any_key = bool(
                self.groq_api_key
                or self.gemini_api_key
                or self.openrouter_api_key
                or self.llm_api_key
            )
            if not has_any_key:
                raise RuntimeError(
                    "ENV=prod requires at least one cloud LLM API key "
                    "(GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, or LLM_API_KEY)."
                )
            if self.icd10_require_codebook:
                from pathlib import Path
                cb = Path(self.icd10_codebook_path)
                if not cb.exists():
                    raise RuntimeError(
                        f"ENV=prod with ICD10_REQUIRE_CODEBOOK=true requires '{cb}' to exist. "
                        "Run: python scripts/download_icd10_codebook.py"
                    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
