"""Central configuration, driven by environment variables (prefix ``KB_``)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"KB_{name}", default)


@dataclass(frozen=True)
class Settings:
    # Paths
    data_zip: Path = field(default_factory=lambda: Path(_env("DATA_ZIP", "data/Synthetic_Outlook_Demo.zip")))
    base_dir: Path = field(default_factory=lambda: Path(_env("BASE_DIR", "runtime")))

    # Embeddings / chunking
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "220")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "40")))

    # Retrieval
    min_similarity: float = field(default_factory=lambda: float(_env("MIN_SIMILARITY", "0.40")))
    top_k_service_requests: int = field(default_factory=lambda: int(_env("TOP_K_SR", "2")))
    top_k_emails: int = field(default_factory=lambda: int(_env("TOP_K_EMAILS", "5")))
    max_emails_in_context: int = field(default_factory=lambda: int(_env("MAX_EMAILS", "3")))

    # LLM
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))  # ollama | transformers
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5:3b"))
    hf_llm_model: str = field(default_factory=lambda: _env("HF_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    llm_timeout: int = field(default_factory=lambda: int(_env("LLM_TIMEOUT", "300")))
    max_new_tokens: int = field(default_factory=lambda: int(_env("MAX_NEW_TOKENS", "512")))
    temperature: float = field(default_factory=lambda: float(_env("TEMPERATURE", "0")))

    # UI
    host: str = field(default_factory=lambda: _env("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(_env("PORT", "7860")))

    @property
    def raw_dir(self) -> Path:
        return self.base_dir / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.base_dir / "data" / "processed"

    @property
    def db_path(self) -> Path:
        return self.base_dir / "databases" / "operational_knowledge.db"

    @property
    def vector_db_dir(self) -> Path:
        return self.base_dir / "databases" / "chromadb"

    @property
    def system_prompt_path(self) -> Path:
        return Path(__file__).parent / "prompts" / "system_prompt.txt"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.processed_dir, self.db_path.parent, self.vector_db_dir):
            d.mkdir(parents=True, exist_ok=True)


def get_settings(**overrides) -> Settings:
    """Build settings from env, with optional keyword overrides (used by tests)."""
    s = Settings()
    if overrides:
        s = Settings(**{**s.__dict__, **overrides})
    return s
