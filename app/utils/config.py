"""Centralized configuration for the RAG application."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class AppConfig:
    """Configuration values loaded from environment variables."""

    data_dir: Path
    faiss_index_dir: Path
    embedding_provider: str
    embedding_model: str
    openai_api_key: str | None
    groq_api_key: str | None
    groq_model: str
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int
    log_level: str


def _as_int(name: str, default: int) -> int:
    value = os.getenv(name, str(default)).strip()
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer. Got: {value}") from exc


def load_config() -> AppConfig:
    """Load and validate app configuration from .env and process environment."""
    load_dotenv()

    data_dir = Path(os.getenv("RAG_DATA_DIR", "data")).resolve()
    faiss_index_dir = Path(os.getenv("RAG_FAISS_INDEX_DIR", "artifacts/faiss_index")).resolve()
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "sentence_transformers").strip().lower()
    embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    groq_api_key = os.getenv("GROQ_API_KEY")
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    chunk_size = _as_int("RAG_CHUNK_SIZE", 800)
    chunk_overlap = _as_int("RAG_CHUNK_OVERLAP", 120)
    retrieval_top_k = _as_int("RAG_TOP_K", 4)
    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()

    if chunk_size <= 0:
        raise ValueError("RAG_CHUNK_SIZE must be > 0")
    if chunk_overlap < 0:
        raise ValueError("RAG_CHUNK_OVERLAP must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
    if retrieval_top_k <= 0:
        raise ValueError("RAG_TOP_K must be > 0")

    return AppConfig(
        data_dir=data_dir,
        faiss_index_dir=faiss_index_dir,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        openai_api_key=openai_api_key,
        groq_api_key=groq_api_key,
        groq_model=groq_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_top_k=retrieval_top_k,
        log_level=log_level,
    )


def configure_logging(level: str) -> None:
    """Initialize global logging once at startup."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
