"""Embedding model factory for configurable vector generation providers."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.utils.config import AppConfig


class EmbeddingFactory:
    """Construct embedding models based on runtime configuration."""

    @staticmethod
    def create(config: AppConfig) -> Embeddings:
        if config.embedding_provider == "sentence_transformers":
            return HuggingFaceEmbeddings(model_name=config.embedding_model)

        if config.embedding_provider == "openai":
            if not config.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
            return OpenAIEmbeddings(model=config.embedding_model, api_key=config.openai_api_key)

        raise ValueError(
            "Unsupported EMBEDDING_PROVIDER. Use 'sentence_transformers' or 'openai'."
        )
