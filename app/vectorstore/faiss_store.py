"""FAISS vector store wrapper with local persistence."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


class FaissStore:
    """Encapsulates FAISS build/load/save/search operations."""

    def __init__(self, index_dir: Path, embeddings: Embeddings) -> None:
        self.index_dir = index_dir
        self.embeddings = embeddings

    def build(self, chunks: list[Document]) -> FAISS:
        logger.info("Building FAISS index from %d chunks", len(chunks))
        return FAISS.from_documents(chunks, self.embeddings)

    def save(self, store: FAISS) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(self.index_dir))
        logger.info("Saved FAISS index to %s", self.index_dir)

    def load(self) -> FAISS:
        logger.info("Loading FAISS index from %s", self.index_dir)
        return FAISS.load_local(
            folder_path=str(self.index_dir),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def exists(self) -> bool:
        return self.index_dir.exists() and any(self.index_dir.iterdir())
