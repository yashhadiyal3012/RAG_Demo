"""Retriever interface over FAISS similarity search."""

from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


class RAGRetriever:
    """Simple retriever to pull top-k relevant chunks for a query."""

    def __init__(self, store: FAISS, top_k: int) -> None:
        self.store = store
        self.top_k = top_k

    def retrieve(self, query: str) -> list[Document]:
        logger.info("Retrieving top-%d chunks for query", self.top_k)
        docs = self.store.similarity_search(query, k=self.top_k)
        logger.info("Retrieved %d chunks", len(docs))
        return docs
