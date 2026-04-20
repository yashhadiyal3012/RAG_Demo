"""End-to-end RAG orchestration."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.ingestion.chunker import chunk_documents
from app.ingestion.embedding import EmbeddingFactory
from app.ingestion.loader import load_documents
from app.ingestion.parser import clean_documents
from app.llm.groq_client import GroqClient
from app.retrieval.retriever import RAGRetriever
from app.utils.config import AppConfig
from app.vectorstore.faiss_store import FaissStore

logger = logging.getLogger(__name__)


@dataclass
class AskResult:
    question: str
    retrieved_chunks: list[str]
    answer: str


class RAGPipeline:
    """Coordinates ingestion, indexing, retrieval, and generation."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.embeddings = EmbeddingFactory.create(config)
        self.faiss_store = FaissStore(config.faiss_index_dir, self.embeddings)

    def ingest(self, reindex: bool = False, chunk_size: int | None = None, chunk_overlap: int | None = None) -> int:
        """Load, clean, chunk, embed, and index data from the configured data directory."""
        if self.faiss_store.exists() and not reindex:
            logger.info("FAISS index already exists. Use reindex=True to rebuild.")
            return 0

        docs = load_documents(self.config.data_dir)
        cleaned = clean_documents(docs)
        chunks = chunk_documents(
            cleaned,
            chunk_size=chunk_size or self.config.chunk_size,
            chunk_overlap=chunk_overlap or self.config.chunk_overlap,
        )
        store = self.faiss_store.build(chunks)
        self.faiss_store.save(store)
        logger.info("Ingestion completed: %d chunks indexed", len(chunks))
        return len(chunks)

    def ask(self, question: str, top_k: int | None = None) -> AskResult:
        """Run full query pipeline: retrieve context then generate final answer."""
        if not self.faiss_store.exists():
            raise FileNotFoundError(
                "FAISS index does not exist. Run ingestion first with: python main.py ingest"
            )

        if not self.config.groq_api_key:
            raise ValueError("GROQ_API_KEY is required for generation.")

        store = self.faiss_store.load()
        retriever = RAGRetriever(store, top_k=top_k or self.config.retrieval_top_k)
        docs = retriever.retrieve(question)

        chunks = [doc.page_content for doc in docs]
        context = "\n\n---\n\n".join(chunks)

        llm = GroqClient(api_key=self.config.groq_api_key, model=self.config.groq_model)
        answer = llm.generate(question=question, context=context)

        return AskResult(question=question, retrieved_chunks=chunks, answer=answer)
