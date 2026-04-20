"""Optional FastAPI interface for RAG query serving."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.pipeline.rag_pipeline import RAGPipeline
from app.utils.config import configure_logging, load_config

config = load_config()
configure_logging(config.log_level)
pipeline = RAGPipeline(config)

app = FastAPI(title="RAG App API", version="1.0.0")


class AskRequest(BaseModel):
    question: str
    top_k: int | None = None


class AskResponse(BaseModel):
    answer: str
    retrieved_chunks: list[str]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    try:
        result = pipeline.ask(question=payload.question, top_k=payload.top_k)
        return AskResponse(answer=result.answer, retrieved_chunks=result.retrieved_chunks)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
