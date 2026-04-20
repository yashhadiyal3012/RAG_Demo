"""Groq LLM client wrapper."""

from __future__ import annotations

import logging

from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a factual assistant. Answer only from the provided context. "
    "If the context does not contain enough information, explicitly say so."
)


class GroqClient:
    """Client for generating responses with Groq-hosted models."""

    def __init__(self, api_key: str, model: str) -> None:
        self.chat = ChatGroq(api_key=api_key, model=model, temperature=0.1)

    def generate(self, question: str, context: str) -> str:
        logger.info("Generating answer from Groq model")
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            "Use the following context to answer the question.\n"
            "Context:\n"
            f"{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        response = self.chat.invoke(prompt)
        return response.content
