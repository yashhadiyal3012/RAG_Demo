"""Document cleaning and normalization utilities."""

from __future__ import annotations

import logging
import re

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


WHITESPACE_RE = re.compile(r"\s+")
NOISE_PATTERNS = [
    re.compile(r"^\s*Page\s+\d+\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*Confidential\s*$", re.IGNORECASE | re.MULTILINE),
]


def clean_text(text: str) -> str:
    """Normalize whitespace and remove common low-value noise patterns."""
    value = text.replace("\x00", " ")
    for pattern in NOISE_PATTERNS:
        value = pattern.sub(" ", value)
    value = WHITESPACE_RE.sub(" ", value)
    return value.strip()


def clean_documents(documents: list[Document]) -> list[Document]:
    """Return cleaned copies of documents while preserving metadata."""
    cleaned: list[Document] = []
    for doc in documents:
        text = clean_text(doc.page_content)
        if not text:
            continue
        cleaned.append(Document(page_content=text, metadata=dict(doc.metadata)))

    logger.info("Cleaned documents: %d -> %d", len(documents), len(cleaned))
    return cleaned
