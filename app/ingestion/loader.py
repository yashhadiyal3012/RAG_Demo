"""Document loading from filesystem using LangChain loaders."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_community.document_loaders import JSONLoader, PyPDFLoader, TextLoader

logger = logging.getLogger(__name__)


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".json"}


def discover_files(data_dir: Path) -> list[Path]:
    """Discover supported files recursively under the data directory."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    files = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    logger.info("Discovered %d supported files in %s", len(files), data_dir)
    return files


def _load_pdf(path: Path) -> list[Document]:
    docs = PyPDFLoader(str(path)).load()
    for i, doc in enumerate(docs):
        doc.metadata.update({"source": str(path), "file_type": "pdf", "page_number": i + 1})
    return docs


def _load_txt(path: Path) -> list[Document]:
    docs = TextLoader(str(path), encoding="utf-8").load()
    for doc in docs:
        doc.metadata.update({"source": str(path), "file_type": "txt"})
    return docs


def _flatten_json(value: object) -> str:
    """Create a normalized text representation for arbitrary JSON values."""
    return json.dumps(value, ensure_ascii=True, indent=2)


def _load_json(path: Path) -> list[Document]:
    """Load JSON via JSONLoader, with a robust fallback if jq-based parsing fails."""
    try:
        docs = JSONLoader(file_path=str(path), jq_schema=".", text_content=False).load()
        for doc in docs:
            if not isinstance(doc.page_content, str):
                doc.page_content = _flatten_json(doc.page_content)
            doc.metadata.update({"source": str(path), "file_type": "json"})
        return docs
    except Exception as exc:  # noqa: BLE001
        logger.warning("JSONLoader failed for %s, using fallback parser. Error: %s", path, exc)
        raw = json.loads(path.read_text(encoding="utf-8"))
        payloads: Iterable[object] = raw if isinstance(raw, list) else [raw]
        docs: list[Document] = []
        for idx, item in enumerate(payloads):
            docs.append(
                Document(
                    page_content=_flatten_json(item),
                    metadata={"source": str(path), "file_type": "json", "record": idx},
                )
            )
        return docs


def load_documents(data_dir: Path) -> list[Document]:
    """Load all supported documents from the data directory."""
    all_docs: list[Document] = []
    for path in discover_files(data_dir):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            loaded = _load_pdf(path)
        elif suffix == ".txt":
            loaded = _load_txt(path)
        elif suffix == ".json":
            loaded = _load_json(path)
        else:
            logger.debug("Skipping unsupported file type: %s", path)
            continue

        logger.info("Loaded %d document objects from %s", len(loaded), path.name)
        all_docs.extend(loaded)

    if not all_docs:
        raise ValueError(f"No supported documents found in {data_dir}")

    logger.info("Total loaded document objects: %d", len(all_docs))
    return all_docs
