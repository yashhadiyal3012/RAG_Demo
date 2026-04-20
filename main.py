"""CLI entrypoint for the production-style RAG application."""

from __future__ import annotations

import argparse
import logging
import sys

from app.pipeline.rag_pipeline import RAGPipeline
from app.utils.config import configure_logging, load_config

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Production-style RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest data and build/rebuild FAISS index")
    ingest_parser.add_argument("--reindex", action="store_true", help="Rebuild index even if one exists")
    ingest_parser.add_argument("--chunk-size", type=int, default=None, help="Override chunk size")
    ingest_parser.add_argument("--chunk-overlap", type=int, default=None, help="Override chunk overlap")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against indexed data")
    ask_parser.add_argument("question", type=str, help="User query")
    ask_parser.add_argument("--top-k", type=int, default=None, help="Override retrieval top-k")
    ask_parser.add_argument(
        "--show-context",
        action="store_true",
        help="Print retrieved chunks before final answer",
    )

    demo_parser = subparsers.add_parser("demo", help="Run practical demo prompt")
    demo_parser.add_argument(
        "--question",
        type=str,
        default="What is the main idea of this document?",
        help="Demo question",
    )
    demo_parser.add_argument("--top-k", type=int, default=None, help="Override retrieval top-k")

    return parser


def run() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = load_config()
    configure_logging(config.log_level)
    pipeline = RAGPipeline(config)

    if args.command == "ingest":
        count = pipeline.ingest(
            reindex=args.reindex,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        if count == 0:
            print("Index already exists. Use --reindex to rebuild.")
        else:
            print(f"Indexed {count} chunks successfully.")
        return 0

    if args.command in {"ask", "demo"}:
        question = args.question
        result = pipeline.ask(question=question, top_k=args.top_k)

        if getattr(args, "show_context", False) or args.command == "demo":
            print("\nRetrieved Chunks:\n")
            for i, chunk in enumerate(result.retrieved_chunks, start=1):
                print(f"[{i}] {chunk}\n")

        print("Final Answer:\n")
        print(result.answer)
        return 0

    logger.error("Unknown command: %s", args.command)
    return 1


if __name__ == "__main__":
    sys.exit(run())
