from __future__ import annotations

import argparse
import json
import sys

from knowledge_os.config import load_settings
from knowledge_os.gui.app import run as run_gui
from knowledge_os.services.chunk_service import ChunkService
from knowledge_os.services.embedding_service import DEFAULT_EMBEDDING_MODEL, EmbeddingService
from knowledge_os.services.import_service import ImportService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="knowledge-os")
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser("import", help="Import a book into the library")
    import_parser.add_argument("source", help="Absolute or relative path to .epub/.mobi/.azw3")

    chunk_parser = subparsers.add_parser(
        "chunk",
        help="Chunk an imported book into derived/chunks.jsonl",
    )
    chunk_parser.add_argument("book_id", help="Book id inside library/")
    chunk_parser.add_argument("--target-tokens", type=int, default=350)
    chunk_parser.add_argument("--overlap-tokens", type=int, default=60)

    benchmark_parser = subparsers.add_parser(
        "benchmark-embeddings",
        help="Benchmark an embedding model against a chunked book",
    )
    benchmark_parser.add_argument("book_id", help="Book id inside library/")
    benchmark_parser.add_argument(
        "model_name",
        help="Model id, e.g. sentence-transformers/all-MiniLM-L6-v2",
    )
    benchmark_parser.add_argument("--batch-size", type=int, default=8)
    benchmark_parser.add_argument("--sample-count", type=int, default=32)

    embed_parser = subparsers.add_parser(
        "embed",
        help="Generate and persist embeddings for a chunked book",
    )
    embed_parser.add_argument("book_id", help="Book id inside library/")
    embed_parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    embed_parser.add_argument("--batch-size", type=int, default=8)

    retrieval_parser = subparsers.add_parser(
        "benchmark-retrieval",
        help="Benchmark retrieval quality and query latency for a chunked book",
    )
    retrieval_parser.add_argument("book_id", help="Book id inside library/")
    retrieval_parser.add_argument("model_name", help="Embedding model id")
    retrieval_parser.add_argument("benchmark_path", help="Path to JSON benchmark queries")
    retrieval_parser.add_argument("--top-k", type=int, default=5)

    search_parser = subparsers.add_parser(
        "search",
        help="Semantic search over persisted chunk embeddings",
    )
    search_parser.add_argument("book_id", help="Book id inside library/")
    search_parser.add_argument("query", help="Natural language search query")
    search_parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    search_parser.add_argument("--top-k", type=int, default=200)
    search_parser.add_argument("--min-score", type=float, default=0.35)

    search_all_parser = subparsers.add_parser(
        "search-all",
        help="Semantic search across all embedded books in the library",
    )
    search_all_parser.add_argument("query", help="Natural language search query")
    search_all_parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    search_all_parser.add_argument("--top-k", type=int, default=200)
    search_all_parser.add_argument("--min-score", type=float, default=0.35)

    subparsers.add_parser("gui", help="Launch the desktop GUI")
    return parser


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        return run_gui()

    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "import":
        service = ImportService(settings)
        result = service.import_book(args.source)
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "chunk":
        service = ChunkService(settings)
        result = service.chunk_book(
            book_id=args.book_id,
            target_tokens=args.target_tokens,
            overlap_tokens=args.overlap_tokens,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "benchmark-embeddings":
        service = EmbeddingService(settings)
        result = service.benchmark_model(
            model_name=args.model_name,
            book_id=args.book_id,
            batch_size=args.batch_size,
            sample_count=args.sample_count,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "embed":
        service = EmbeddingService(settings)
        result = service.embed_book(
            book_id=args.book_id,
            model_name=args.model_name,
            batch_size=args.batch_size,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "benchmark-retrieval":
        service = EmbeddingService(settings)
        result = service.benchmark_retrieval(
            model_name=args.model_name,
            book_id=args.book_id,
            benchmark_path=args.benchmark_path,
            top_k=args.top_k,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "search":
        service = EmbeddingService(settings)
        result = service.search_book(
            book_id=args.book_id,
            query=args.query,
            model_name=args.model_name,
            top_k=args.top_k,
            min_score=args.min_score,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "search-all":
        service = EmbeddingService(settings)
        result = service.search_library(
            query=args.query,
            model_name=args.model_name,
            top_k=args.top_k,
            min_score=args.min_score,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "gui":
        return run_gui()

    parser.error(f"Unknown command: {args.command}")
    return 2
