from __future__ import annotations

import argparse
import json

from knowledge_os.config import load_settings
from knowledge_os.services.embedding_service import EmbeddingService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name")
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--book-id", action="append", default=[])
    return parser


def main() -> int:
    args = build_parser().parse_args()
    settings = load_settings()
    service = EmbeddingService(settings)

    if args.book_id:
        book_ids = args.book_id
    else:
        book_ids = sorted(
            path.parent.name for path in settings.library_path.glob("*/metadata.json")
        )

    results = []
    for book_id in book_ids:
        result = service.benchmark_model(
            model_name=args.model_name,
            book_id=book_id,
            batch_size=args.batch_size,
            sample_count=args.sample_count,
        )
        results.append(result.to_dict())
        print(
            json.dumps(
                {
                    "book_id": result.book_id if hasattr(result, "book_id") else book_id,
                    "model_name": result.model_name,
                    "texts_per_second": result.texts_per_second,
                    "elapsed_seconds": result.elapsed_seconds,
                    "embedding_dimension": result.embedding_dimension,
                }
            )
        )

    summary_path = (
        settings.library_path / f"benchmark_matrix_{args.model_name.replace('/', '_')}.json"
    )
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": str(summary_path), "books": len(results)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
