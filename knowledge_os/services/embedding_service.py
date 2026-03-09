from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

from knowledge_os.config import Settings
from knowledge_os.models import (
    EmbeddingBenchmarkResult,
    EmbeddingIndexResult,
    RetrievalBenchmarkResult,
    SearchResult,
)
from knowledge_os.storage.db import Database
from knowledge_os.util.ids import slugify

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SEARCH_SCORE_THRESHOLD = 0.35
DEFAULT_SEARCH_MAX_RESULTS = 200


class Encoder(Protocol):
    def encode_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
        ...

    def encode_queries(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
        ...


@dataclass(slots=True)
class ProviderBundle:
    provider_name: str
    encoder: Encoder


class EmbeddingService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.database = Database(settings.db_path)
        self.database.initialize()

    def embed_book(
        self,
        book_id: str,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int = 8,
    ) -> EmbeddingIndexResult:
        book_dir = self.settings.library_path / book_id
        chunks = self._load_chunk_rows(book_id)
        bundle = self._load_provider(model_name)
        texts = [str(row["text"]) for row in chunks]
        vectors = bundle.encoder.encode_documents(texts, batch_size=batch_size)
        dimension = len(vectors[0]) if vectors else 0

        output_path = book_dir / "derived" / f"chunks_embeddings_{slugify(model_name)}.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for chunk, vector in zip(chunks, vectors):
                payload = {
                    "chunk_id": chunk["id"],
                    "document_id": chunk["document_id"],
                    "chapter_name": chunk["chapter_name"],
                    "text": chunk["text"],
                    "embedding": vector,
                    "embedding_model": model_name,
                }
                handle.write(json.dumps(payload) + "\n")

        self.database.update_chunk_embedding_status(
            chunk_ids=[str(chunk["id"]) for chunk in chunks],
            model_name=model_name,
            status="ready",
        )

        return EmbeddingIndexResult(
            book_id=book_id,
            model_name=model_name,
            chunk_count=len(chunks),
            embedding_dimension=dimension,
            output_path=str(output_path),
        )

    def search_book(
        self,
        book_id: str,
        query: str,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        top_k: int | None = DEFAULT_SEARCH_MAX_RESULTS,
        min_score: float = DEFAULT_SEARCH_SCORE_THRESHOLD,
    ) -> SearchResult:
        bundle = self._load_provider(model_name)
        rows, vectors = self._load_embedded_chunks(book_id=book_id, model_name=model_name)
        query_vector = bundle.encoder.encode_queries([query], batch_size=1)[0]
        ranked = self._rank_chunks(
            query_vector=query_vector,
            document_vectors=vectors,
            chunks=rows,
            top_k=top_k,
            min_score=min_score,
        )

        hits: list[dict[str, object]] = []
        for hit in ranked:
            hits.append(
                {
                    "chunk_id": hit["id"],
                    "document_id": hit["document_id"],
                    "chapter_name": hit["chapter_name"],
                    "text": hit["text"],
                    "score": hit["score"],
                }
            )

        return SearchResult(
            book_id=book_id,
            model_name=model_name,
            query=query,
            top_k=top_k,
            min_score=min_score,
            hits=hits,
        )

    def search_library(
        self,
        query: str,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        top_k: int | None = DEFAULT_SEARCH_MAX_RESULTS,
        min_score: float = DEFAULT_SEARCH_SCORE_THRESHOLD,
    ) -> SearchResult:
        bundle = self._load_provider(model_name)
        rows, vectors = self._load_library_embedded_chunks(model_name=model_name)
        query_vector = bundle.encoder.encode_queries([query], batch_size=1)[0]
        ranked = self._rank_chunks(
            query_vector=query_vector,
            document_vectors=vectors,
            chunks=rows,
            top_k=top_k,
            min_score=min_score,
        )

        hits: list[dict[str, object]] = []
        for hit in ranked:
            hits.append(
                {
                    "chunk_id": hit["id"],
                    "document_id": hit["document_id"],
                    "chapter_name": hit["chapter_name"],
                    "book_id": hit["book_id"],
                    "text": hit["text"],
                    "score": hit["score"],
                }
            )

        return SearchResult(
            book_id="*",
            model_name=model_name,
            query=query,
            top_k=top_k,
            min_score=min_score,
            hits=hits,
        )

    def benchmark_model(
        self,
        model_name: str,
        book_id: str,
        batch_size: int = 8,
        sample_count: int = 32,
    ) -> EmbeddingBenchmarkResult:
        book_dir = self.settings.library_path / book_id
        chunks_path = book_dir / "derived" / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks not found for {book_id}. "
                "Run the chunk command before benchmarking embeddings."
            )

        bundle = self._load_provider(model_name)
        texts = self._load_sample_texts(book_id=book_id, sample_count=sample_count)
        started = perf_counter()
        embeddings = bundle.encoder.encode_documents(texts, batch_size=batch_size)
        elapsed = perf_counter() - started

        dimension = len(embeddings[0]) if embeddings else 0
        output_path = book_dir / "derived" / f"embedding_benchmark_{slugify(model_name)}.json"
        result = EmbeddingBenchmarkResult(
            model_name=model_name,
            provider=bundle.provider_name,
            sample_count=len(texts),
            batch_size=batch_size,
            elapsed_seconds=elapsed,
            texts_per_second=(len(texts) / elapsed) if elapsed > 0 else 0.0,
            embedding_dimension=dimension,
            similarity_matrix=self._cosine_similarity_matrix(embeddings[:8]),
            output_path=str(output_path),
        )
        output_path.write_text(
            json.dumps(result.to_dict(), indent=2),
            encoding="utf-8",
        )
        return result

    def benchmark_retrieval(
        self,
        model_name: str,
        book_id: str,
        benchmark_path: str,
        top_k: int = 5,
    ) -> RetrievalBenchmarkResult:
        book_dir = self.settings.library_path / book_id
        chunks = self._load_chunk_rows(book_id)
        bundle = self._load_provider(model_name)
        benchmark_payload = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))

        if book_id not in benchmark_payload:
            raise KeyError(f"No retrieval benchmark queries found for book_id={book_id}")

        queries = benchmark_payload[book_id]
        document_vectors = bundle.encoder.encode_documents(
            [str(row["text"]) for row in chunks],
            batch_size=8,
        )

        hits = 0
        reciprocal_ranks: list[float] = []
        latencies_ms: list[float] = []

        for query_row in queries:
            started = perf_counter()
            query_vector = bundle.encoder.encode_queries([str(query_row["query"])], batch_size=1)[0]
            latencies_ms.append((perf_counter() - started) * 1000.0)

            ranked = self._rank_chunks(
                query_vector=query_vector,
                document_vectors=document_vectors,
                chunks=chunks,
                top_k=top_k,
                min_score=0.0,
            )
            expected = [str(value).lower() for value in query_row["expected_substrings"]]

            rank = 0
            for index, candidate in enumerate(ranked, start=1):
                text = str(candidate["text"]).lower()
                if any(needle in text for needle in expected):
                    rank = index
                    break

            if rank > 0:
                hits += 1
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)

        output_path = book_dir / "derived" / f"retrieval_benchmark_{slugify(model_name)}.json"
        result = RetrievalBenchmarkResult(
            model_name=model_name,
            provider=bundle.provider_name,
            book_id=book_id,
            query_count=len(queries),
            top_k=top_k,
            mean_query_latency_ms=(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0,
            recall_at_k=(hits / len(queries)) if queries else 0.0,
            mrr_at_k=(sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0,
            output_path=str(output_path),
        )
        output_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        return result

    def _load_sample_texts(self, book_id: str, sample_count: int) -> list[str]:
        chunks_path = self.settings.library_path / book_id / "derived" / "chunks.jsonl"
        samples: list[str] = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = json.loads(line)
                samples.append(str(payload["text"]))
                if len(samples) >= sample_count:
                    break
        if not samples:
            raise ValueError(f"No chunk texts available for benchmark: {book_id}")
        return samples

    def _load_embedded_chunks(
        self,
        book_id: str,
        model_name: str,
    ) -> tuple[list[dict[str, object]], list[list[float]]]:
        embeddings_path = (
            self.settings.library_path
            / book_id
            / "derived"
            / f"chunks_embeddings_{slugify(model_name)}.jsonl"
        )
        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Embeddings not found for {book_id} and {model_name}. Run the embed command first."
            )

        rows: list[dict[str, object]] = []
        vectors: list[list[float]] = []
        with embeddings_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = json.loads(line)
                rows.append(
                    {
                        "id": payload["chunk_id"],
                        "document_id": payload["document_id"],
                        "chapter_name": payload["chapter_name"],
                        "book_id": book_id,
                        "text": payload["text"],
                    }
                )
                vectors.append([float(value) for value in payload["embedding"]])
        return rows, vectors

    def _load_library_embedded_chunks(
        self,
        model_name: str,
    ) -> tuple[list[dict[str, object]], list[list[float]]]:
        all_rows: list[dict[str, object]] = []
        all_vectors: list[list[float]] = []
        for metadata_path in sorted(self.settings.library_path.glob("*/metadata.json")):
            book_id = metadata_path.parent.name
            try:
                rows, vectors = self._load_embedded_chunks(book_id=book_id, model_name=model_name)
            except FileNotFoundError:
                continue
            all_rows.extend(rows)
            all_vectors.extend(vectors)
        if not all_rows:
            raise FileNotFoundError(
                f"No embedded chunks found in library for model {model_name}. Run embed first."
            )
        return all_rows, all_vectors

    def _load_chunk_rows(self, book_id: str) -> list[dict[str, object]]:
        chunks_path = self.settings.library_path / book_id / "derived" / "chunks.jsonl"
        rows: list[dict[str, object]] = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                rows.append(json.loads(line))
        if not rows:
            raise ValueError(f"No chunks available for retrieval benchmark: {book_id}")
        return rows

    def _load_provider(self, model_name: str) -> ProviderBundle:
        lowered = model_name.lower()
        if lowered.startswith("google/embeddinggemma-"):
            return ProviderBundle("embeddinggemma", EmbeddingGemmaEncoder(model_name))
        if lowered.startswith("nomic-ai/"):
            return ProviderBundle("sentence-transformers", SentenceTransformerEncoder(model_name))
        return ProviderBundle("sentence-transformers", SentenceTransformerEncoder(model_name))

    @staticmethod
    def _cosine_similarity_matrix(embeddings: list[list[float]]) -> list[list[float]]:
        if not embeddings:
            return []

        def dot(left: list[float], right: list[float]) -> float:
            return sum(a * b for a, b in zip(left, right))

        def norm(vector: list[float]) -> float:
            return sum(value * value for value in vector) ** 0.5

        matrix: list[list[float]] = []
        for left in embeddings:
            left_norm = norm(left)
            row: list[float] = []
            for right in embeddings:
                denom = left_norm * norm(right)
                row.append((dot(left, right) / denom) if denom else 0.0)
            matrix.append(row)
        return matrix

    @staticmethod
    def _rank_chunks(
        query_vector: list[float],
        document_vectors: list[list[float]],
        chunks: list[dict[str, object]],
        top_k: int | None,
        min_score: float,
    ) -> list[dict[str, object]]:
        query_norm = sum(value * value for value in query_vector) ** 0.5
        scored: list[tuple[float, dict[str, object]]] = []
        for vector, chunk in zip(document_vectors, chunks):
            doc_norm = sum(value * value for value in vector) ** 0.5
            denom = query_norm * doc_norm
            score = (
                sum(left * right for left, right in zip(query_vector, vector)) / denom
                if denom
                else 0.0
            )
            if score >= min_score:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        limited = scored[:top_k] if top_k is not None else scored
        ranked: list[dict[str, object]] = []
        for score, chunk in limited:
            ranked.append({**chunk, "score": score})
        return ranked


class SentenceTransformerEncoder:
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers no esta instalado. Instala requirements-embeddings.txt."
            ) from exc

        self.model = SentenceTransformer(model_name, trust_remote_code=True)

    def encode_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
        encode_document = getattr(self.model, "encode_document", None)
        if callable(encode_document):
            vectors = encode_document(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        else:
            vectors = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return vectors.tolist()

    def encode_queries(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
        encode_query = getattr(self.model, "encode_query", None)
        if callable(encode_query):
            vectors = encode_query(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        else:
            vectors = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return vectors.tolist()


class EmbeddingGemmaEncoder:
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers no esta instalado. Instala requirements-embeddings.txt."
            ) from exc

        self.model = SentenceTransformer(model_name, trust_remote_code=True)

    def encode_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
        encode_document = getattr(self.model, "encode_document", None)
        if not callable(encode_document):
            raise RuntimeError(
                "El modelo EmbeddingGemma no expuso encode_document en este entorno."
            )

        vectors = encode_document(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def encode_queries(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
        encode_query = getattr(self.model, "encode_query", None)
        if not callable(encode_query):
            raise RuntimeError(
                "El modelo EmbeddingGemma no expuso encode_query en este entorno."
            )

        vectors = encode_query(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()
