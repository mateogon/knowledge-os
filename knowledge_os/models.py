from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class ImportResult:
    book_id: str
    title: str
    author: str
    status: str
    chapter_count: int
    changed: bool
    book_dir: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class ChunkingResult:
    book_id: str
    chunk_count: int
    output_path: str
    changed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class EmbeddingBenchmarkResult:
    model_name: str
    provider: str
    sample_count: int
    batch_size: int
    elapsed_seconds: float
    texts_per_second: float
    embedding_dimension: int
    similarity_matrix: list[list[float]]
    output_path: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class RetrievalBenchmarkResult:
    model_name: str
    provider: str
    book_id: str
    query_count: int
    top_k: int
    mean_query_latency_ms: float
    recall_at_k: float
    mrr_at_k: float
    output_path: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class EmbeddingIndexResult:
    book_id: str
    model_name: str
    chunk_count: int
    embedding_dimension: int
    output_path: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class SearchResult:
    book_id: str
    model_name: str
    query: str
    top_k: int | None
    min_score: float
    hits: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
