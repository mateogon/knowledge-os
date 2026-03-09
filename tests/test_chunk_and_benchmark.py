from __future__ import annotations

import json
from pathlib import Path

from knowledge_os.config import Settings
from knowledge_os.services.chunk_service import ChunkService
from knowledge_os.services.embedding_service import EmbeddingService, ProviderBundle


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        library_path=tmp_path / "library",
        db_path=tmp_path / "library" / "knowledge_os.db",
        calibre_path="ebook-convert",
    )


def seed_book(tmp_path: Path) -> str:
    book_id = "demo_book"
    book_dir = tmp_path / "library" / book_id
    (book_dir / "content").mkdir(parents=True)
    (book_dir / "derived").mkdir(parents=True)
    (book_dir / "metadata.json").write_text(
        json.dumps({"title": "Demo Book", "author": "Author X"}),
        encoding="utf-8",
    )
    (book_dir / "content" / "ch_001.txt").write_text(
        "Paragraph one about philosophy.\n\n"
        "Paragraph two expands the argument and introduces a counterexample.\n\n"
        "Paragraph three closes the chapter with practical advice.",
        encoding="utf-8",
    )
    return book_id


def test_chunk_book_writes_jsonl_and_index_state(tmp_path: Path):
    settings = make_settings(tmp_path)
    book_id = seed_book(tmp_path)
    service = ChunkService(settings)

    result = service.chunk_book(book_id, target_tokens=12, overlap_tokens=3)

    assert result.chunk_count >= 2
    chunks_path = tmp_path / "library" / book_id / "derived" / "chunks.jsonl"
    state_path = tmp_path / "library" / book_id / "derived" / "index_state.json"
    assert chunks_path.exists()
    assert state_path.exists()
    first_chunk = json.loads(chunks_path.read_text(encoding="utf-8").splitlines()[0])
    assert first_chunk["document_id"] == f"{book_id}:chapter:1"
    assert first_chunk["embedding_status"] == "pending"


def test_benchmark_model_writes_results(tmp_path: Path, monkeypatch):
    settings = make_settings(tmp_path)
    book_id = seed_book(tmp_path)
    chunk_service = ChunkService(settings)
    chunk_service.chunk_book(book_id, target_tokens=12, overlap_tokens=0)
    service = EmbeddingService(settings)

    class FakeEncoder:
        def encode_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[float(index + 1), float(len(text))] for index, text in enumerate(texts)]

        def encode_queries(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[float(index + 1), float(len(text))] for index, text in enumerate(texts)]

    monkeypatch.setattr(
        service,
        "_load_provider",
        lambda model_name: ProviderBundle("fake", FakeEncoder()),
    )

    result = service.benchmark_model("fake/model", book_id, batch_size=4, sample_count=4)

    assert result.provider == "fake"
    assert result.sample_count >= 1
    assert result.embedding_dimension == 2
    output_path = tmp_path / "library" / book_id / "derived" / "embedding_benchmark_fakemodel.json"
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["model_name"] == "fake/model"


def test_retrieval_benchmark_scores_hits(tmp_path: Path, monkeypatch):
    settings = make_settings(tmp_path)
    book_id = seed_book(tmp_path)
    chunk_service = ChunkService(settings)
    chunk_service.chunk_book(book_id, target_tokens=12, overlap_tokens=0)
    service = EmbeddingService(settings)

    class FakeEncoder:
        def encode_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[1.0, 0.0], [0.0, 1.0]]

        def encode_queries(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(
        service,
        "_load_provider",
        lambda model_name: ProviderBundle("fake", FakeEncoder()),
    )

    benchmark_path = tmp_path / "retrieval.json"
    benchmark_path.write_text(
        json.dumps(
            {
                book_id: [
                    {
                        "query": "philosophy",
                        "expected_substrings": ["philosophy"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = service.benchmark_retrieval("fake/model", book_id, str(benchmark_path), top_k=2)

    assert result.recall_at_k == 1.0
    assert result.mrr_at_k == 1.0


def test_embed_and_search_book(tmp_path: Path, monkeypatch):
    settings = make_settings(tmp_path)
    book_id = seed_book(tmp_path)
    chunk_service = ChunkService(settings)
    chunk_service.chunk_book(book_id, target_tokens=12, overlap_tokens=0)
    service = EmbeddingService(settings)

    class FakeEncoder:
        def encode_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[1.0, 0.0], [0.0, 1.0]]

        def encode_queries(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(
        service,
        "_load_provider",
        lambda model_name: ProviderBundle("fake", FakeEncoder()),
    )

    index_result = service.embed_book(book_id, model_name="fake/model", batch_size=2)
    search_result = service.search_book(
        book_id,
        "philosophy",
        model_name="fake/model",
        top_k=1,
        min_score=0.0,
    )

    assert index_result.chunk_count >= 1
    assert Path(index_result.output_path).exists()
    assert search_result.hits
    assert "philosophy" in search_result.hits[0]["text"].lower()
    assert float(search_result.hits[0]["score"]) >= 0.0


def test_search_library_across_books(tmp_path: Path, monkeypatch):
    settings = make_settings(tmp_path)
    first_book = seed_book(tmp_path)
    second_book = "second_book"
    second_dir = tmp_path / "library" / second_book
    (second_dir / "content").mkdir(parents=True)
    (second_dir / "derived").mkdir(parents=True)
    (second_dir / "metadata.json").write_text(
        json.dumps({"title": "Second Book", "author": "Author Y"}),
        encoding="utf-8",
    )
    (second_dir / "content" / "ch_001.txt").write_text(
        "Journal reflections about courage and change.",
        encoding="utf-8",
    )

    chunk_service = ChunkService(settings)
    chunk_service.chunk_book(first_book, target_tokens=12, overlap_tokens=0)
    chunk_service.chunk_book(second_book, target_tokens=12, overlap_tokens=0)
    service = EmbeddingService(settings)

    class FakeEncoder:
        def encode_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            vectors = []
            for text in texts:
                if "courage" in text.lower():
                    vectors.append([0.0, 1.0])
                else:
                    vectors.append([1.0, 0.0])
            return vectors

        def encode_queries(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[0.0, 1.0] for _ in texts]

    monkeypatch.setattr(
        service,
        "_load_provider",
        lambda model_name: ProviderBundle("fake", FakeEncoder()),
    )

    service.embed_book(first_book, model_name="fake/model", batch_size=2)
    service.embed_book(second_book, model_name="fake/model", batch_size=2)
    result = service.search_library("courage", model_name="fake/model", top_k=1, min_score=0.0)

    assert result.hits
    assert result.hits[0]["book_id"] == second_book


def test_search_threshold_filters_low_score_hits(tmp_path: Path, monkeypatch):
    settings = make_settings(tmp_path)
    book_id = seed_book(tmp_path)
    chunk_service = ChunkService(settings)
    chunk_service.chunk_book(book_id, target_tokens=12, overlap_tokens=0)
    service = EmbeddingService(settings)

    class FakeEncoder:
        def encode_documents(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[1.0, 0.0], [0.2, 0.98]]

        def encode_queries(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(
        service,
        "_load_provider",
        lambda model_name: ProviderBundle("fake", FakeEncoder()),
    )

    service.embed_book(book_id, model_name="fake/model", batch_size=2)
    result = service.search_book(
        book_id,
        "philosophy",
        model_name="fake/model",
        top_k=10,
        min_score=0.5,
    )

    assert len(result.hits) == 1
