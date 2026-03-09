import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    book_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    order_index INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    FOREIGN KEY(book_id) REFERENCES books(id)
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_estimate INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    chunk_hash TEXT NOT NULL,
    embedding_model TEXT NOT NULL DEFAULT '',
    embedding_status TEXT NOT NULL DEFAULT 'pending',
    topic_label TEXT NOT NULL DEFAULT ''
);
"""


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    def upsert_book(self, payload: dict[str, object]) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO books (
                    id,
                    title,
                    author,
                    source_path,
                    source_hash,
                    language,
                    created_at,
                    updated_at,
                    status
                ) VALUES (
                    :id,
                    :title,
                    :author,
                    :source_path,
                    :source_hash,
                    :language,
                    :created_at,
                    :updated_at,
                    :status
                )
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    author=excluded.author,
                    source_path=excluded.source_path,
                    source_hash=excluded.source_hash,
                    language=excluded.language,
                    updated_at=excluded.updated_at,
                    status=excluded.status
                """,
                payload,
            )

    def replace_documents(self, book_id: str, rows: list[dict[str, object]]) -> None:
        with self.connect() as connection:
            connection.execute("DELETE FROM documents WHERE book_id = ?", (book_id,))
            connection.executemany(
                """
                INSERT INTO documents (id, book_id, kind, title, order_index, content_hash)
                VALUES (:id, :book_id, :kind, :title, :order_index, :content_hash)
                """,
                rows,
            )

    def replace_chunks(
        self,
        book_id: str,
        document_ids: list[str],
        rows: list[dict[str, object]],
    ) -> None:
        with self.connect() as connection:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                connection.execute(
                    f"DELETE FROM chunks WHERE document_id IN ({placeholders})",
                    document_ids,
                )
            if rows:
                connection.executemany(
                    """
                    INSERT INTO chunks (
                        id,
                        document_id,
                        chunk_index,
                        text,
                        token_estimate,
                        char_count,
                        start_offset,
                        end_offset,
                        chunk_hash,
                        embedding_model,
                        embedding_status,
                        topic_label
                    ) VALUES (
                        :id,
                        :document_id,
                        :chunk_index,
                        :text,
                        :token_estimate,
                        :char_count,
                        :start_offset,
                        :end_offset,
                        :chunk_hash,
                        :embedding_model,
                        :embedding_status,
                        :topic_label
                    )
                    """,
                    rows,
                )

    def update_chunk_embedding_status(
        self,
        chunk_ids: list[str],
        model_name: str,
        status: str,
    ) -> None:
        if not chunk_ids:
            return
        with self.connect() as connection:
            connection.executemany(
                """
                UPDATE chunks
                SET embedding_model = ?, embedding_status = ?
                WHERE id = ?
                """,
                [(model_name, status, chunk_id) for chunk_id in chunk_ids],
            )
