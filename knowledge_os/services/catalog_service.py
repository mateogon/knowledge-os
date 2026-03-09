from __future__ import annotations

from knowledge_os.config import Settings
from knowledge_os.storage.files import read_json


class CatalogService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def list_books(self) -> list[dict[str, object]]:
        books: list[dict[str, object]] = []
        for metadata_path in sorted(self.settings.library_path.glob("*/metadata.json")):
            try:
                metadata = read_json(metadata_path)
            except Exception:
                continue
            book_dir = metadata_path.parent
            books.append(
                {
                    "book_id": book_dir.name,
                    "kind": str(metadata.get("kind", "book")),
                    "title": str(metadata.get("title", book_dir.name)),
                    "author": str(metadata.get("author", "Unknown")),
                    "language": str(metadata.get("language", "")),
                    "chapters": int(metadata.get("chapters", 0) or 0),
                    "status": str(metadata.get("status", "")),
                    "book_dir": str(book_dir),
                }
            )
        return books
