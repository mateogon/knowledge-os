from __future__ import annotations

from pathlib import Path

from knowledge_os.storage.files import ensure_dir
from knowledge_os.util.ids import stem_slug


class LibraryService:
    def __init__(self, library_path: Path) -> None:
        self.library_path = ensure_dir(library_path)

    def resolve_book_dir(self, source_file: Path) -> tuple[str, Path]:
        resolved = source_file.resolve()
        if self.library_path in resolved.parents and resolved.parent.name == "source":
            book_dir = resolved.parent.parent
            return book_dir.name, book_dir
        book_id = stem_slug(source_file)
        return book_id, self.library_path / book_id
