from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from knowledge_os.config import Settings
from knowledge_os.models import ImportResult
from knowledge_os.services.extract_service import ExtractService
from knowledge_os.services.library_service import LibraryService
from knowledge_os.storage.db import Database
from knowledge_os.storage.files import copy_file, ensure_dir, read_json, write_json
from knowledge_os.storage.hashes import sha256_file

BOOK_EXTENSIONS = {".epub", ".mobi", ".azw3"}
TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_EXTENSIONS = BOOK_EXTENSIONS | TEXT_EXTENSIONS


class ImportService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.library = LibraryService(settings.library_path)
        self.database = Database(settings.db_path)
        self.extractor: ExtractService | None = None
        self.database.initialize()

    def import_source(self, source: str) -> ImportResult:
        source_file = Path(source).expanduser().resolve()
        if not source_file.exists():
            raise FileNotFoundError(f"Source file not found: {source_file}")
        if source_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported format: {source_file.suffix.lower()}. Supported: {supported}"
            )

        source_hash = sha256_file(source_file)
        book_id, book_dir = self.library.resolve_book_dir(source_file)
        source_dir = ensure_dir(book_dir / "source")
        content_dir = ensure_dir(book_dir / "content")
        exports_dir = ensure_dir(book_dir / "exports")
        ensure_dir(book_dir / "derived")
        _ = exports_dir

        metadata_path = book_dir / "metadata.json"
        previous_metadata = read_json(metadata_path) if metadata_path.exists() else {}
        unchanged = previous_metadata.get("source_hash") == source_hash
        metadata_incomplete = self._metadata_needs_refresh(previous_metadata, source_file)

        original_name = f"original{source_file.suffix.lower()}"
        copy_file(source_file, source_dir / original_name)

        source_ext = source_file.suffix.lower()
        if source_ext in BOOK_EXTENSIONS:
            extractor = self._get_extractor()
            normalized_epub, normalized_name, converted = extractor.normalize_to_epub(
                source_file, source_dir
            )
        else:
            normalized_epub = source_file
            normalized_name = original_name
            converted = False

        if unchanged and not metadata_incomplete and list(content_dir.glob("ch_*.txt")):
            metadata = dict(previous_metadata)
            metadata["updated_at"] = self._now()
            metadata["status"] = "ready"
            metadata["source_path"] = str(source_file)
            metadata["source_hash"] = source_hash
            metadata["source_format"] = source_ext.lstrip(".")
            metadata["source_original"] = str(Path("source") / original_name)
            metadata["source_epub"] = (
                str(Path("source") / normalized_name) if source_ext in BOOK_EXTENSIONS else ""
            )
            write_json(metadata_path, metadata)
            self._write_full_book_text(source_dir, content_dir)
            self._upsert_book_record(book_id, metadata)
            return ImportResult(
                book_id=book_id,
                title=str(metadata["title"]),
                author=str(metadata["author"]),
                status="ready",
                chapter_count=int(metadata["chapters"]),
                changed=False,
                book_dir=str(book_dir),
            )

        if source_ext in BOOK_EXTENSIONS:
            chapter_count, extracted = extractor.extract(normalized_epub, content_dir)
            item_kind = "book"
        else:
            chapter_count, extracted = self._extract_text_document(source_file, content_dir)
            item_kind = "document"

        title = extracted["title"].strip() or source_file.stem
        author = extracted["author"].strip() or "Unknown"
        now = self._now()
        metadata = {
            "id": book_id,
            "kind": item_kind,
            "title": title,
            "author": author,
            "language": extracted["language"].strip() or str(previous_metadata.get("language", "")),
            "status": "ready",
            "chapters": chapter_count,
            "cover": extracted["cover"].strip(),
            "source_hash": source_hash,
            "source_path": str(source_file),
            "source_format": source_ext.lstrip("."),
            "source_original": str(Path("source") / original_name),
            "source_epub": (
                str(Path("source") / normalized_name) if source_ext in BOOK_EXTENSIONS else ""
            ),
            "normalized_from_conversion": converted,
            "created_at": str(previous_metadata.get("created_at", now)),
            "updated_at": now,
        }
        write_json(metadata_path, metadata)
        self._write_full_book_text(source_dir, content_dir)
        self._upsert_book_record(book_id, metadata)
        self._replace_document_records(book_id, content_dir)

        return ImportResult(
            book_id=book_id,
            title=title,
            author=author,
            status="ready",
            chapter_count=chapter_count,
            changed=True,
            book_dir=str(book_dir),
        )

    def import_book(self, source: str) -> ImportResult:
        return self.import_source(source)

    def _replace_document_records(self, book_id: str, content_dir: Path) -> None:
        rows: list[dict[str, object]] = []
        for index, chapter_file in enumerate(sorted(content_dir.glob("ch_*.txt")), start=1):
            rows.append(
                {
                    "id": f"{book_id}:chapter:{index}",
                    "book_id": book_id,
                    "kind": "chapter",
                    "title": chapter_file.stem,
                    "order_index": index,
                    "content_hash": sha256_file(chapter_file),
                }
            )
        self.database.replace_documents(book_id, rows)

    def _upsert_book_record(self, book_id: str, metadata: dict[str, object]) -> None:
        self.database.upsert_book(
            {
                "id": book_id,
                "title": str(metadata["title"]),
                "author": str(metadata["author"]),
                "source_path": str(metadata["source_path"]),
                "source_hash": str(metadata["source_hash"]),
                "language": str(metadata.get("language", "")),
                "created_at": str(metadata["created_at"]),
                "updated_at": str(metadata["updated_at"]),
                "status": str(metadata["status"]),
            }
        )

    @staticmethod
    def _write_full_book_text(source_dir: Path, content_dir: Path) -> None:
        chapter_files = sorted(content_dir.glob("ch_*.txt"))
        parts = [
            chapter.read_text(encoding="utf-8", errors="replace").strip()
            for chapter in chapter_files
        ]
        full_text = "\n\n".join(part for part in parts if part).strip()
        (source_dir / "book.full.txt").write_text(
            full_text + ("\n" if full_text else ""),
            encoding="utf-8",
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def _get_extractor(self) -> ExtractService:
        if self.extractor is None:
            self.extractor = ExtractService(self.settings.calibre_path)
        return self.extractor

    @staticmethod
    def _extract_text_document(
        source_file: Path,
        content_dir: Path,
    ) -> tuple[int, dict[str, str]]:
        for candidate in content_dir.glob("ch_*.txt"):
            candidate.unlink(missing_ok=True)

        text = source_file.read_text(encoding="utf-8", errors="replace").strip()
        (content_dir / "ch_001.txt").write_text(text + ("\n" if text else ""), encoding="utf-8")
        return 1, {
            "title": source_file.stem,
            "author": "",
            "cover": "",
            "language": "",
        }

    @staticmethod
    def _metadata_needs_refresh(metadata: dict[str, object], source_file: Path) -> bool:
        if not metadata:
            return True

        title = str(metadata.get("title", "")).strip()
        author = str(metadata.get("author", "")).strip()
        stem = source_file.stem.strip()

        if not title or title == stem:
            return True
        if author in {"", "Unknown"}:
            return True
        return False
