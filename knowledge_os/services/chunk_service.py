from __future__ import annotations

import json

from knowledge_os.config import Settings
from knowledge_os.models import ChunkingResult
from knowledge_os.storage.db import Database
from knowledge_os.storage.files import ensure_dir, read_json
from knowledge_os.storage.hashes import sha256_file
from knowledge_os.util.text import estimate_tokens, normalize_whitespace, split_text_units


class ChunkService:
    CHUNKER_VERSION = 2

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.database = Database(settings.db_path)
        self.database.initialize()

    def chunk_book(
        self,
        book_id: str,
        target_tokens: int = 350,
        overlap_tokens: int = 60,
    ) -> ChunkingResult:
        book_dir = self.settings.library_path / book_id
        if not book_dir.exists():
            raise FileNotFoundError(f"Book not found in library: {book_id}")

        metadata = read_json(book_dir / "metadata.json")
        content_dir = book_dir / "content"
        derived_dir = ensure_dir(book_dir / "derived")
        chunks_path = derived_dir / "chunks.jsonl"
        state_path = derived_dir / "index_state.json"

        chapter_files = sorted(content_dir.glob("ch_*.txt"))
        if not chapter_files:
            raise FileNotFoundError(f"No extracted chapters found for book: {book_id}")

        source_state = {
            chapter_file.name: sha256_file(chapter_file)
            for chapter_file in chapter_files
        }
        previous_state = read_json(state_path) if state_path.exists() else {}
        unchanged = (
            previous_state.get("content_hashes") == source_state
            and previous_state.get("target_tokens") == target_tokens
            and previous_state.get("overlap_tokens") == overlap_tokens
            and previous_state.get("chunker_version") == self.CHUNKER_VERSION
        )

        chunk_rows: list[dict[str, object]] = []
        for document_index, chapter_file in enumerate(chapter_files, start=1):
            text = chapter_file.read_text(encoding="utf-8", errors="replace")
            chapter_chunks = self._chunk_text(
                book_id=book_id,
                document_id=f"{book_id}:chapter:{document_index}",
                text=text,
                chapter_name=chapter_file.stem,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
            )
            chunk_rows.extend(chapter_chunks)

        with chunks_path.open("w", encoding="utf-8") as handle:
            for row in chunk_rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")

        self.database.replace_chunks(
            book_id=book_id,
            document_ids=[
                f"{book_id}:chapter:{index}" for index in range(1, len(chapter_files) + 1)
            ],
            rows=chunk_rows,
        )

        state_payload = {
            "book_id": book_id,
            "book_title": metadata.get("title", ""),
            "chunk_count": len(chunk_rows),
            "chunker_version": self.CHUNKER_VERSION,
            "target_tokens": target_tokens,
            "overlap_tokens": overlap_tokens,
            "content_hashes": source_state,
            "chunks_path": str(chunks_path.relative_to(book_dir)),
        }
        state_path.write_text(json.dumps(state_payload, indent=2), encoding="utf-8")

        return ChunkingResult(
            book_id=book_id,
            chunk_count=len(chunk_rows),
            output_path=str(chunks_path),
            changed=not unchanged,
        )

    def _chunk_text(
        self,
        book_id: str,
        document_id: str,
        text: str,
        chapter_name: str,
        target_tokens: int,
        overlap_tokens: int,
    ) -> list[dict[str, object]]:
        normalized = text.replace("\r\n", "\n")
        units = split_text_units(normalized, max_tokens_per_unit=max(80, target_tokens // 2))
        if not units:
            return []

        chunk_rows: list[dict[str, object]] = []
        current_parts: list[str] = []
        current_tokens = 0
        current_start_offset = 0
        cursor = 0

        for unit in units:
            token_estimate = estimate_tokens(unit)
            unit_start = normalized.find(unit, cursor)
            if unit_start < 0:
                unit_start = cursor
            unit_end = unit_start + len(unit)
            cursor = unit_end

            if current_parts and current_tokens + token_estimate > target_tokens:
                chunk_rows.append(
                    self._build_chunk_row(
                        book_id=book_id,
                        document_id=document_id,
                        chapter_name=chapter_name,
                        chunk_index=len(chunk_rows),
                        parts=current_parts,
                        start_offset=current_start_offset,
                    )
                )
                overlap_text = self._make_overlap(current_parts, overlap_tokens)
                current_parts = [overlap_text] if overlap_text else []
                current_tokens = estimate_tokens(overlap_text) if overlap_text else 0
                current_start_offset = max(0, unit_start - len(overlap_text))

            if not current_parts:
                current_start_offset = unit_start

            current_parts.append(unit)
            current_tokens += token_estimate

        if current_parts:
            chunk_rows.append(
                self._build_chunk_row(
                    book_id=book_id,
                    document_id=document_id,
                    chapter_name=chapter_name,
                    chunk_index=len(chunk_rows),
                    parts=current_parts,
                    start_offset=current_start_offset,
                )
            )

        return chunk_rows

    @staticmethod
    def _make_overlap(parts: list[str], overlap_tokens: int) -> str:
        if overlap_tokens <= 0 or not parts:
            return ""
        combined = " ".join(parts)
        words = combined.split()
        if not words:
            return ""
        return " ".join(words[-overlap_tokens:])

    @staticmethod
    def _build_chunk_row(
        book_id: str,
        document_id: str,
        chapter_name: str,
        chunk_index: int,
        parts: list[str],
        start_offset: int,
    ) -> dict[str, object]:
        text = normalize_whitespace("\n\n".join(parts))
        end_offset = start_offset + len(text)
        return {
            "id": f"{document_id}:chunk:{chunk_index}",
            "document_id": document_id,
            "chapter_name": chapter_name,
            "chunk_index": chunk_index,
            "text": text,
            "token_estimate": estimate_tokens(text),
            "char_count": len(text),
            "start_offset": start_offset,
            "end_offset": end_offset,
            "chunk_hash": sha256_file_from_text(text),
            "embedding_model": "",
            "embedding_status": "pending",
            "topic_label": "",
            "book_id": book_id,
        }


def sha256_file_from_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
