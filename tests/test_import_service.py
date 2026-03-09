from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from knowledge_os.config import Settings
from knowledge_os.services.extract_service import ExtractionError, ExtractService
from knowledge_os.services.import_service import ImportService


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        library_path=tmp_path / "library",
        db_path=tmp_path / "library" / "knowledge_os.db",
        calibre_path="ebook-convert",
    )


def test_extract_opf_metadata_reads_title_author_and_cover():
    root = ET.fromstring(
        """
        <package xmlns="http://www.idpf.org/2007/opf">
          <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
            <dc:title>Example Title</dc:title>
            <dc:creator>Jane Doe</dc:creator>
            <dc:language>en</dc:language>
            <meta name="cover" content="cover-image-id" />
          </metadata>
          <manifest>
            <item id="cover-image-id" href="images/cover.jpg" media-type="image/jpeg" />
          </manifest>
        </package>
        """
    )

    out = ExtractService._extract_opf_metadata(root, {"cover-image-id": "images/cover.jpg"})

    assert out == {
        "title": "Example Title",
        "author": "Jane Doe",
        "cover": "images/cover.jpg",
        "language": "en",
    }


def test_import_book_requires_supported_extension(tmp_path: Path):
    service = ImportService(make_settings(tmp_path))
    source = tmp_path / "notes.rtf"
    source.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError):
        service.import_book(str(source))


def test_import_book_persists_metadata_and_full_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    service = ImportService(make_settings(tmp_path))
    service.extractor = SimpleNamespace()  # type: ignore[assignment]
    monkeypatch.setattr(
        service,
        "_get_extractor",
        lambda: service.extractor,
    )
    monkeypatch.setattr(
        service.extractor,
        "normalize_to_epub",
        lambda source_file, source_dir: (source_dir / "normalized.epub", "normalized.epub", False),
        raising=False,
    )

    def fake_extract(epub_file: Path, content_dir: Path) -> tuple[int, dict[str, str]]:
        (content_dir / "ch_001.txt").write_text("Chapter one", encoding="utf-8")
        (content_dir / "ch_002.txt").write_text("Chapter two", encoding="utf-8")
        return 2, {
            "title": "Imported Title",
            "author": "Author X",
            "cover": "cover.jpg",
            "language": "en",
        }

    monkeypatch.setattr(service.extractor, "extract", fake_extract, raising=False)

    source = tmp_path / "demo.epub"
    source.write_text("epub-bytes", encoding="utf-8")

    result = service.import_book(str(source))

    assert result.changed is True
    metadata = json.loads(
        (tmp_path / "library" / "demo" / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["title"] == "Imported Title"
    assert metadata["author"] == "Author X"
    assert metadata["chapters"] == 2
    assert metadata["language"] == "en"
    assert (
        tmp_path / "library" / "demo" / "source" / "book.full.txt"
    ).read_text(encoding="utf-8") == "Chapter one\n\nChapter two\n"


def test_reimport_same_book_reuses_existing_chapters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    service = ImportService(make_settings(tmp_path))
    service.extractor = SimpleNamespace()  # type: ignore[assignment]
    monkeypatch.setattr(
        service,
        "_get_extractor",
        lambda: service.extractor,
    )
    monkeypatch.setattr(
        service.extractor,
        "normalize_to_epub",
        lambda source_file, source_dir: (source_dir / "normalized.epub", "normalized.epub", False),
        raising=False,
    )

    calls = {"extract": 0}

    def fake_extract(epub_file: Path, content_dir: Path) -> tuple[int, dict[str, str]]:
        calls["extract"] += 1
        (content_dir / "ch_001.txt").write_text("Chapter one", encoding="utf-8")
        return 1, {"title": "Imported Title", "author": "Author X", "cover": "", "language": ""}

    monkeypatch.setattr(service.extractor, "extract", fake_extract, raising=False)

    source = tmp_path / "demo.epub"
    source.write_text("epub-bytes", encoding="utf-8")

    first = service.import_book(str(source))
    second = service.import_book(str(source))

    assert first.changed is True
    assert second.changed is False
    assert calls["extract"] == 1


def test_reimport_refreshes_incomplete_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    service = ImportService(make_settings(tmp_path))
    service.extractor = SimpleNamespace()  # type: ignore[assignment]
    monkeypatch.setattr(service, "_get_extractor", lambda: service.extractor)
    monkeypatch.setattr(
        service.extractor,
        "normalize_to_epub",
        lambda source_file, source_dir: (source_dir / "normalized.epub", "normalized.epub", False),
        raising=False,
    )

    calls = {"extract": 0}

    def fake_extract(epub_file: Path, content_dir: Path) -> tuple[int, dict[str, str]]:
        calls["extract"] += 1
        (content_dir / "ch_001.txt").write_text("Chapter one", encoding="utf-8")
        return 1, {
            "title": "Recovered Title",
            "author": "Recovered Author",
            "cover": "",
            "language": "en",
        }

    monkeypatch.setattr(service.extractor, "extract", fake_extract, raising=False)

    source = tmp_path / "demo.epub"
    source.write_text("epub-bytes", encoding="utf-8")

    service.import_book(str(source))

    metadata_path = tmp_path / "library" / "demo" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["title"] = source.stem
    metadata["author"] = "Unknown"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    result = service.import_book(str(source))
    refreshed = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert result.changed is True
    assert calls["extract"] == 2
    assert refreshed["title"] == "Recovered Title"
    assert refreshed["author"] == "Recovered Author"


def test_extract_service_raises_when_calibre_missing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("knowledge_os.services.extract_service.shutil.which", lambda _name: None)

    with pytest.raises(ExtractionError):
        ExtractService("")


def test_import_text_document_creates_single_content_file(tmp_path: Path):
    service = ImportService(make_settings(tmp_path))
    source = tmp_path / "notes.md"
    source.write_text("# Title\n\nA short note about courage.", encoding="utf-8")

    result = service.import_source(str(source))

    assert result.chapter_count == 1
    metadata = json.loads(
        (tmp_path / "library" / "notes" / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["kind"] == "document"
    assert metadata["source_format"] == "md"
    assert (tmp_path / "library" / "notes" / "content" / "ch_001.txt").exists()
