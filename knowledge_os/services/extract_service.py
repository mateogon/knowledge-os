from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from knowledge_os.storage.files import ensure_dir


class ExtractionError(RuntimeError):
    pass


class ExtractService:
    def __init__(self, calibre_executable: str) -> None:
        self.calibre_executable = self._resolve_calibre_executable(calibre_executable)

    @staticmethod
    def _resolve_calibre_executable(configured: str) -> str:
        value = configured.strip()
        if value:
            candidate = Path(value)
            if any(sep in value for sep in ("/", "\\")) or candidate.suffix:
                if candidate.exists():
                    return str(candidate)
            else:
                resolved = shutil.which(value)
                if resolved:
                    return resolved

        resolved = shutil.which("ebook-convert")
        if resolved:
            return resolved
        raise ExtractionError(
            "Calibre 'ebook-convert' no esta disponible. "
            "Configura KOS_CALIBRE_PATH o instalalo en PATH."
        )

    def normalize_to_epub(self, source_file: Path, source_dir: Path) -> tuple[Path, str, bool]:
        ensure_dir(source_dir)
        source_ext = source_file.suffix.lower()
        if source_ext == ".epub":
            destination = source_dir / "normalized.epub"
            if source_file.resolve() != destination.resolve():
                shutil.copy2(source_file, destination)
            return destination, "normalized.epub", False

        destination = source_dir / "normalized.epub"
        result = subprocess.run(
            [self.calibre_executable, str(source_file), str(destination)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0 or not destination.exists():
            message = (result.stderr or result.stdout or "Calibre conversion failed").strip()
            raise ExtractionError(message)
        return destination, "normalized.epub", True

    def extract(self, epub_file: Path, content_dir: Path) -> tuple[int, dict[str, str]]:
        ensure_dir(content_dir)
        with tempfile.TemporaryDirectory(prefix="kos_extract_") as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            unpack_result = subprocess.run(
                [self.calibre_executable, str(epub_file), str(tmp_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if unpack_result.returncode != 0:
                raise ExtractionError((unpack_result.stderr or "Calibre unpack failed").strip())

            html_files, metadata = self._ordered_html_files(tmp_dir)
            self._clear_previous_chapters(content_dir)

            chapter_count = 0
            for source_index, html_file in enumerate(html_files, start=1):
                if html_file.stat().st_size < 300:
                    continue
                out_txt = content_dir / f"ch_{chapter_count + 1:03d}.txt"
                self._convert_html_to_txt(html_file, out_txt)
                if out_txt.exists() and out_txt.stat().st_size > 0:
                    chapter_count += 1

            return chapter_count, metadata

    def _ordered_html_files(self, temp_dir: Path) -> tuple[list[Path], dict[str, str]]:
        opf_files = list(temp_dir.rglob("*.opf"))
        if not opf_files:
            fallback = sorted(list(temp_dir.rglob("*.html")) + list(temp_dir.rglob("*.xhtml")))
            return fallback, {"title": "", "author": "", "cover": "", "language": ""}

        opf_path = opf_files[0]
        root = self._parse_opf(opf_path)
        manifest = self._build_manifest(root)
        spine = self._extract_spine(root)
        ordered_html_files: list[Path] = []
        for item_id in spine:
            rel_path = manifest.get(item_id)
            if not rel_path:
                continue
            full_path = (opf_path.parent / rel_path).resolve()
            if full_path.exists():
                ordered_html_files.append(full_path)

        if not ordered_html_files:
            ordered_html_files = sorted(
                list(temp_dir.rglob("*.html")) + list(temp_dir.rglob("*.xhtml"))
            )
        return ordered_html_files, self._extract_opf_metadata(root, manifest)

    @staticmethod
    def _parse_opf(opf_path: Path) -> ET.Element:
        content = opf_path.read_text(encoding="utf-8", errors="replace")
        return ET.fromstring(content)

    @staticmethod
    def _extract_opf_metadata(root: ET.Element, manifest: dict[str, str | None]) -> dict[str, str]:
        title = ""
        author = ""
        cover = ""
        language = ""

        title = ExtractService._first_text_for_names(root, {"title"})
        authors = ExtractService._texts_for_names(root, {"creator"})
        if authors:
            author = ", ".join(authors)
        language = ExtractService._first_text_for_names(root, {"language"})

        cover_id = ""
        for meta_node in ExtractService._iter_local_name(root, "meta"):
            if str(meta_node.get("name", "")).strip().lower() == "cover":
                cover_id = str(meta_node.get("content", "")).strip()
                if cover_id:
                    break

        for item in ExtractService._iter_local_name(root, "item"):
            properties = str(item.get("properties", "")).strip().lower().split()
            if "cover-image" in properties:
                cover = str(item.get("href", "")).strip()
                break

        if not cover and cover_id:
            cover = str(manifest.get(cover_id, "") or "").strip()

        return {"title": title, "author": author, "cover": cover, "language": language}

    @staticmethod
    def _build_manifest(root: ET.Element) -> dict[str, str | None]:
        manifest: dict[str, str | None] = {}
        for item in ExtractService._iter_local_name(root, "item"):
            item_id = item.get("id")
            if item_id:
                manifest[item_id] = item.get("href")
        return manifest

    @staticmethod
    def _extract_spine(root: ET.Element) -> list[str]:
        spine: list[str] = []
        for itemref in ExtractService._iter_local_name(root, "itemref"):
            item_id = itemref.get("idref")
            if item_id:
                spine.append(item_id)
        return spine

    @staticmethod
    def _iter_local_name(root: ET.Element, local_name: str):
        for element in root.iter():
            if ExtractService._local_name(element.tag) == local_name:
                yield element

    @staticmethod
    def _local_name(tag: str) -> str:
        if "}" in tag:
            return tag.rsplit("}", 1)[-1]
        if ":" in tag:
            return tag.rsplit(":", 1)[-1]
        return tag

    @staticmethod
    def _texts_for_names(root: ET.Element, names: set[str]) -> list[str]:
        values: list[str] = []
        for element in root.iter():
            if ExtractService._local_name(element.tag) not in names:
                continue
            if element.text and element.text.strip():
                values.append(element.text.strip())
        return values

    @staticmethod
    def _first_text_for_names(root: ET.Element, names: set[str]) -> str:
        values = ExtractService._texts_for_names(root, names)
        return values[0] if values else ""

    @staticmethod
    def _clear_previous_chapters(content_dir: Path) -> None:
        for candidate in content_dir.glob("ch_*.txt"):
            candidate.unlink(missing_ok=True)

    def _convert_html_to_txt(self, html_file: Path, out_txt: Path) -> None:
        with tempfile.TemporaryDirectory(prefix="kos_html_") as tmp_dir_name:
            isolated_html = Path(tmp_dir_name) / html_file.name
            shutil.copy2(html_file, isolated_html)
            result = subprocess.run(
                [
                    self.calibre_executable,
                    str(isolated_html),
                    str(out_txt),
                    "--txt-output-format=plain",
                    "--smarten-punctuation",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if result.returncode != 0:
                message = (result.stderr or f"Failed to convert {html_file.name}").strip()
                raise ExtractionError(message)

            if out_txt.exists():
                text = out_txt.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    out_txt.write_text(text + os.linesep, encoding="utf-8")
