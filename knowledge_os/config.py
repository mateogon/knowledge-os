from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CALIBRE_PATH = Path(r"C:\Program Files\Calibre2\ebook-convert.exe")


@dataclass(frozen=True)
class Settings:
    project_root: Path
    library_path: Path
    db_path: Path
    calibre_path: str


def load_settings(project_root: Path | None = None) -> Settings:
    root = (project_root or Path.cwd()).resolve()
    library_path = Path(os.getenv("KOS_LIBRARY_PATH", root / "library")).resolve()
    db_path = Path(os.getenv("KOS_DB_PATH", library_path / "knowledge_os.db")).resolve()
    calibre_path = os.getenv("KOS_CALIBRE_PATH", str(DEFAULT_CALIBRE_PATH))
    return Settings(
        project_root=root,
        library_path=library_path,
        db_path=db_path,
        calibre_path=calibre_path,
    )
