from __future__ import annotations

import re
from pathlib import Path


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", value, flags=re.ASCII)
    compact = re.sub(r"[-\s]+", "_", cleaned).strip("_")
    return compact or "book"


def stem_slug(path: Path) -> str:
    return slugify(path.stem)
