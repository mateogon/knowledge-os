from __future__ import annotations

import re

WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def estimate_tokens(text: str) -> int:
    normalized = normalize_whitespace(text)
    if not normalized:
        return 0
    return max(1, round(len(normalized) / 4))


def split_paragraphs(text: str) -> list[str]:
    raw_parts = re.split(r"\n\s*\n+", text)
    return [normalize_whitespace(part) for part in raw_parts if normalize_whitespace(part)]


def split_text_units(text: str, max_tokens_per_unit: int) -> list[str]:
    units: list[str] = []
    for paragraph in split_paragraphs(text):
        if estimate_tokens(paragraph) <= max_tokens_per_unit:
            units.append(paragraph)
            continue

        sentences = [
            normalize_whitespace(sentence)
            for sentence in SENTENCE_SPLIT_RE.split(paragraph)
            if normalize_whitespace(sentence)
        ]
        if len(sentences) <= 1:
            units.append(paragraph)
            continue

        current = ""
        for sentence in sentences:
            candidate = sentence if not current else f"{current} {sentence}"
            if current and estimate_tokens(candidate) > max_tokens_per_unit:
                units.append(current)
                current = sentence
            else:
                current = candidate
        if current:
            units.append(current)
    return units
