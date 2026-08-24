"""Ensemble decision logic: pick the best reading among several OCR engines.

Each engine module (`ocr_engines.py`, `surya_recognition.py`, ...) produces
`OcrCandidate`s; `pick_best()` arbitrates between them. Adding a new engine
means writing a function that returns `OcrCandidate`s and including it in the
list passed to `pick_best()` — nothing here needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass

# Longest whitespace-separated token beyond which text is treated as OCR
# garbage rather than real content. Tesseract occasionally fails to insert
# spaces across dot-leader runs (table-of-contents lines like "Section ....
# 12"), producing one 100+ character token; real French/English text in this
# corpus never exceeds ~30 chars for its longest word.
_MAX_PLAUSIBLE_WORD_LEN = 40


def is_degenerate_text(text: str) -> bool:
    """True if `text` looks like OCR garbage rather than real content."""
    words = text.split()
    return bool(words) and max(len(w) for w in words) > _MAX_PLAUSIBLE_WORD_LEN


@dataclass
class OcrCandidate:
    text: str
    engine: str
    confidence: float | None = None  # 0-1 if the engine provides one, else None


def pick_best(candidates: list[OcrCandidate]) -> OcrCandidate:
    """Cascade over `candidates` in priority order (earlier = preferred).

    Returns the first non-empty candidate that isn't flagged as degenerate.
    If every candidate is empty or degenerate, falls back to the longest
    text — still better than returning nothing.
    """
    for c in candidates:
        if c.text and not is_degenerate_text(c.text):
            return c
    return max(candidates, key=lambda c: len(c.text))
