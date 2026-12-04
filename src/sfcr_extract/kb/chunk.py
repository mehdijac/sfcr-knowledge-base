"""Section-aware chunking of parsed pages.

Every SFCR follows the structure imposed by the Solvency II delegated
regulation (art. 292-298): A Activité et résultats, B Système de
gouvernance, C Profil de risque, D Valorisation à des fins de solvabilité,
E Gestion du capital, each with numbered subsections (A.1, E.2, ...). We
track the current section while walking the blocks, so every chunk knows
which part of the report it comes from, and never straddles two sections.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from sfcr_extract.kb.parse import Block, PageResult

SECTION_TITLES = {
    "A": "Activité et résultats",
    "B": "Système de gouvernance",
    "C": "Profil de risque",
    "D": "Valorisation à des fins de solvabilité",
    "E": "Gestion du capital",
}
_MAIN_KEYWORDS = {
    "A": r"activit",
    "B": r"gouvernance",
    "C": r"profil\s+de\s+risque",
    "D": r"valorisation",
    "E": r"gestion\s+(du\s+capital|des\s+fonds\s+propres)",
}

# "E.2 Capital ...", "A.1 | Activités", "A.ACTIVITÉS ET RÉSULTATS", "C.1.1 | Risque de prime"
_HEADING = re.compile(r"^\s*([A-E])\s*(?:\.\s*(\d{1,2})(?:\.\d{1,2})*)?\s*\.?\s*[–\-:.|]?\s*([A-ZÀ-Ý].{2,120})$")
_NUMBERED_CHAPTER = re.compile(r"^\s*\d{1,2}\s*\.?\s*[|–\-.]?\s*([A-ZÀ-Ý][A-ZÀ-Ý '’\-]{5,80})$")
_TOC_LINE = re.compile(r"(\.\s?){4,}|…{2,}|\s\d{1,3}\s*$")

TARGET_CHARS = 1400
MAX_CHARS = 2400


@dataclass
class Chunk:
    section: str | None
    section_title: str | None
    kind: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    @property
    def pages(self) -> tuple[int, int]:
        return min(b.page for b in self.blocks), max(b.page for b in self.blocks)

    @property
    def boxes(self) -> list[list[float]]:
        return [[b.page, *(round(v, 1) for v in b.bbox)] for b in self.blocks]


def match_heading(line: str) -> tuple[str, str] | None:
    """Return (code, title) if `line` is an SFCR section heading, e.g. ("E.2", "Capital de solvabilité requis")."""
    if _TOC_LINE.search(line) or line.count(" | ") > 1:
        return None
    m = _HEADING.match(line)
    if not m:
        # Some reports number chapters instead ("2 | ACTIVITE ET RESULTATS"):
        # map an upper-case numbered chapter title to its letter by keyword.
        n = _NUMBERED_CHAPTER.match(line)
        if n and n.group(1).isupper():
            for letter, kw in _MAIN_KEYWORDS.items():
                if re.search(kw, n.group(1), re.IGNORECASE):
                    return letter, SECTION_TITLES[letter]
        return None
    letter, num, title = m.group(1), m.group(2), m.group(3).strip(" –-:.")
    if num is None:
        if not re.search(_MAIN_KEYWORDS[letter], title, re.IGNORECASE):
            return None
        return letter, SECTION_TITLES[letter]
    if int(num) > 12 or len(title) < 4 or title[0].islower():
        return None
    return f"{letter}.{int(num)}", title


def _section_key(code: str) -> tuple[str, int]:
    letter, _, num = code.partition(".")
    return letter, int(num) if num else 0


def find_boilerplate(pages: list[PageResult], min_share: float = 0.3) -> set[str]:
    """Running headers/footers: block texts (digits stripped) repeated on many pages."""
    counts = Counter()
    for p in pages:
        counts.update({re.sub(r"\d+", "#", b.text.strip()) for b in p.blocks})
    threshold = max(3, int(min_share * len(pages)))
    return {t for t, n in counts.items() if n >= threshold}


def is_toc_page(page: PageResult) -> bool:
    lines = [line for b in page.blocks for line in b.text.splitlines()]
    return sum(bool(_TOC_LINE.search(line)) and bool(re.match(r"\s*[A-E]\b", line)) for line in lines) >= 4


def _split_block(block: Block) -> list[tuple[Block, tuple[str, str] | None]]:
    """Split a block at every heading line; oversized pieces are cut on line boundaries.

    Returns (piece, heading-or-None) pairs. A block listing three or more
    headings is a summary / table of contents, not real section starts.
    """
    lines = block.text.splitlines()
    headings = [match_heading(line) for line in lines]
    if sum(h is not None for h in headings) >= 3:
        headings = [None] * len(lines)

    pieces: list[tuple[list[str], tuple[str, str] | None]] = []
    for line, heading in zip(lines, headings):
        if heading or not pieces or sum(len(x) + 1 for x in pieces[-1][0]) + len(line) > MAX_CHARS:
            pieces.append(([], heading))
        pieces[-1][0].append(line)
    return [(Block(block.page, block.bbox, "\n".join(ls), block.kind), h) for ls, h in pieces]


def chunk_pages(pages: list[PageResult]) -> list[Chunk]:
    boilerplate = find_boilerplate(pages)
    chunks: list[Chunk] = []
    section, title = None, None
    cur: Chunk | None = None

    def start(kind: str) -> None:
        nonlocal cur
        if cur and cur.blocks:
            chunks.append(cur)
        cur = Chunk(section, title, kind)

    for page in pages:
        if is_toc_page(page):
            continue  # a table of contents only adds noise to retrieval
        for raw_block in page.blocks:
            text = raw_block.text.strip()
            if not text or re.sub(r"\d+", "#", text) in boilerplate or re.fullmatch(r"\d{1,3}", text):
                continue

            for block, heading in _split_block(raw_block):
                if heading:
                    section, title = heading
                    start(block.kind)
                elif (
                    cur is None
                    or (cur.kind != block.kind and len(cur.text) > 200)
                    or len(cur.text) + len(block.text) > (MAX_CHARS if block.kind == "table" else TARGET_CHARS)
                ):
                    start(block.kind)
                cur.blocks.append(block)
                if block.kind == "table":
                    cur.kind = "table"

    if cur and cur.blocks:
        chunks.append(cur)
    return chunks
