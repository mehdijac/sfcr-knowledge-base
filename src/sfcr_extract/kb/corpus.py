"""Corpus manifest: which PDFs exist, who they belong to, which year they cover.

The folder layout `Assureurs/{year}/` says when a report was *collected*, not
which fiscal year it covers (e.g. `2023/AXA.pdf` is the SFCR for fiscal year
2022, byte-identical to `2022/axa.pdf`). `discover()` therefore hashes every
PDF to drop duplicates and guesses the fiscal year and legal entity from the
first pages. Guesses are written to `corpus.yaml`, which the user can correct
by hand; entries already in the manifest are never overwritten.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = PROJECT_ROOT / "corpus.yaml"
DEFAULT_ASSUREURS_DIR = PROJECT_ROOT / "Assureurs"

# "31 décembre 2023", "31/12/2023", "au 31 DECEMBRE 2023" -> strongest signal.
_YEAR_END = re.compile(r"31\s*(?:d[ée]cembre|/\s*12\s*/)\s*(20\d\d)", re.IGNORECASE)
_YEAR = re.compile(r"\b(20[12]\d)\b")
_EXERCICE = re.compile(r"exercice\s+(20[12]\d)", re.IGNORECASE)
_SFCR_YEAR = re.compile(
    r"(?:SFCR|Solvabilit[ée] et (?:de )?la Situation Financi[èe]re)\D{0,20}(20[12]\d)", re.IGNORECASE
)


@dataclass
class CorpusDoc:
    id: str
    path: str
    sha256: str
    insurer: str
    entity: str
    fiscal_year: int | None
    duplicates: list[str] = field(default_factory=list)
    source_url: str | None = None  # where the PDF was downloaded from (sfcr-extract fetch)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def guess_fiscal_year(first_pages_text: str, folder_year: int | None) -> int | None:
    for pattern in (_YEAR_END, _EXERCICE, _SFCR_YEAR):
        found = Counter(int(y) for y in pattern.findall(first_pages_text))
        if found:
            return found.most_common(1)[0][0]
    years = Counter(int(y) for y in _YEAR.findall(first_pages_text))
    if years:
        return years.most_common(1)[0][0]
    # Collected in year N, SFCRs are published in spring for fiscal year N-1.
    return folder_year - 1 if folder_year else None


def _first_pages_text(path: Path, n: int = 12) -> str:
    """Text of the first pages; the cover is OCR'd when the PDF has no text layer there."""
    import pymupdf

    with pymupdf.open(path) as doc:
        text = "\n".join(doc[i].get_text() for i in range(min(n, len(doc))))
        if len(text.strip()) < 200 and len(doc):
            import pytesseract

            from sfcr_extract.kb.parse import render_page

            text += pytesseract.image_to_string(render_page(doc[0], dpi=150), lang="fra")
        return text


def discover(assureurs_dir: Path = DEFAULT_ASSUREURS_DIR, manifest_path: Path = DEFAULT_MANIFEST) -> list[CorpusDoc]:
    """Scan PDFs, merge with the existing manifest, write it back, return the docs."""
    existing = load_manifest(manifest_path)
    by_sha = {d.sha256: d for d in existing}

    for pdf in sorted(Path(assureurs_dir).glob("*/*.pdf")):
        rel = str(pdf.relative_to(PROJECT_ROOT)) if pdf.is_relative_to(PROJECT_ROOT) else str(pdf)
        sha = sha256_file(pdf)
        if sha in by_sha:
            doc = by_sha[sha]
            if rel != doc.path and rel not in doc.duplicates:
                doc.duplicates.append(rel)
                logger.info("Duplicate of %s: %s", doc.path, rel)
            continue

        folder_year = int(pdf.parent.name) if pdf.parent.name.isdigit() else None
        insurer = pdf.stem.upper()
        fiscal_year = guess_fiscal_year(_first_pages_text(pdf), folder_year)
        doc = CorpusDoc(
            id=f"{slugify(insurer)}-{fiscal_year or 'na'}",
            path=rel,
            sha256=sha,
            insurer=insurer,
            entity=insurer,  # refine by hand in corpus.yaml (e.g. "Cardif Assurance Vie")
            fiscal_year=fiscal_year,
            duplicates=[],
        )
        # Two different files can still map to the same insurer/year.
        while doc.id in {d.id for d in by_sha.values()}:
            doc.id += "-b"
        by_sha[sha] = doc
        logger.info("New document %s (%s)", doc.id, rel)

    docs = sorted(by_sha.values(), key=lambda d: d.id)
    save_manifest(docs, manifest_path)
    return docs


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST) -> list[CorpusDoc]:
    if not Path(manifest_path).exists():
        return []
    raw = yaml.safe_load(Path(manifest_path).read_text()) or {}
    return [CorpusDoc(**{**d, "duplicates": d.get("duplicates") or []}) for d in raw.get("documents", [])]


def save_manifest(docs: list[CorpusDoc], manifest_path: Path = DEFAULT_MANIFEST) -> None:
    header = (
        "# SFCR corpus manifest - generated by `sfcr-extract kb discover`, safe to edit by hand.\n"
        "# entity / fiscal_year are guesses: correct them here, they are never overwritten.\n"
    )
    body = yaml.safe_dump({"documents": [asdict(d) for d in docs]}, allow_unicode=True, sort_keys=False)
    Path(manifest_path).write_text(header + body)
