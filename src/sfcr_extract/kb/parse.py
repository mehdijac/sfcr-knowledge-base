"""Read a PDF into positioned blocks: native text layer first, OCR as fallback.

Almost every SFCR in the corpus is a digital PDF with a usable text layer;
reading it directly is exact and ~100x faster than OCR. A page only goes
through OCR when its text layer is missing (scanned) or unusable (broken
font encoding). Every block keeps its page and bounding box in PDF points,
so anything derived from it can point back to the exact spot on the page.
"""

from __future__ import annotations

import io
import itertools
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

MIN_NATIVE_CHARS = 80  # below this a page is treated as scanned
MIN_FIDELITY = 0.9  # rebuilt text must keep 90% of the plain-text words
OCR_DPI = 300
_FR_STOPWORDS = {
    "de",
    "la",
    "le",
    "les",
    "et",
    "des",
    "du",
    "en",
    "à",
    "au",
    "est",
    "sur",
    "pour",
    "par",
    "the",
    "of",
    "and",
}


@dataclass
class Block:
    page: int
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points
    text: str
    kind: str = "text"  # "text" | "table"


@dataclass
class PageResult:
    page: int
    width: float
    height: float
    method: str  # "native" | "ocr:tesseract" | "ocr:surya"
    seconds: float
    blocks: list[Block] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)


def text_layer_is_usable(text: str) -> bool:
    """False for empty layers and for garbage produced by broken font encodings."""
    stripped = text.strip()
    if len(stripped) < MIN_NATIVE_CHARS:
        return False
    words = re.findall(r"[a-zà-ÿ]+", stripped.lower())
    if len(words) < 10:
        return False
    stop_ratio = sum(w in _FR_STOPWORDS for w in words) / len(words)
    return stop_ratio > 0.05


def render_page(page, dpi: int = OCR_DPI) -> Image.Image:
    import pymupdf

    zoom = dpi / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    return Image.open(io.BytesIO(pix.tobytes("ppm"))).convert("RGB")


COLUMN_GAP_PT = 10.0  # horizontal gap between words that marks a new table column


def _group_words_into_lines(words: list[tuple]) -> list[list[tuple]]:
    """Cluster (x0, y0, x1, y1, text) words into visual lines by vertical centre."""
    lines: list[list[tuple]] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        yc, h = (w[1] + w[3]) / 2, max(1.0, w[3] - w[1])
        if lines:
            last = lines[-1]
            lyc = sum((x[1] + x[3]) / 2 for x in last) / len(last)
            if abs(yc - lyc) < 0.5 * h:
                last.append(w)
                continue
        lines.append([w])
    return [sorted(line, key=lambda w: w[0]) for line in lines]


def _line_text(line: list[tuple]) -> str:
    """Join a line's words; a wide horizontal gap becomes a ' | ' column separator."""
    parts = [line[0][4]]
    for prev, w in itertools.pairwise(line):
        parts.append(" | " if w[0] - prev[2] > COLUMN_GAP_PT else " ")
        parts.append(w[4])
    return "".join(parts)


def _is_table_line(text: str) -> bool:
    cells = text.split(" | ")
    return len(cells) >= 2 and sum(bool(re.search(r"\d", c)) or c.strip() in {"N/A", "-", "–"} for c in cells) >= 1


def lines_to_blocks(words: list[tuple], page_no: int) -> list[Block]:
    """Rebuild reading-order blocks from positioned words.

    Lines are grouped into a block while the vertical gap between them stays
    small; a block whose lines are mostly multi-column numeric rows is
    labelled a table. Works the same for native words and OCR words.
    """
    lines = _group_words_into_lines(words)
    blocks: list[Block] = []
    cur: list[tuple[str, tuple]] = []

    def flush():
        if not cur:
            return
        texts = [t for t, _ in cur]
        box = (
            min(b[0] for _, b in cur),
            min(b[1] for _, b in cur),
            max(b[2] for _, b in cur),
            max(b[3] for _, b in cur),
        )
        kind = "table" if len(texts) >= 2 and sum(map(_is_table_line, texts)) / len(texts) >= 0.5 else "text"
        blocks.append(Block(page_no, box, "\n".join(texts), kind))
        cur.clear()

    prev_box = None
    for line in lines:
        text = _line_text(line)
        box = (min(w[0] for w in line), min(w[1] for w in line), max(w[2] for w in line), max(w[3] for w in line))
        height = box[3] - box[1]
        if prev_box is not None:
            gap = box[1] - prev_box[3]
            # Split on a blank-line-sized gap, or when a table starts/stops.
            if gap > 0.9 * height or (_is_table_line(text) != _is_table_line(cur[-1][0]) and len(cur) > 1):
                flush()
        cur.append((text, box))
        prev_box = box
    flush()
    return blocks


def _word_bag(text: str) -> Counter:
    return Counter(re.findall(r"[a-zà-ÿ0-9]{2,}", text.lower()))


def reconstruction_fidelity(blocks: list[Block], reference: str) -> float:
    """Share of the page's words (plain text extraction) found in the rebuilt blocks."""
    ref = _word_bag(reference)
    total = sum(ref.values())
    if not total:
        return 1.0
    return sum((_word_bag("\n".join(b.text for b in blocks)) & ref).values()) / total


def parse_native_page(page, page_no: int, reference: str | None = None) -> tuple[list[Block], str]:
    """Rebuild lines from word positions; fall back to PDF blocks when word geometry is broken.

    Some PDFs (fonts with bogus glyph metrics) return truncated words with
    wrong boxes from word-level extraction while the plain text is intact.
    We check the rebuilt text against the plain text and, if words went
    missing, use the PDF's own text blocks instead (no table-row rebuild,
    but complete text with correct boxes).
    """
    words = [w[:5] for w in page.get_text("words") if w[4].strip()]
    blocks = lines_to_blocks(words, page_no)
    reference = page.get_text() if reference is None else reference
    if reconstruction_fidelity(blocks, reference) >= MIN_FIDELITY:
        return blocks, "native"
    # Tables: line-level geometry from the "dict" extraction is usually still
    # right in these files, so table rows can be rebuilt from it.
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append((*line["bbox"], text))
    tables = [b for b in lines_to_blocks(lines, page_no) if b.kind == "table"]
    fallback = list(tables)
    for x0, y0, x1, y1, text, _, block_type in (b[:7] for b in page.get_text("blocks")):
        text = re.sub(r"[ \t]+", " ", text).strip()
        box = (x0, y0, x1, y1)
        if block_type == 0 and text and not any(_contained(box, t.bbox) for t in tables):
            fallback.append(Block(page_no, box, text))
    fallback.sort(key=lambda b: (round(b.bbox[1] / 5), b.bbox[0]))
    return fallback, "native-blocks"


def _contained(inner, outer, min_share: float = 0.6) -> bool:
    """True if at least `min_share` of box `inner` lies inside box `outer`."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return ix * iy / area >= min_share


def ocr_page_tesseract(image: Image.Image, page_no: int, scale: float) -> list[Block]:
    """OCR a rendered page, grouped into Tesseract's own blocks. `scale` = px per PDF point."""
    import pytesseract

    data = pytesseract.image_to_data(image, lang="fra+eng", output_type=pytesseract.Output.DICT)
    words = []
    for i, word in enumerate(data["text"]):
        if not word.strip() or float(data["conf"][i]) < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append((x / scale, y / scale, (x + w) / scale, (y + h) / scale, word))
    return lines_to_blocks(words, page_no)


def ocr_page_surya(image: Image.Image, page_no: int, scale: float) -> list[Block]:
    """OCR with the original Surya layout + 3-engine ensemble (heavier, GPU recommended)."""
    from sfcr_extract.layout import get_layout_predictor, process_single_page
    from sfcr_extract.ocr_engines import get_easyocr_reader
    from sfcr_extract.surya_recognition import get_recognition_predictor

    rows = process_single_page(
        image, page_no, get_layout_predictor(), get_easyocr_reader(), get_recognition_predictor()
    )
    blocks = []
    for r in rows:
        box = (r["x"] / scale, r["y"] / scale, (r["x"] + r["width"]) / scale, (r["y"] + r["height"]) / scale)
        kind = "table" if r["layout_type"] == "Table" else "text"
        if r["best_text"]:
            blocks.append(Block(page_no, box, r["best_text"], kind=kind))
    return blocks


OCR_ENGINES = {"tesseract": ocr_page_tesseract, "surya": ocr_page_surya}


def parse_pdf(
    pdf_path: str | Path, ocr_engine: str = "tesseract", force_ocr: bool = False, ocr_cache=None
) -> list[PageResult]:
    """Parse every page. `ocr_cache` (optional) has get(page) -> (blocks, seconds) | None and put(page, blocks, seconds)."""
    import pymupdf

    ocr_fn = OCR_ENGINES[ocr_engine]
    results = []
    with pymupdf.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc, start=1):
            t0 = time.perf_counter()
            native_text = page.get_text()
            if not force_ocr and text_layer_is_usable(native_text):
                blocks, method = parse_native_page(page, i, native_text)
            else:
                method = f"ocr:{ocr_engine}"
                cached = ocr_cache.get(i) if ocr_cache else None
                if cached:
                    blocks, seconds = cached
                    results.append(PageResult(i, page.rect.width, page.rect.height, method, seconds, blocks))
                    continue
                blocks = ocr_fn(render_page(page), i, OCR_DPI / 72)
                if ocr_cache:
                    ocr_cache.put(i, blocks, time.perf_counter() - t0)
            results.append(PageResult(i, page.rect.width, page.rect.height, method, time.perf_counter() - t0, blocks))
            logger.debug("page %d: %s, %d blocks", i, method, len(blocks))
    return results
