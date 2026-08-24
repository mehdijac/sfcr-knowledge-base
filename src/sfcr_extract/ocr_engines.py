"""Tesseract and EasyOCR wrappers.

EasyOCR readers are expensive to construct (they load model weights), so we
keep one cached reader per language set instead of re-instantiating it on
every call like the original notebooks did.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from PIL import Image

from sfcr_extract.config import DEFAULT_OCR_LANGS

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def get_easyocr_reader(langs: tuple[str, ...] = tuple(DEFAULT_OCR_LANGS)):
    import easyocr

    logger.info("Loading EasyOCR reader for languages: %s", langs)
    return easyocr.Reader(list(langs))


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


def tesseract_text(image: Image.Image) -> str:
    import pytesseract

    try:
        return pytesseract.image_to_string(image, lang="fra+eng", config="--psm 6").strip()
    except Exception:
        logger.warning("Tesseract failed on block", exc_info=True)
        return ""


def easyocr_text(image: Image.Image, reader=None) -> str:
    reader = reader or get_easyocr_reader()
    try:
        results = reader.readtext(np.array(image))
        return " ".join(text for _, text, _ in results)
    except Exception:
        logger.warning("EasyOCR failed on block", exc_info=True)
        return ""


def easyocr_text_regions(image: np.ndarray, bboxes: list, reader=None) -> list[dict]:
    """Run EasyOCR on a list of crop regions within a single image.

    Used for table cells, where every region comes from the same page image
    so we crop with numpy instead of re-opening the file per region.
    """
    reader = reader or get_easyocr_reader()
    h, w = image.shape[:2]
    results = []

    for region_id, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = (int(float(v)) for v in bbox)
        x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
        y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))

        cropped = image[y1:y2, x1:x2]
        if cropped.size == 0:
            continue

        ocr_results = reader.readtext(cropped)
        results.append(
            {
                "bbox": (x1, y1, x2, y2),
                "text": " ".join(r[1] for r in ocr_results).strip(),
                "confidence": [r[2] for r in ocr_results],
                "region_id": region_id,
            }
        )

    return results
