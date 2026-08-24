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
from sfcr_extract.ocr_arbiter import OcrCandidate

logger = logging.getLogger(__name__)

# Padding added around each region before cropping for per-region OCR (table
# cells). A zero-margin crop routinely clips the trailing digit or leading
# "-" sign of a table-cell number; Surya's own block cropper pads by the
# same amount for the same reason.
_REGION_PAD = 4


@lru_cache(maxsize=4)
def get_easyocr_reader(langs: tuple[str, ...] = tuple(DEFAULT_OCR_LANGS)):
    import easyocr

    logger.info("Loading EasyOCR reader for languages: %s", langs)
    return easyocr.Reader(list(langs))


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


def easyocr_text_regions(image: np.ndarray, bboxes: list, reader=None) -> list[OcrCandidate]:
    """Run EasyOCR on a list of crop regions within a single image (e.g. table cells).

    Returns one candidate per input bbox, same order, none skipped -- callers
    that combine this with other engines' region lists need them aligned by
    index.
    """
    reader = reader or get_easyocr_reader()
    h, w = image.shape[:2]
    candidates = []

    for bbox in bboxes:
        x1, y1, x2, y2 = (int(float(v)) for v in bbox)
        x1, x2 = max(0, min(x1 - _REGION_PAD, w)), max(0, min(x2 + _REGION_PAD, w))
        y1, y2 = max(0, min(y1 - _REGION_PAD, h)), max(0, min(y2 + _REGION_PAD, h))

        cropped = image[y1:y2, x1:x2]
        if cropped.size == 0:
            candidates.append(OcrCandidate("", "easyocr"))
            continue

        try:
            ocr_results = reader.readtext(cropped)
            text = " ".join(r[1] for r in ocr_results).strip()
        except Exception:
            logger.warning("EasyOCR failed on region", exc_info=True)
            text = ""
        candidates.append(OcrCandidate(text, "easyocr"))

    return candidates


def tesseract_text_regions(image: Image.Image, bboxes: list) -> list[OcrCandidate]:
    """Run Tesseract on a list of crop regions within a single PIL image."""
    w, h = image.size
    candidates = []

    for bbox in bboxes:
        x1, y1, x2, y2 = (float(v) for v in bbox)
        x1, x2 = max(0, x1 - _REGION_PAD), min(w, x2 + _REGION_PAD)
        y1, y2 = max(0, y1 - _REGION_PAD), min(h, y2 + _REGION_PAD)

        if x2 <= x1 or y2 <= y1:
            candidates.append(OcrCandidate("", "tesseract"))
            continue

        candidates.append(OcrCandidate(tesseract_text(image.crop((x1, y1, x2, y2))), "tesseract"))

    return candidates
