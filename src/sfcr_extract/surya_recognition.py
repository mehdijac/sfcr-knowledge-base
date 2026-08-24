"""Surya's own recognition model as an OCR candidate source.

Shares the same llama-server backend as the layout model (both go through
surya.inference.get_default_manager()), so adding this costs no extra model
download or GPU memory over what layout detection already needs — just more
requests to the already-running server.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from bs4 import BeautifulSoup
from PIL import Image

from sfcr_extract.ocr_arbiter import OcrCandidate

logger = logging.getLogger(__name__)

ENGINE_NAME = "surya"


@lru_cache(maxsize=1)
def get_recognition_predictor():
    from surya.recognition import RecognitionPredictor

    logger.info("Loading Surya recognition model")
    return RecognitionPredictor()


def _html_to_text(html: str) -> str:
    if not html:
        return ""
    return BeautifulSoup(html, "html.parser").get_text(separator=" ", strip=True)


def recognize_page(page_image: Image.Image, layout_result, predictor=None) -> list[OcrCandidate]:
    """OCR every block on one page, in the same order as layout_result.bboxes.

    Must be called once per page (not per block/crop): the underlying API
    batches all of a page's blocks into a single request set for throughput.
    """
    predictor = predictor or get_recognition_predictor()
    try:
        page_result = predictor([page_image], [layout_result], full_page=False)[0]
    except Exception:
        logger.warning("Surya recognition failed on page", exc_info=True)
        return [OcrCandidate("", ENGINE_NAME, confidence=0.0) for _ in layout_result.bboxes]

    candidates = []
    for block in page_result.blocks:
        # `skipped` covers labels Surya never OCRs (Figure/Image/Diagram/...);
        # `error` covers a failed generation for that block specifically.
        text = "" if (block.skipped or block.error) else _html_to_text(block.html)
        candidates.append(OcrCandidate(text, ENGINE_NAME, confidence=block.confidence))
    return candidates


def recognize_regions(image: Image.Image, bboxes: list, predictor=None) -> list[OcrCandidate]:
    """OCR an arbitrary flat list of regions in one image (e.g. table cells).

    `recognize_page` needs a real Surya LayoutResult; this builds a synthetic
    one (label "Text" so nothing gets skipped) and delegates to it, keeping
    every region in a single batched request set like the block-mode API
    requires.
    """
    from surya.layout.schema import LayoutBox, LayoutResult

    if not bboxes:
        return []

    w, h = image.size
    layout_result = LayoutResult(
        bboxes=[
            LayoutBox(polygon=list(bbox), label="Text", raw_label="Text", position=i, count=0)
            for i, bbox in enumerate(bboxes)
        ],
        image_bbox=[0.0, 0.0, float(w), float(h)],
    )
    return recognize_page(image, layout_result, predictor)
