"""PDF -> page images."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from sfcr_extract.config import PDF_RENDER_DPI

logger = logging.getLogger(__name__)


def pdf_to_images(pdf_path: str | Path, dpi: int = PDF_RENDER_DPI) -> list[Image.Image]:
    """Render every page of a PDF to a PIL image.

    Tries pdf2image (poppler) first since it renders faster; falls back to
    PyMuPDF, which ships its own PDF engine and needs no system dependency.
    """
    try:
        from pdf2image import convert_from_path

        pages = convert_from_path(str(pdf_path), dpi=dpi)
        logger.info("Converted %d pages with pdf2image", len(pages))
        return pages
    except Exception:
        logger.warning("pdf2image failed, falling back to PyMuPDF", exc_info=True)
        pages = _pdf_to_images_fitz(pdf_path, dpi=dpi)
        logger.info("Converted %d pages with PyMuPDF", len(pages))
        return pages


def _pdf_to_images_fitz(pdf_path: str | Path, dpi: int = PDF_RENDER_DPI) -> list[Image.Image]:
    import io

    import fitz  # PyMuPDF

    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)

    pages = []
    with fitz.open(str(pdf_path)) as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=matrix)
            pages.append(Image.open(io.BytesIO(pix.tobytes("ppm"))).copy())
    return pages
