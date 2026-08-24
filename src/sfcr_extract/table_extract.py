"""Stage 3: table structure recognition (Surya) + per-cell OCR ensemble -> xlsx.

For every cropped table image: detect the row/column grid with Surya's
TableRecPredictor, then OCR each cell through the same engine ensemble as
stage 1 (Surya recognition > Tesseract > EasyOCR, via ocr_arbiter.pick_best),
and write the reconstructed grid to an .xlsx file.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image

from sfcr_extract.ocr_arbiter import pick_best
from sfcr_extract.ocr_engines import easyocr_text_regions, get_easyocr_reader, tesseract_text_regions
from sfcr_extract.surya_recognition import get_recognition_predictor, recognize_regions

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_table_rec_predictor():
    from surya.table_rec import TableRecPredictor

    logger.info("Loading Surya table-recognition model")
    return TableRecPredictor()


def fill_table(cell_texts: list[str], cells, image_name: str, output_dir: Path) -> bool:
    """Assemble OCR'd cells (aligned 1:1 with `cells`) into a grid xlsx.

    Returns False (and logs) if the prediction had no usable cell grid.
    """
    if not cells:
        logger.warning("No table cells detected for %s", image_name)
        return False

    max_row = max(cell.row_id for cell in cells) + 1
    max_col = max(cell.col_id for cell in cells) + 1

    table_data = [["" for _ in range(max_col)] for _ in range(max_row)]
    for cell, text in zip(cells, cell_texts):
        table_data[cell.row_id][cell.col_id] = text

    name = Path(image_name).stem
    pd.DataFrame(table_data).to_excel(Path(output_dir) / f"{name}.xlsx")
    return True


def process_images_batch(images_dir: Path, output_dir: Path) -> int:
    """Run table recognition + OCR ensemble on every PNG in `images_dir`.

    Returns the number of tables successfully written.
    """
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(images_dir.glob("*.png"))
    if not image_paths:
        logger.info("No table images found in %s", images_dir)
        return 0

    table_rec_predictor = get_table_rec_predictor()
    recognition_predictor = get_recognition_predictor()
    easyocr_reader = get_easyocr_reader()

    pil_images = [Image.open(p) for p in image_paths]
    predictions = table_rec_predictor(pil_images)

    written = 0
    for image_path, pil_image, prediction in zip(image_paths, pil_images, predictions):
        cells = prediction.cells
        if not cells:
            logger.warning("No table cells detected for %s", image_path.name)
            continue

        bboxes = [c.bbox for c in cells]
        surya_candidates = recognize_regions(pil_image, bboxes, recognition_predictor)
        tess_candidates = tesseract_text_regions(pil_image, bboxes)
        cv_image = cv2.imread(str(image_path))
        easy_candidates = easyocr_text_regions(cv_image, bboxes, easyocr_reader)

        cell_texts = [
            pick_best([surya, tess, easy]).text
            for surya, tess, easy in zip(surya_candidates, tess_candidates, easy_candidates)
        ]

        if fill_table(cell_texts, cells, image_path.name, output_dir):
            written += 1

    logger.info("Wrote %d/%d tables -> %s", written, len(image_paths), output_dir)
    return written
