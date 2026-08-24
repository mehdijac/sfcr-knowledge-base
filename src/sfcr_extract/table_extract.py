"""Stage 3: table structure recognition (Surya) + per-cell OCR -> xlsx.

For every cropped table image: detect the row/column grid with Surya's
TableRecPredictor, OCR each cell with EasyOCR, and write the reconstructed
grid to an .xlsx file.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image

from sfcr_extract.ocr_engines import easyocr_text_regions, get_easyocr_reader

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_table_rec_predictor():
    from surya.table_rec import TableRecPredictor

    logger.info("Loading Surya table-recognition model")
    return TableRecPredictor()


def fill_table(cell_texts: list[dict], cells, coords: list[tuple[int, int]], image_name: str, output_dir: Path) -> bool:
    """Assemble OCR'd cells into a grid and write it to `{image_name}.xlsx`.

    Returns False (and logs) if the prediction had no usable cell grid.
    """
    if not cells:
        logger.warning("No table cells detected for %s", image_name)
        return False

    max_row = max(cell.row_id for cell in cells) + 1
    max_col = max(cell.col_id for cell in cells) + 1

    table_data = [["" for _ in range(max_col)] for _ in range(max_row)]
    for text_entry in cell_texts:
        # region_id indexes into `coords`/`cells`; some regions may have been
        # skipped (empty crop) so this can't be a straight zip.
        row, col = coords[text_entry["region_id"]]
        table_data[row][col] = text_entry["text"]

    name = Path(image_name).stem
    pd.DataFrame(table_data).to_excel(Path(output_dir) / f"{name}.xlsx")
    return True


def process_images_batch(images_dir: Path, output_dir: Path) -> int:
    """Run table recognition + OCR on every PNG in `images_dir`.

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
    easyocr_reader = get_easyocr_reader()

    images = [Image.open(p) for p in image_paths]
    predictions = table_rec_predictor(images)

    written = 0
    for image_path, prediction in zip(image_paths, predictions):
        cv_image = cv2.imread(str(image_path))
        cells = prediction.cells
        bboxes = [c.bbox for c in cells]
        coords = [(c.row_id, c.col_id) for c in cells]

        cell_texts = easyocr_text_regions(cv_image, bboxes, easyocr_reader)
        if fill_table(cell_texts, cells, coords, image_path.name, output_dir):
            written += 1

    logger.info("Wrote %d/%d tables -> %s", written, len(image_paths), output_dir)
    return written
