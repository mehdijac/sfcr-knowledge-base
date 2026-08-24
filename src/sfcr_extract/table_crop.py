"""Stage 2: crop table regions out of full page images.

Reads the block CSV produced by `layout.process_pdf_complete`, keeps blocks
labeled "Table", and crops each one (with a small margin) out of the
corresponding page image.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from PIL import Image

logger = logging.getLogger(__name__)

MARGIN_PX = 15


def crop_table(image_path: Path, x: float, y: float, width: float, height: float, output_path: Path) -> None:
    image = Image.open(image_path)
    img_width, img_height = image.size

    left = max(x - MARGIN_PX, 0)
    top = max(y - MARGIN_PX, 0)
    right = min(img_width, x + width + MARGIN_PX)
    bottom = min(img_height, y + height + MARGIN_PX)

    image.crop((left, top, right, bottom)).save(output_path)


def crop_tables_for_insurer(output_dir: Path) -> int:
    """Crop every "Table" block found for one insurer's analysis output.

    Returns the number of table images written.
    """
    output_dir = Path(output_dir)
    page_images_dir = output_dir / "page_images"
    tables_dir = output_dir / "tables_images"
    tables_dir.mkdir(parents=True, exist_ok=True)

    layouts = pd.read_csv(output_dir / "pdf_analysis_complete.csv")
    tables = layouts[layouts["layout_type"] == "Table"]

    count = 0
    for page_image_path in sorted(page_images_dir.glob("*.jpg")):
        page_num = int(page_image_path.stem.split("_")[1])
        page_tables = tables[tables["block_id"].str.startswith(f"p{page_num}_")]

        for i, row in enumerate(page_tables.itertuples(), start=1):
            out_path = tables_dir / f"page_{page_num}_table_{i}.png"
            crop_table(page_image_path, float(row.x), float(row.y), float(row.width), float(row.height), out_path)
            count += 1

    logger.info("Cropped %d table images -> %s", count, tables_dir)
    return count
