"""End-to-end orchestration: layout+OCR -> table crop -> table extraction.

Equivalent to the three loops chained together in prod-sfcr.ipynb.
"""

from __future__ import annotations

import logging
from pathlib import Path

from sfcr_extract.config import DEFAULT_ASSUREURS_DIR, DEFAULT_OUTPUT_DIR, insurer_output_dir
from sfcr_extract.layout import analyze_pdf_simple
from sfcr_extract.table_crop import crop_tables_for_insurer
from sfcr_extract.table_extract import process_images_batch

logger = logging.getLogger(__name__)


def run_insurer(pdf_path: str | Path, insurer: str, output_root: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Run the full 3-stage pipeline for a single insurer PDF."""
    output_dir = insurer_output_dir(insurer, output_root)

    logger.info("[%s] stage 1/3: layout detection + block OCR", insurer)
    analyze_pdf_simple(pdf_path, insurer, output_dir)

    logger.info("[%s] stage 2/3: cropping table regions", insurer)
    crop_tables_for_insurer(output_dir)

    logger.info("[%s] stage 3/3: table structure + cell OCR", insurer)
    process_images_batch(output_dir / "tables_images", output_dir / "tables_csv")

    logger.info("[%s] done -> %s", insurer, output_dir)
    return output_dir


def run_year(
    year: int | str, assureurs_dir: Path = DEFAULT_ASSUREURS_DIR, output_root: Path = DEFAULT_OUTPUT_DIR
) -> list[Path]:
    """Run the full pipeline for every PDF under `assureurs_dir/{year}/`."""
    year_dir = Path(assureurs_dir) / str(year)
    pdf_paths = sorted(year_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {year_dir}")

    results = []
    for pdf_path in pdf_paths:
        insurer = pdf_path.stem.upper()
        results.append(run_insurer(pdf_path, insurer, output_root))

    return results
