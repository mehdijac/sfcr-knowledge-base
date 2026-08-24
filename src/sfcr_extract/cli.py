"""Command-line entry point.

    sfcr-extract run report.pdf --insurer AXA
    sfcr-extract run-year 2023
    sfcr-extract layout report.pdf --insurer AXA
    sfcr-extract crop-tables --insurer AXA
    sfcr-extract tables --insurer AXA

-v/--output-root go after the subcommand, e.g.:
    sfcr-extract run report.pdf --insurer AXA --output-root /data/out -v
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sfcr_extract.config import DEFAULT_ASSUREURS_DIR, DEFAULT_OUTPUT_DIR, insurer_output_dir
from sfcr_extract.layout import analyze_pdf_simple
from sfcr_extract.pipeline import run_insurer, run_year
from sfcr_extract.table_crop import crop_tables_for_insurer
from sfcr_extract.table_extract import process_images_batch


def build_parser() -> argparse.ArgumentParser:
    # -v/--output-root live only on the subparsers (not the top-level
    # parser): a parent parser attached to both re-applies its own default
    # after the subcommand runs, silently clobbering a value set before it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    common.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_DIR, help="where per-insurer results are written"
    )

    parser = argparse.ArgumentParser(prog="sfcr-extract")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="full pipeline for one PDF", parents=[common])
    p_run.add_argument("pdf_path", type=Path)
    p_run.add_argument("--insurer", required=True)

    p_run_year = sub.add_parser(
        "run-year", help="full pipeline for every PDF under Assureurs/{year}/", parents=[common]
    )
    p_run_year.add_argument("year")
    p_run_year.add_argument("--assureurs-dir", type=Path, default=DEFAULT_ASSUREURS_DIR)

    p_layout = sub.add_parser("layout", help="stage 1: layout detection + block OCR", parents=[common])
    p_layout.add_argument("pdf_path", type=Path)
    p_layout.add_argument("--insurer", required=True)

    p_crop = sub.add_parser("crop-tables", help="stage 2: crop table regions from page images", parents=[common])
    p_crop.add_argument("--insurer", required=True)

    p_tables = sub.add_parser("tables", help="stage 3: table structure + cell OCR -> xlsx", parents=[common])
    p_tables.add_argument("--insurer", required=True)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command == "run":
        run_insurer(args.pdf_path, args.insurer, args.output_root)
    elif args.command == "run-year":
        run_year(args.year, args.assureurs_dir, args.output_root)
    elif args.command == "layout":
        analyze_pdf_simple(args.pdf_path, args.insurer, insurer_output_dir(args.insurer, args.output_root))
    elif args.command == "crop-tables":
        crop_tables_for_insurer(insurer_output_dir(args.insurer, args.output_root))
    elif args.command == "tables":
        out_dir = insurer_output_dir(args.insurer, args.output_root)
        process_images_batch(out_dir / "tables_images", out_dir / "tables_csv")


if __name__ == "__main__":
    main()
