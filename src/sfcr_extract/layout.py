"""Stage 1: layout detection (Surya) + per-block OCR ensemble.

Mirrors `analyze_pdf_simple` from the original prod-sfcr notebook: render
each PDF page, detect layout blocks, OCR every block, and keep the best
reading. Three engines feed the arbiter (`ocr_arbiter.pick_best`), in
priority order: Surya's own recognition model (purpose-built VLM OCR, and
free to compute — it shares layout detection's already-running server),
then Tesseract, then EasyOCR as fallbacks. Output is one CSV of blocks plus
page visualizations, per insurer.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from sfcr_extract.ocr_arbiter import OcrCandidate, pick_best
from sfcr_extract.ocr_engines import easyocr_text, get_easyocr_reader, tesseract_text
from sfcr_extract.pdf_convert import pdf_to_images
from sfcr_extract.surya_recognition import get_recognition_predictor, recognize_page

logger = logging.getLogger(__name__)

# Surya's layout model is VLM-backed and auto-picks a serving backend: vllm
# (spawned via Docker) on CUDA hosts, llamacpp (a local llama-server binary)
# elsewhere. The vllm/Docker path fails on unprivileged containers (e.g. any
# rented Vast.ai/RunPod instance) since Docker-in-Docker isn't available
# there. We only ever provide a llama-server binary, so pin that backend
# unconditionally rather than let auto-detection pick a path that can't work.
os.environ.setdefault("SURYA_INFERENCE_BACKEND", "llamacpp")

_BLOCK_COLORS = ["red", "blue", "green", "orange", "purple", "brown", "pink", "cyan"]


@lru_cache(maxsize=1)
def get_layout_predictor():
    from surya.layout import LayoutPredictor

    logger.info("Loading Surya layout model")
    return LayoutPredictor()


def process_single_page(
    page_image: Image.Image, page_num: int, predictor, easyocr_reader, recognition_predictor
) -> list[dict]:
    prediction = predictor([page_image])[0]
    # One batched call for every block on the page — recognize_page() can't be
    # called per-block, it needs the full page + layout result together.
    surya_candidates = recognize_page(page_image, prediction, recognition_predictor)

    blocks = []
    for i, box in enumerate(prediction.bboxes):
        bbox = box.bbox
        block_image = page_image.crop((bbox[0], bbox[1], bbox[2], bbox[3]))

        tess_text = tesseract_text(block_image)
        easy_text = easyocr_text(block_image, easyocr_reader)
        surya_cand = surya_candidates[i]

        best = pick_best(
            [surya_cand, OcrCandidate(tess_text, "tesseract"), OcrCandidate(easy_text, "easyocr")]
        )

        blocks.append(
            {
                "page_number": page_num,
                "block_id": f"p{page_num}_b{i + 1}",
                "page_block_id": i + 1,
                "layout_type": box.label,
                "x": bbox[0],
                "y": bbox[1],
                "width": bbox[2] - bbox[0],
                "height": bbox[3] - bbox[1],
                "area": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
                "surya_text": surya_cand.text,
                "tesseract_text": tess_text,
                "easyocr_text": easy_text,
                "best_text": best.text,
                "best_engine": best.engine,
                "surya_char_count": len(surya_cand.text),
                "tesseract_char_count": len(tess_text),
                "easyocr_char_count": len(easy_text),
                "has_text": len(best.text) > 0,
            }
        )

    logger.info("Page %d: %d blocks", page_num, len(blocks))
    return blocks


def create_page_visualization(page_image: Image.Image, page_blocks: list[dict], page_num: int, output_dir: Path) -> None:
    img_copy = page_image.copy()
    draw = ImageDraw.Draw(img_copy)

    for block in page_blocks:
        color = _BLOCK_COLORS[(block["page_block_id"] - 1) % len(_BLOCK_COLORS)]
        bbox = [block["x"], block["y"], block["x"] + block["width"], block["y"] + block["height"]]
        draw.rectangle(bbox, outline=color, width=2)

        label = str(block["page_block_id"])
        if block["has_text"]:
            label += "*"
        draw.text((block["x"], block["y"] - 15), label, fill=color)

    viz_path = output_dir / "visualizations" / f"page_{page_num:03d}_analysis.jpg"
    img_copy.save(viz_path)


def create_summary_report(df: pd.DataFrame, output_dir: Path) -> None:
    lines = [
        "PDF ANALYSIS SUMMARY REPORT",
        "=" * 50,
        "",
        f"Total pages processed: {df['page_number'].nunique()}",
        f"Total blocks detected: {len(df)}",
        f"Blocks with text: {df['has_text'].sum()}",
        f"Text extraction success rate: {df['has_text'].mean() * 100:.1f}%",
        "",
        "LAYOUT TYPES FOUND:",
    ]
    for layout_type, count in df["layout_type"].value_counts().items():
        lines.append(f"  {layout_type}: {count}")

    lines += ["", "PAGE STATISTICS:"]
    page_stats = df.groupby("page_number").agg(
        {"block_id": "count", "has_text": "sum", "area": "mean"}
    ).round(1)
    page_stats.columns = ["Total_Blocks", "Blocks_With_Text", "Avg_Block_Area"]
    lines.append(page_stats.to_string())

    lines += ["", "OCR ENGINE COMPARISON:"]
    surya_ok = (df["surya_char_count"] > 0).sum()
    tess_ok = (df["tesseract_char_count"] > 0).sum()
    easy_ok = (df["easyocr_char_count"] > 0).sum()
    lines.append(f"Surya successful extractions: {surya_ok}/{len(df)} ({surya_ok / len(df) * 100:.1f}%)")
    lines.append(f"Tesseract successful extractions: {tess_ok}/{len(df)} ({tess_ok / len(df) * 100:.1f}%)")
    lines.append(f"EasyOCR successful extractions: {easy_ok}/{len(df)} ({easy_ok / len(df) * 100:.1f}%)")

    lines += ["", "WINNING ENGINE (chosen as best_text):"]
    for engine, count in df["best_engine"].value_counts().items():
        lines.append(f"  {engine}: {count} ({count / len(df) * 100:.1f}%)")

    (output_dir / "summary_report.txt").write_text("\n".join(lines))


def process_pdf_complete(pdf_path: str | Path, output_dir: Path) -> pd.DataFrame:
    output_dir = Path(output_dir)
    (output_dir / "page_images").mkdir(parents=True, exist_ok=True)
    (output_dir / "visualizations").mkdir(parents=True, exist_ok=True)

    pages = pdf_to_images(pdf_path)
    predictor = get_layout_predictor()
    recognition_predictor = get_recognition_predictor()
    easyocr_reader = get_easyocr_reader()

    all_blocks = []
    for page_num, page_image in enumerate(pages, start=1):
        page_image.save(output_dir / "page_images" / f"page_{page_num:03d}.jpg")

        page_blocks = process_single_page(
            page_image, page_num, predictor, easyocr_reader, recognition_predictor
        )
        all_blocks.extend(page_blocks)
        create_page_visualization(page_image, page_blocks, page_num, output_dir)

    df = pd.DataFrame(all_blocks)
    df.to_csv(output_dir / "pdf_analysis_complete.csv", index=False)
    create_summary_report(df, output_dir)

    logger.info("Done: %d blocks across %d pages -> %s", len(df), len(pages), output_dir)
    return df


def analyze_pdf_simple(pdf_path: str | Path, insurer: str, output_dir: Path) -> pd.DataFrame:
    logger.info("Processing %s (%s)", pdf_path, insurer)
    return process_pdf_complete(pdf_path, output_dir)
