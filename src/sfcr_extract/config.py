"""Paths and runtime settings shared across the pipeline."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ASSUREURS_DIR = PROJECT_ROOT / "Assureurs"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

# Languages passed to EasyOCR. Surya's layout/table models are language-agnostic;
# only the OCR text-reading step needs this.
DEFAULT_OCR_LANGS = ["fr", "en"]

PDF_RENDER_DPI = 300


def torch_device() -> str:
    """Pick the best available torch device (cuda > mps > cpu).

    Surya and EasyOCR both read the TORCH_DEVICE env var if set, so honor
    that first (lets a GPU VM force "cuda" explicitly).
    """
    if "TORCH_DEVICE" in os.environ:
        return os.environ["TORCH_DEVICE"]

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def insurer_output_dir(insurer: str, output_root: Path = DEFAULT_OUTPUT_DIR) -> Path:
    return output_root / f"{insurer.upper()}_analysis"
