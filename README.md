# sfcr-extract

OCR pipeline to extract text and tables from insurers' SFCR reports (PDF).
Originally a set of Google Colab notebooks; refactored into a proper
[uv](https://docs.astral.sh/uv/) Python package that runs locally on macOS
and on a GPU VM without changes.

## Pipeline

For each insurer PDF, three stages run in sequence (`sfcr_extract/pipeline.py`):

1. **Layout + block OCR** (`layout.py`) — render every page to an image,
   detect layout blocks with Surya, OCR each block with both Tesseract and
   EasyOCR, keep the longer result. Produces `pdf_analysis_complete.csv` and
   per-page visualizations.
2. **Table cropping** (`table_crop.py`) — read that CSV, crop out every block
   labeled `Table` into its own PNG.
3. **Table structure + cell OCR** (`table_extract.py`) — run Surya's table
   recognition model on each cropped table to get the row/column grid, OCR
   each cell with EasyOCR, write the result to `.xlsx`.

Output for an insurer named `AXA` lands in `output/AXA_analysis/`:

```
output/AXA_analysis/
├── page_images/               # one JPG per PDF page
├── visualizations/             # layout boxes drawn over each page
├── tables_images/              # cropped table PNGs
├── tables_csv/                 # one .xlsx per detected table
├── pdf_analysis_complete.csv   # every layout block + OCR text
└── summary_report.txt
```

The `legacy/notebooks/` folder keeps the original Colab notebooks as-is for
reference. `docling-extract.ipynb` (an alternate Docling-based markdown
extraction experiment, unrelated to the pipeline above) was intentionally
left un-refactored — it references a function that was never defined in the
notebook.

## Setup

### System dependencies

```bash
brew install tesseract poppler llama.cpp
```

(On a Linux GPU VM: `apt-get install -y tesseract-ocr poppler-utils`, plus
`llama.cpp` — see https://github.com/ggml-org/llama.cpp/releases or build
from source.)

`llama.cpp` is required because Surya's layout model now runs as a local
GGUF model served through `llama-server`; on first run it downloads the
model weights (~a few GB) from Hugging Face into `~/.cache/huggingface`.
Set `HF_TOKEN` to avoid unauthenticated-request rate limits.

### Python environment

```bash
uv sync
```

This installs everything, including `torch`. On macOS it resolves the CPU/MPS
build; on a CUDA-enabled Linux VM the standard PyPI `torch` wheel already
ships with CUDA support, no extra index needed.

Surya and EasyOCR both auto-detect the best device (CUDA > MPS > CPU). To
force one explicitly, set `TORCH_DEVICE` before running:

```bash
export TORCH_DEVICE=mps   # or cuda / cpu
```

## Usage

```bash
# Full pipeline for one PDF
uv run sfcr-extract run Assureurs/2023/AXA.pdf --insurer AXA

# Full pipeline for every PDF under Assureurs/2023/
uv run sfcr-extract run-year 2023

# Run a single stage
uv run sfcr-extract layout Assureurs/2023/AXA.pdf --insurer AXA
uv run sfcr-extract crop-tables --insurer AXA
uv run sfcr-extract tables --insurer AXA
```

All commands accept `--output-root` to change where results are written
(default: `./output`), and `-v` for debug logging.

## Data

`Assureurs/{year}/*.pdf` holds the source reports and is gitignored — it's
not committed to this repo. Keep your own copies locally or sync them
separately (e.g. from the original Google Drive folder).
