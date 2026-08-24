# sfcr-extract

OCR pipeline to extract text and tables from insurers' SFCR reports (PDF).
Originally a set of Google Colab notebooks; refactored into a proper
[uv](https://docs.astral.sh/uv/) Python package that runs locally on macOS
and on a GPU VM without changes.

## Pipeline

For each insurer PDF, three stages run in sequence (`sfcr_extract/pipeline.py`):

1. **Layout + block OCR** (`layout.py`) — render every page to an image,
   detect layout blocks with Surya, then OCR each block with an engine
   ensemble (`ocr_arbiter.py`): Surya's own recognition model first (shares
   the layout model's already-running server, so free to compute), falling
   back to Tesseract then EasyOCR when Surya skips a block (pictures,
   diagrams) or returns nothing usable. Produces `pdf_analysis_complete.csv`
   (with each engine's raw output plus `best_engine`/`best_text`) and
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
brew install tesseract tesseract-lang poppler llama.cpp
```

(`tesseract-lang` adds the French traineddata — Tesseract is run with
`lang="fra+eng"`; without it, French text is OCR'd as English and comes out
noticeably worse.)

(On a Linux GPU VM: `apt-get install -y tesseract-ocr poppler-utils`, plus
`llama.cpp` — see https://github.com/ggml-org/llama.cpp/releases or build
from source.)

`llama.cpp` is required because Surya's layout model now runs as a local
GGUF model served through `llama-server`; on first run it downloads the
model weights (~a few GB) from Hugging Face into `~/.cache/huggingface`.
Set `HF_TOKEN` to avoid unauthenticated-request rate limits.

**On a GPU VM, `llama.cpp` must be built from source with CUDA**, not
installed from a package manager (no prebuilt CUDA binary is reliably
available). This also builds the GPU-accelerated `llama-server`:

```bash
apt-get update && apt-get install -y tesseract-ocr poppler-utils \
    tesseract-ocr-fra build-essential cmake ninja-build git
cd /opt && git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -G Ninja
cmake --build build --config Release -j "$(nproc)" --target llama-server
ln -s "$PWD/build/bin/llama-server" /usr/local/bin/llama-server
```

This needs the CUDA toolkit (`nvcc`) on the box — true of most GPU rental
images (RunPod/Vast.ai "PyTorch"/"CUDA devel" templates, AWS Deep Learning
AMIs, etc). Verify with `nvcc --version` before building.

**Backend pinning:** `layout.py` sets `SURYA_INFERENCE_BACKEND=llamacpp` at
import time. Left on `auto`, Surya's own backend selection prefers `vllm`
(spawned via Docker) whenever CUDA is available — which fails with
`docker binary not found` on unprivileged rented containers (Vast.ai,
RunPod, etc. don't support Docker-in-Docker). Pinning to `llamacpp` keeps
it on the `llama-server` binary above on every platform.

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

## Running on a rented GPU VM (e.g. Vast.ai)

No code changes needed — same package, same CLI. Rough flow, validated on a
Vast.ai RTX 4090 instance (Ubuntu 24.04, CUDA 12.8 preinstalled):

1. Rent an instance with a single GPU with >= 16GB VRAM, direct SSH enabled,
   your SSH public key attached to the instance (Vast.ai: *Instances* →
   key icon → *Manage SSH Keys* → add the key, or paste it into
   `~/.ssh/authorized_keys` via their web terminal if the dashboard doesn't
   pick it up).
2. Get the mapped SSH port from *Instances* → the IP badge → *IP & Port
   Info* (Vast.ai NATs container port `22` to a random public port — it's
   **not** 22).
3. Sync the project over (no need to push/pull through GitHub):
   ```bash
   ssh -p <PORT> root@<IP> "mkdir -p /workspace/sfcr-extract"
   rsync -az -e "ssh -p <PORT>" --exclude='.venv' --exclude='.git' \
       --exclude='output' --exclude='Assureurs' \
       ./ root@<IP>:/workspace/sfcr-extract/
   ```
   Then sync the PDFs separately (they're gitignored, and usually you only
   want a subset rather than the whole `Assureurs/` tree):
   ```bash
   rsync -az -e "ssh -p <PORT>" ./Assureurs/ root@<IP>:/workspace/sfcr-extract/Assureurs/
   ```
4. Install system deps + build `llama-server` with CUDA (see above), then
   `uv sync` inside `/workspace/sfcr-extract`.
5. `TORCH_DEVICE=cuda uv run sfcr-extract run Assureurs/2023/AXA.pdf --insurer AXA -v`
   (or `run-year 2023` for every PDF in a year folder).
6. Pull the results back down to your Mac:
   ```bash
   rsync -az -e "ssh -p <PORT>" root@<IP>:/workspace/sfcr-extract/output/ ./output/
   ```

Manage the instance when done:
- **Stop** halts GPU billing but keeps the disk (still billed) — use this if
  you'll come back to it.
- **Destroy** deletes it entirely (nothing persists unless you copied results
  out first, e.g. `rsync` back or `scp`).

## Data

`Assureurs/{year}/*.pdf` holds the source reports and is gitignored — it's
not committed to this repo. Keep your own copies locally or sync them
separately (e.g. from the original Google Drive folder).
