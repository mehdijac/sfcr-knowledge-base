# sfcr-extract

Turn insurers' **SFCR reports** (Solvency and Financial Condition Reports, Solvency II) into a
**knowledge base you can question**: every answer is generated from the reports and **cites the
exact page and passage it comes from**, and every stage of the pipeline is **measured**.

```
PDF ──► read pages ──► section-aware chunks ──► key figures ──► knowledge graph ──► hybrid search ──► LLM answer
        native text        A.1 … E.6             SCR, MCR,       Insurer→Entity→      BM25 + bge-m3     with [S1] citations,
        or OCR (scans)     tables kept row        ratios, EOF     Report→Section       (Ollama), RRF     numbers checked
                           by row                 + provenance    →Fact→Metric                           against sources
```

Everything is open source and runs locally (SQLite, Ollama). A paid API is optional.

## Quick start

```bash
brew install tesseract tesseract-lang ollama   # Linux: apt-get install tesseract-ocr tesseract-ocr-fra
ollama pull bge-m3                             # embeddings
ollama pull mistral                            # answers (any Ollama chat model works)
uv sync

# put PDFs under Assureurs/<year>/, then:
uv run sfcr-extract discover    # hash, de-duplicate, detect fiscal year -> corpus.yaml (edit entity names there)
uv run sfcr-extract ingest      # parse, chunk, extract facts, build graph, embed (incremental)
uv run sfcr-extract eval all    # OCR / extraction / retrieval scores
uv run sfcr-extract ask "Quel est le ratio de solvabilité d'AXA SA en 2022 ?"

# the app (API + UI)
(cd frontend && npm install && npm run build)
uv run sfcr-extract serve       # http://127.0.0.1:8000
```

For frontend development: `uv run sfcr-extract serve` in one terminal, `cd frontend && npm run dev`
in another (Vite proxies `/api` to the backend).

## How it works

| Stage | Module | What it does |
|---|---|---|
| Corpus | `kb/corpus.py` | Hashes every PDF (drops duplicates), guesses fiscal year from the text (`Assureurs/2023/` holds reports *published* in 2023, mostly for fiscal year 2022 or 2023), writes `corpus.yaml`. |
| Read | `kb/parse.py` | Uses the PDF text layer when it is usable (exact, ~0.01 s/page); OCRs only scanned or broken pages (Tesseract by default, `--ocr-engine surya` for the Surya ensemble below; results cached). Words are regrouped into lines, wide gaps become ` \| ` column separators, so a table row stays one line: `SCR \| 22 961 \| 22 592`. Every block keeps its bounding box. |
| Chunk | `kb/chunk.py` | Tracks the regulatory structure (A Activité … E Gestion du capital, A.1 … E.6, also numbered chapters), drops running headers/footers and tables of contents, never mixes two sections in one chunk. |
| Facts | `kb/facts.py` | Rule-based extraction of SCR, MCR, eligible own funds, SCR and MCR coverage ratios: every mention is a candidate (with unit scale, column = fiscal year when a header says so), then the value most mentions agree on is elected. |
| Graph | `kb/build.py`, `kb/store.py` | SQLite: `(Insurer)-[HAS_ENTITY]->(Entity)-[PUBLISHED]->(Report)-[HAS_SECTION]->(Section)`, `(Report)-[HAS_FACT]->(Fact)-[OF_METRIC]->(Metric)`. Facts and chunks keep document, page and box. |
| Search | `kb/index.py` | BM25 + dense vectors (`bge-m3` via Ollama), fused with Reciprocal Rank Fusion; filters on insurer / year detected in the question. Falls back to BM25 if Ollama is down. |
| Answer | `rag/answer.py`, `rag/llm.py` | Graph facts + passages become numbered sources `[S1]…`; the LLM must cite them. Afterwards every cited id is checked, and every number in the answer must appear in a cited source. |
| Measure | `evals/` | See below. Each run is logged (`runs` table) and shown on the Performance tab. |

### LLM providers

Set with `--llm` or `SFCR_LLM` (`provider[:model]`):

| Provider | Use |
|---|---|
| `ollama:mistral` (default) | Local, open source, no key. Any pulled Ollama chat model. |
| `anthropic:claude-opus-5-5` | Claude API (`uv sync --extra anthropic`, `ANTHROPIC_API_KEY`). |
| `manual` | Human-in-the-loop: the prompt (sources + question) is written to `data/llm_queue/<id>.prompt.md`; whoever writes `<id>.answer.md` answers. The UI waits for it; on the CLI, `sfcr-extract resume <id>`. Used to validate the RAG blocks before wiring a paid API. |
| `extractive` | No LLM: returns the retrieved facts/passages themselves, cited. Deterministic. |

### Measurements

`uv run sfcr-extract eval {ocr|facts|retrieval|all}` writes `data/eval/*.json`:

- **OCR** – no annotation needed: digital pages are rendered to images and OCR'd, then compared
  with their exact text layer: character error rate, word F1, and *number recall* (share of the
  page's figures read exactly — what matters for SFCRs), plus seconds per page.
- **Extraction** – precision / recall of the elected key figures against `eval/gold_facts.yaml`
  (52 figures across 11 reports, each checked by hand against the source page).
- **Retrieval** – `eval/qa.yaml` (questions + pages that hold the answer): recall@k and MRR.
- **Answers** – each answer reports whether its citations are valid and whether any number in it is
  absent from the cited sources (`checks` in the API response, badge in the UI).

Current results on the 18-report corpus (M1, 8 GB). The gold set is split: 11 *dev* reports the
extraction rules were tuned on, and 6 *held-out* reports fetched later from the web (`sources.yaml`).

| Phase | Result |
|---|---|
| OCR (Tesseract, 51 digital pages) | CER 19.7 %, word F1 93.6 %, number recall 84.9 %, 2.5 s/page |
| Reading via text layer | ~0.01 s/page; 4,473 passages over 1,508 pages |
| Key figures, dev (11 reports, 52 figures) | precision 96.3 %, recall 100 % |
| Key figures, held-out (6 reports, 30 figures), **first run** | precision 87.5 %, recall 70.0 % |
| Key figures, held-out, after generic fixes | precision 96.7 %, recall 96.7 % |
| Retrieval (29 questions) | recall@1 86.2 %, recall@3 96.6 %, recall@5 100 %, MRR 0.92, 0.06 s/question |
| Answer, `ollama:mistral` | ~100 s on CPU-bound M1 8 GB; citations checked automatically |

The honest estimate for unseen reports is the **first held-out run** (70 % recall). The fixes it
prompted were generic (ratio sentences wrapped over two lines, English decimal point, thin-space
thousands separator, S.23.01 ratio rows given as fractions), but they were written after seeing
those errors, so the second held-out score is optimistic too. Add new reports to keep a clean test.

### Adding reports

`sources.yaml` lists public SFCR PDFs; `uv run sfcr-extract fetch` downloads the missing ones into
`Assureurs/<folder>/`, checks they are PDFs, and registers them in `corpus.yaml` with their entity and
source URL. Then `uv run sfcr-extract ingest --doc <id>` and, to measure them, add hand-checked
figures to `eval/gold_facts.yaml` with `split: heldout`.

### Data notes

`Assureurs/2022/axa.pdf` and `Assureurs/2023/AXA.pdf` are the same file (fiscal year 2022);
`discover` keeps one. COFACE publishes a single group + solo report; the gold set uses group figures.
Its MCR figures (group has none) are the two false positives left in the extraction score.
`Assureurs/2023/ALLIANZ.pdf` has fonts with broken word geometry: `parse.py` detects it (rebuilt
text vs. plain text) and falls back to the PDF's own text blocks, rebuilding tables from line geometry.
CNP Retraite is an FRPS (Solvency I-style EMS coverage, no SCR/MCR): it is searchable but has no gold
figures. Sogecap's summary states *available* own funds (8,840 M€) next to the *eligible* ones in the
S.23.01 template (8,772 M€); the extractor still picks the former, the one held-out error left.
Matmut and SMACL refused automated downloads, so they are not in `sources.yaml`.

## Legacy pipeline: Surya OCR ensemble (GPU)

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

### Setup

#### System dependencies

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

#### Python environment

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

### Usage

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

### Running on a rented GPU VM (e.g. Vast.ai)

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

### Data

`Assureurs/{year}/*.pdf` holds the source reports and is gitignored — it's
not committed to this repo. Keep your own copies locally or sync them
separately (e.g. from the original Google Drive folder).
