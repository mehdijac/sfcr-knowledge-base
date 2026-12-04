<p align="center">
  <img src="docs/banner.svg" alt="SFCR Knowledge Base" width="100%">
</p>

<p align="center">
  <a href="https://github.com/mehdijac/sfcr-knowledge-base/actions/workflows/ci.yml"><img src="https://github.com/mehdijac/sfcr-knowledge-base/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-frontend-61DAFB?logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/Ollama-local%20LLM-000000?logo=ollama&logoColor=white" alt="Ollama">
  <img src="https://img.shields.io/badge/SQLite-knowledge%20graph-003B57?logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/runs-100%25%20locally-16a34a" alt="Runs locally">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<p align="center">
  <b>Ask questions about insurers' Solvency II reports. Get answers that cite the exact page they come from.</b>
</p>

---

**SFCR Knowledge Base** turns insurers' SFCR reports (*Solvency and Financial Condition Reports*,
the public reports required by Solvency II) into a knowledge base you can question in plain French.
It reads the PDFs (OCR when needed), extracts the key figures into a knowledge graph, and answers with
a local LLM: **every sentence cites its source, every number is checked against that source, and every
stage of the pipeline is measured.**

<p align="center">
  <img src="docs/demo.gif" alt="Demo: a question, the cited answer, the source page highlighted" width="100%">
  <br>
  <sub>A real question answered by <code>mistral</code> through Ollama; clicking a citation opens the source page with the figure highlighted.
  The wait for generation on a MacBook M1 8 GB (a few minutes) is cut from the animation.</sub>
</p>

## Contents

- [What you can do](#what-you-can-do)
- [Quick start](#quick-start)
- [The app](#the-app)
- [How it works](#how-it-works)
- [Choosing the LLM](#choosing-the-llm)
- [Measured quality](#measured-quality)
- [Adding reports](#adding-reports)
- [Command reference](#command-reference)
- [Development](#development)
- [Data notes](#data-notes)
- [License](#license)

## What you can do

- 💬 **Ask questions** in French: *« Compare le ratio de solvabilité de MAAF et de MMA Vie en 2023 »*,
  *« Generali Vie utilise-t-elle la formule standard ? »*, *« Quels sont les risques de souscription de la MAIF ? »*
- 🔎 **Check every answer**: citations `[S1]`, `[S2]`… open the PDF page with the passage highlighted; numbers
  not found in the cited sources are flagged.
- 📊 **Compare key figures** across insurers: solvency ratio, SCR, MCR, eligible own funds, MCR coverage,
  each linked to the page it was read from.
- 🕸️ **Explore the knowledge graph**: insurer → entity → report → sections and facts.
- 📏 **Measure the pipeline**: OCR accuracy, extraction precision / recall, retrieval recall, timings.
- 🔒 **Keep it local**: SQLite + Ollama, no data leaves your machine. The Claude API is optional.

## Quick start

**Prerequisites**: [uv](https://docs.astral.sh/uv/), Node 20+, [Ollama](https://ollama.com), Tesseract.

```bash
# 1. System tools (macOS; on Linux: apt-get install tesseract-ocr tesseract-ocr-fra)
brew install tesseract tesseract-lang ollama
ollama pull bge-m3      # embeddings for search
ollama pull mistral     # answers (any Ollama chat model works)

# 2. Project
git clone https://github.com/mehdijac/sfcr-knowledge-base.git && cd sfcr-knowledge-base
uv sync

# 3. Reports: download the public ones listed in sources.yaml (or drop PDFs in Assureurs/<year>/)
uv run sfcr-extract fetch
uv run sfcr-extract discover    # de-duplicate, detect the fiscal year -> corpus.yaml

# 4. Build the knowledge base (read, chunk, extract facts, graph, embeddings; incremental).
#    PDFs are not versioned: reports listed in corpus.yaml but absent from Assureurs/ are skipped.
uv run sfcr-extract ingest

# 5. Ask, from the terminal...
uv run sfcr-extract ask "Quel est le ratio de solvabilité de MAAF Assurances en 2023 ?"

# ...or in the app
(cd frontend && npm install && npm run build)
uv run sfcr-extract serve       # open http://127.0.0.1:8000
```

> [!TIP]
> No Ollama yet? `--llm extractive` answers without any LLM, by returning the cited facts and passages themselves.

## The app

| Assistant | Key figures |
|---|---|
| ![Assistant](docs/screenshots/assistant.png) | ![Key figures](docs/screenshots/figures.png) |
| Answer with clickable citations, source page highlighted, automatic checks. | One row per report, every value links to its page. |
| **Knowledge graph** | **Performance** |
| ![Graph](docs/screenshots/graph.png) | ![Performance](docs/screenshots/performance.png) |
| Insurer, entity, report, Solvency II sections, facts and metrics. | OCR, extraction and retrieval scores, ingestion timings per report. |

Deep links work: `/?q=<question>&llm=ollama:mistral#ask` asks right away; `#figures`, `#graph`, `#perf` open a tab.

## How it works

```mermaid
flowchart LR
    A[PDF reports] --> B[Read pages<br/><sub>PDF text layer, OCR for scans</sub>]
    B --> C[Chunks by section<br/><sub>A.1 … E.6, tables row by row</sub>]
    C --> D[Key figures<br/><sub>SCR, MCR, ratios, own funds</sub>]
    D --> E[(Knowledge graph<br/>SQLite)]
    C --> F[Hybrid search<br/><sub>BM25 + bge-m3, RRF</sub>]
    E --> G[Sources S1…Sn]
    F --> G
    G --> H[LLM answer<br/><sub>cites sources, numbers checked</sub>]
```

| Stage | Module | What it does |
|---|---|---|
| Corpus | `kb/corpus.py`, `kb/fetch.py` | Downloads public reports, hashes every PDF (drops duplicates), finds the fiscal year in the text, writes `corpus.yaml`. |
| Read | `kb/parse.py` | Uses the PDF text layer when it is usable (exact, ~0.01 s/page); OCRs only scanned or broken pages (Tesseract, or Surya with `--ocr-engine surya`), with a cache. Table rows stay on one line: `SCR \| 22 961 \| 22 592`. Every block keeps its position on the page. |
| Chunk | `kb/chunk.py` | Follows the Solvency II structure (A Activité … E Gestion du capital), drops headers, footers and tables of contents. |
| Facts | `kb/facts.py` | Rules read every mention of SCR, MCR, eligible own funds and coverage ratios (unit scale, fiscal-year column, level vs. change), then elect the value most mentions agree on. |
| Graph | `kb/build.py`, `kb/store.py` | `Insurer → Entity → Report → Section`, `Report → Fact → Metric`; facts and chunks keep document, page and box. |
| Search | `kb/index.py` | BM25 + `bge-m3` vectors (Ollama), fused with Reciprocal Rank Fusion; insurer, year and metric filters read from the question. |
| Answer | `rag/answer.py`, `rag/llm.py` | Facts and passages become numbered sources; the LLM must cite them; citations and numbers are checked afterwards. |
| Measure | `evals/` | OCR, extraction and retrieval evaluations, logged and shown in the app. |

## Choosing the LLM

Pick with `--llm` (CLI), the selector (app) or the `SFCR_LLM` variable, as `provider[:model]`:

| Provider | When to use it |
|---|---|
| `ollama:mistral` *(default)* | Local and open source, no key. Any pulled Ollama chat model: `ollama:llama3.2`, `ollama:phi3`… |
| `anthropic:claude-opus-5-5` | Claude API: `uv sync --extra anthropic` and set `ANTHROPIC_API_KEY`. |
| `manual` | A human answers: the prompt is written to `data/llm_queue/<id>.prompt.md`, the answer is read from `<id>.answer.md` (the app waits; on the CLI, `sfcr-extract resume <id>`). Handy to test the RAG without any model. |
| `extractive` | No LLM: returns the cited facts and passages. Deterministic and instant. |

## Measured quality

`uv run sfcr-extract eval all` runs three evaluations (results in `data/eval/`, and in the **Performance** tab).
Results on 18 reports (fiscal years 2022–2023), MacBook M1 8 GB:

| Phase | How it is measured | Result |
|---|---|---|
| **OCR** (Tesseract) | Digital pages rendered to images, OCR'd, compared with their exact text layer (51 pages) | 84.9 % of numbers read exactly · word F1 93.6 % · CER 19.7 % · 2.5 s/page |
| **Key figures**, tuning set | 52 hand-checked figures, 11 reports the rules were tuned on | precision 96.3 % · recall 100 % |
| **Key figures**, unseen reports | 30 hand-checked figures, 6 reports added afterwards, **first run** | precision 87.5 % · recall 70.0 % |
| ↳ after generic fixes | same 30 figures | precision 96.7 % · recall 96.7 % |
| **Retrieval** | 29 questions with the pages that hold the answer | 86 % found first · 100 % in the top 5 · MRR 0.92 · 0.06 s |
| **Answers** | Every answer: invalid citations, numbers absent from sources | shown as a badge on each answer |
| **Generation** (`ollama:mistral`) | Time to answer on a MacBook M1 8 GB, CPU-bound | 1.5–5 min; seconds on a GPU or with the Claude API |

> [!NOTE]
> The honest estimate for a new report is the **first run on unseen reports: 70 % recall**. The fixes that
> followed are generic (sentences wrapped over two lines, `35.9` decimal points, thin-space separators,
> S.23.01 ratios written as fractions), but they were written after seeing those errors.

## Adding reports

1. Add the PDF URL to [`sources.yaml`](sources.yaml) (or copy the file into `Assureurs/<year>/`).
2. `uv run sfcr-extract fetch` (or `discover`), then check the entity name and fiscal year in `corpus.yaml`.
3. `uv run sfcr-extract ingest --doc <id>`.
4. To measure it, add hand-checked figures to [`eval/gold_facts.yaml`](eval/gold_facts.yaml) with `split: heldout`,
   and questions to [`eval/qa.yaml`](eval/qa.yaml).

## Command reference

| Command | What it does |
|---|---|
| `sfcr-extract fetch` | Download the reports listed in `sources.yaml` and register them |
| `sfcr-extract discover` | Scan `Assureurs/`, de-duplicate, detect fiscal years, update `corpus.yaml` |
| `sfcr-extract ingest [--doc ID] [--ocr-engine tesseract\|surya] [--force]` | Build or update the knowledge base |
| `sfcr-extract ask "…" [--llm PROVIDER] [-k 8] [--json]` | Ask a question |
| `sfcr-extract resume ID` | Finish a pending `manual` answer |
| `sfcr-extract eval {ocr\|facts\|retrieval\|all}` | Run the evaluations |
| `sfcr-extract serve [--port 8000]` | Start the API and the app |

The original GPU pipeline (Surya layout + table extraction to Excel: `run`, `layout`, `crop-tables`, `tables`)
is documented in [docs/legacy-surya-pipeline.md](docs/legacy-surya-pipeline.md).

## Development

```bash
uv run pytest                      # unit tests (no PDF, GPU or LLM needed)
uv run ruff check src tests        # lint
uv run sfcr-extract serve          # terminal 1: API on :8000
cd frontend && npm run dev         # terminal 2: app with hot reload (proxies /api to :8000)
```

```
src/sfcr_extract/
├── kb/        corpus, fetch, parse (PDF + OCR), chunk, facts, graph store, search index
├── rag/       answer generation, citations and checks, LLM providers
├── evals/     OCR, extraction and retrieval evaluations
├── api/       FastAPI backend (also serves the built app)
└── cli.py     the sfcr-extract command
frontend/      React + Vite + TypeScript app
eval/          gold figures and questions (hand-checked)
docs/          banner, demo, screenshots, legacy pipeline
```

Data, caches and the SQLite base live in `data/` (git-ignored); PDFs in `Assureurs/` are git-ignored too.

## Data notes

<details>
<summary>Known quirks of the current corpus</summary>

- `Assureurs/2022/axa.pdf` and `Assureurs/2023/AXA.pdf` are the same file (fiscal year 2022); `discover` keeps one.
- Folder years are *publication* years: `Assureurs/2023/` mostly holds fiscal year 2022 or 2023 reports, the
  fiscal year is read from the text.
- COFACE publishes one group + solo report; the gold set uses group figures. Its MCR figures (a group has none)
  are the two false positives left in the tuning-set score.
- `Assureurs/2023/ALLIANZ.pdf` has fonts with broken word positions: the reader detects it and falls back to the
  PDF's own text blocks.
- CNP Retraite is an FRPS (Solvency I-style coverage, no SCR/MCR): searchable, but without gold figures.
- Sogecap's summary states *available* own funds (8,840 M€) next to the *eligible* ones in its S.23.01 template
  (8,772 M€); the extractor still picks the former: the one error left on unseen reports.
- Matmut and SMACL refuse automated downloads, so they are not in `sources.yaml`.

</details>

## License

[MIT](LICENSE). SFCR reports remain the property of their publishers: this repository only links to them
(`sources.yaml`) and quotes a few figures for evaluation.
