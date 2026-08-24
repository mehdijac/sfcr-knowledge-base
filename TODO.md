# Backlog

Open items to pick back up later. Not urgent, just tracked so they don't get lost.

## Table-cell OCR: Surya hallucination on small/ambiguous cells

**Status:** diagnosed, fix not yet implemented — paused for now.

Since adding Surya's recognition model to the table-cell OCR ensemble
(`table_extract.py`), most cells are more accurate (fixed digit truncation:
"372"→"3725", "3 03"→"3035", previously-empty cells now filled in). But on
small/ambiguous cells Surya occasionally hallucinates unrelated English
prose instead of the real (usually short/numeric) cell value, e.g.:

- `"( ) is a single star of the star system of the star system..."`
- `"Service of the State of Massachusetts"`
- `"Parallel section of the structure of the cell with the surfa"`

Investigated and ruled out:

- **Confidence threshold** — doesn't cleanly separate good from bad.
  Hallucinated cells scored 0.66–0.76; legitimate short answers (e.g. a
  bare `"1"` or `"2"`) scored as low as 0.58.
- **Length cap** — doesn't work either. The hallucination
  `"Service of the State of Massachusetts"` (38 chars) is *shorter* than a
  legitimate row label like `"Immobiliers (autres que pour usage propre)"`
  (43 chars), so a flat character threshold would reject real content.

**Proposed next step:** a numeric-plausibility cross-check specific to
table cells (not blocks) — if Surya's candidate is alphabetic prose while
Tesseract/EasyOCR's candidate for the *same cell* is short/numeric-looking,
prefer the latter. Should target the observed failure mode (hallucinated
prose landing in what's normally a numeric column) without rejecting
legitimate long row/column-label text, since those are long in all three
engines' outputs, not just Surya's.

Reproduce with (no GPU VM needed — table crops are small enough for local
Mac testing):

```python
from PIL import Image
from surya.table_rec import TableRecPredictor
from sfcr_extract.surya_recognition import recognize_regions

img = Image.open("output/AXA_analysis/tables_images/page_19_table_1.png")
pred = TableRecPredictor()([img])[0]
cands = recognize_regions(img, [c.bbox for c in pred.cells])
for c, cell in zip(cands, pred.cells):
    print(cell.row_id, cell.col_id, c.confidence, c.text)
```

## Other known follow-ups (lower priority)

- **Speed: lazy-skip fallback engines.** `layout.py` and `table_extract.py`
  currently run all three OCR engines unconditionally on every
  block/cell, even once Surya's result is already good — kept that way
  deliberately for full 3-way comparison data while evaluating quality.
  Once confident, skip Tesseract/EasyOCR whenever Surya's candidate is
  already non-degenerate; should cut wall-clock time meaningfully (those
  two are the CPU-bound part).
- **Run the rest of the corpus.** Only `AXA` (2023) has been run through
  the current pipeline end-to-end. `Assureurs/2022/*` and the rest of
  `Assureurs/2023/*` haven't been processed yet with the ensemble OCR.
