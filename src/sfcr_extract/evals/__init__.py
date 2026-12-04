"""Evaluation harness: OCR quality, fact extraction accuracy, retrieval quality.

Results are printed, written to data/eval/<name>.json and logged in the
`runs` table (stage "eval:<name>") so the dashboard shows their history.

- ocr       : no annotation needed. On digital pages the native text layer is
              exact, so we render those pages to images, OCR them, and score
              the OCR against the text layer (CER, word F1, number recall).
- facts     : extracted key figures vs. eval/gold_facts.yaml (hand-checked).
- retrieval : eval/qa.yaml questions with the page(s) holding the answer;
              recall@k and MRR of the hybrid search.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from pathlib import Path

import yaml

from sfcr_extract.kb import store
from sfcr_extract.kb.corpus import PROJECT_ROOT

logger = logging.getLogger(__name__)

EVAL_DIR = PROJECT_ROOT / "eval"
OUT_DIR = PROJECT_ROOT / "data" / "eval"


# ------------------------------------------------------------------ helpers


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("|", " ")
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> list[str]:
    return re.findall(r"[\wà-ÿ%€]+", _norm(text))


def _numbers(text: str) -> list[str]:
    # "22 961" and "22961" are the same figure; keep 2+ digit numbers only.
    joined = re.sub(r"(?<=\d)[   .](?=\d{3}\b)", "", text)
    return [n for n in re.findall(r"\d+(?:,\d+)?", joined) if len(n.replace(",", "")) >= 2]


def multiset_f1(pred: list[str], gold: list[str]) -> float:
    if not pred or not gold:
        return 0.0
    overlap = sum((Counter(pred) & Counter(gold)).values())
    p, r = overlap / len(pred), overlap / len(gold)
    return 0.0 if overlap == 0 else 2 * p * r / (p + r)


def cer(pred: str, gold: str) -> float:
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(pred, gold) / max(1, len(gold))


def _save(name: str, payload: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return path


# ------------------------------------------------------------------ OCR

MAX_IMAGE_COVERAGE = 0.15


def image_coverage(page) -> float:
    """Share of the page area covered by images."""
    area = page.rect.width * page.rect.height
    covered = 0.0
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        covered += max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return min(1.0, covered / area) if area else 0.0


def eval_ocr(conn, pages_per_doc: int = 3, engines: tuple[str, ...] = ("tesseract",)) -> dict:
    import pymupdf

    from sfcr_extract.kb.parse import OCR_DPI, OCR_ENGINES, render_page

    per_page = []
    docs = conn.execute("SELECT id, path FROM documents ORDER BY id").fetchall()
    for d in docs:
        rows = conn.execute(
            "SELECT page FROM pages WHERE doc_id = ? AND method = 'native' AND n_chars > 800 ORDER BY page", (d["id"],)
        ).fetchall()
        if not rows:
            continue
        with pymupdf.open(PROJECT_ROOT / d["path"]) as pdf:
            # The text layer is only a valid reference when no text hides in images (charts, scanned inserts).
            eligible = [r["page"] for r in rows if image_coverage(pdf[r["page"] - 1]) < MAX_IMAGE_COVERAGE]
            step = max(1, len(eligible) // pages_per_doc)
            sample = eligible[step // 2 :: step][:pages_per_doc]
            for page_no in sample:
                page = pdf[page_no - 1]
                gold = page.get_text()
                image = render_page(page)
                for engine in engines:
                    t0 = time.perf_counter()
                    blocks = OCR_ENGINES[engine](image, page_no, OCR_DPI / 72)
                    seconds = time.perf_counter() - t0
                    pred = "\n".join(b.text for b in blocks)
                    gold_nums, pred_nums = _numbers(gold), _numbers(pred)
                    per_page.append(
                        {
                            "doc_id": d["id"],
                            "page": page_no,
                            "engine": engine,
                            "seconds": round(seconds, 2),
                            "cer": round(cer(_norm(pred), _norm(gold)), 4),
                            "word_f1": round(multiset_f1(_words(pred), _words(gold)), 4),
                            "number_recall": round(
                                sum((Counter(pred_nums) & Counter(gold_nums)).values()) / max(1, len(gold_nums)), 4
                            ),
                        }
                    )
                    logger.info("ocr %s p%d %s: %s", d["id"], page_no, engine, per_page[-1])

    summary = {}
    for engine in engines:
        rows = [r for r in per_page if r["engine"] == engine]
        if rows:
            summary[engine] = {
                k: round(sum(r[k] for r in rows) / len(rows), 4) for k in ("cer", "word_f1", "number_recall", "seconds")
            } | {"pages": len(rows)}
    result = {"summary": summary, "pages": per_page}
    with store.transaction(conn):
        for engine, s in summary.items():
            store.log_run(
                conn,
                "eval:ocr",
                None,
                s["seconds"] * s["pages"],
                engine=engine,
                sec_per_page=s["seconds"],
                **{k: v for k, v in s.items() if k != "seconds"},
            )
    return result


# ------------------------------------------------------------------ facts


def _value_matches(pred: float, gold: float, unit: str) -> bool:
    if unit == "ratio":
        return abs(pred - gold) <= 0.006  # within ~half a percentage point (rounding)
    return abs(pred - gold) <= max(0.005 * abs(gold), 0.06e6)  # 0.5% or rounding of a M€ figure


def _score_facts(gold: list[dict], pred: dict) -> tuple[dict, list[dict]]:
    gold_docs = {g["doc_id"] for g in gold}
    gold_metrics = {g["metric"] for g in gold}
    rows, per_metric = [], {}
    for g in gold:
        p = pred.get((g["doc_id"], g["metric"]))
        ok = bool(p) and _value_matches(p["value"], g["value"], g["unit"])
        rows.append(
            {
                **g,
                "predicted": p["value"] if p else None,
                "pred_page": p["page"] if p else None,
                "correct": ok,
                "page_in_gold": bool(p) and p["page"] in g.get("pages", []),
            }
        )
        m = per_metric.setdefault(g["metric"], {"gold": 0, "correct": 0, "predicted": 0})
        m["gold"] += 1
        m["correct"] += ok
    # A prediction counts against precision only for documents and metrics the gold set covers.
    for doc_id, metric in pred:
        if doc_id in gold_docs and metric in gold_metrics:
            per_metric.setdefault(metric, {"gold": 0, "correct": 0, "predicted": 0})["predicted"] += 1
    n_pred = sum(1 for d, m in pred if d in gold_docs and m in gold_metrics)
    n_ok = sum(r["correct"] for r in rows)
    summary = {
        "documents": len(gold_docs),
        "gold": len(gold),
        "predicted": n_pred,
        "correct": n_ok,
        "precision": round(n_ok / max(1, n_pred), 4),
        "recall": round(n_ok / max(1, len(gold)), 4),
        "per_metric": {
            k: v
            | {
                "recall": round(v["correct"] / max(1, v["gold"]), 3),
                "precision": round(v["correct"] / max(1, v["predicted"]), 3),
            }
            for k, v in per_metric.items()
        },
    }
    return summary, rows


def eval_facts(conn, gold_path: Path = EVAL_DIR / "gold_facts.yaml") -> dict:
    """Score elected key figures against the gold set, overall and per split.

    split "dev": reports the extraction rules were tuned on (optimistic score).
    split "heldout": reports added afterwards and never used for tuning.
    """
    gold = yaml.safe_load(gold_path.read_text())["facts"]
    for g in gold:
        g.setdefault("split", "dev")
    pred = {(r["doc_id"], r["metric"]): r for r in conn.execute("SELECT * FROM facts WHERE is_primary = 1").fetchall()}
    summary, rows = _score_facts(gold, pred)
    summary["splits"] = {
        split: _score_facts([g for g in gold if g["split"] == split], pred)[0]
        for split in sorted({g["split"] for g in gold})
    }
    with store.transaction(conn):
        flat = {k: v for k, v in summary.items() if k not in ("per_metric", "splits")}
        for split, sub in summary["splits"].items():
            flat[f"{split}_precision"], flat[f"{split}_recall"] = sub["precision"], sub["recall"]
        store.log_run(conn, "eval:facts", None, 0.0, **flat)
    return {"summary": summary, "rows": rows}


# ------------------------------------------------------------------ retrieval


def eval_retrieval(conn, qa_path: Path = EVAL_DIR / "qa.yaml", ks: tuple[int, ...] = (1, 3, 5, 8)) -> dict:
    from sfcr_extract.kb.index import HybridIndex
    from sfcr_extract.rag.answer import retrieve

    index = HybridIndex(conn)
    qa = yaml.safe_load(qa_path.read_text())["questions"]
    rows = []
    for item in qa:
        t0 = time.perf_counter()
        sources, filters = retrieve(conn, index, item["question"], k=max(ks))
        seconds = time.perf_counter() - t0
        expected = {(item["doc_id"], p) for p in item["pages"]}
        first_hit = None
        for rank, s in enumerate(sources, start=1):
            if any((s.doc_id, p) in expected for p in range(s.page_start, s.page_end + 1)):
                first_hit = rank
                break
        rows.append(
            {
                "question": item["question"],
                "doc_id": item["doc_id"],
                "pages": item["pages"],
                "first_hit_rank": first_hit,
                "seconds": round(seconds, 3),
                "filtered_docs": filters["doc_ids"],
            }
        )
    n = max(1, len(rows))
    summary = {
        f"recall@{k}": round(sum(1 for r in rows if r["first_hit_rank"] and r["first_hit_rank"] <= k) / n, 4)
        for k in ks
    }
    summary["mrr"] = round(sum(1 / r["first_hit_rank"] for r in rows if r["first_hit_rank"]) / n, 4)
    summary["questions"] = len(rows)
    summary["avg_seconds"] = round(sum(r["seconds"] for r in rows) / n, 3)
    with store.transaction(conn):
        store.log_run(conn, "eval:retrieval", None, summary["avg_seconds"] * len(rows), **summary)
    return {"summary": summary, "rows": rows}


# ------------------------------------------------------------------ entry point


def run_evals(conn, which: str = "all", pages_per_doc: int = 3) -> dict:
    results = {}
    if which in ("ocr", "all"):
        results["ocr"] = eval_ocr(conn, pages_per_doc=pages_per_doc)
    if which in ("facts", "all"):
        results["facts"] = eval_facts(conn)
    if which in ("retrieval", "all"):
        results["retrieval"] = eval_retrieval(conn)
    for name, res in results.items():
        path = _save(name, res)
        print(f"== {name} ({path.relative_to(PROJECT_ROOT)})")
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    return results
